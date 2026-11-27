"""Measure the cuts in the four finished edits.

The alignment in out/alignments is about a quarter of a second coarse. Each
finished edit is a re-encoded, constant zoom of its raw video, so a final
frame can be matched back to a raw frame once that crop is known. This script
pins every join that way, checks the same moment in the audio, and scores the
pinned frames with the same functions the tools use.

The hand-made cuts are a reference for reading the scores, not a target.
Nothing here changes a score to agree with them. A join that cannot be
located is listed as unmeasured.

Writes out/baseline/finished-cuts.json and out/baseline/summary.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from video_transition.cuts import (
    apply_expression,
    apply_visual,
    evaluate,
    frame_seconds,
    parse_request,
)
from video_transition.expression import _read_face, score_faces
from video_transition.frames import compare_frames, read_downscaled_video
from video_transition.media import MediaError, _run_ffprobe, probe_file
from video_transition.view import load_transcript

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "baseline"
FRAME_RATE = 24
AUDIO_SR = 16000
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
# A step this large between successive alignment anchors is a removal.
JUMP_S = 0.08
# Smaller than the aligner's threshold, larger than anchor jitter.
MISSED_STEP_S = 0.03
LAGS = (1, 2, 4, 8, 12, 24)
MATCH_W = 160
MATCH_H = 90


def load_pairs() -> list[tuple[str, str, str]]:
    path = ROOT / "scripts" / "align_edits.py"
    spec = importlib.util.spec_from_file_location("align_edits", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.PAIRS)


def require_video(path: Path) -> dict:
    """Fail if this file is not H.264 1920x1080 at a constant 24 fps.

    probe_file also checks 44.1 kHz mono audio starting at time 0, which
    these recordings and the finished edits have.
    """
    try:
        info = probe_file(path)
    except MediaError as exc:
        raise SystemExit(str(exc)) from exc
    if info.video is None:
        raise SystemExit(f"{path} has no video stream")
    probe = _run_ffprobe(path)
    video = next(s for s in probe["streams"] if s.get("codec_type") == "video")
    codec = video.get("codec_name")
    if codec != "h264":
        raise SystemExit(f"{path} video codec is {codec}, expected h264")
    rate = info.video.r_frame_rate
    if abs(rate - FRAME_RATE) > 0.001 or abs(info.video.avg_frame_rate - rate) > 0.001:
        raise SystemExit(
            f"{path} is not constant {FRAME_RATE} fps "
            f"(r {info.video.r_frame_rate}, avg {info.video.avg_frame_rate})"
        )
    if info.video.width != 1920 or info.video.height != 1080:
        raise SystemExit(
            f"{path} is {info.video.width}x{info.video.height}, expected 1920x1080"
        )
    return {
        "path": str(path),
        "codec": codec,
        "width": info.video.width,
        "height": info.video.height,
        "fps": rate,
        "frames": int(video.get("nb_frames") or 0),
        "duration_s": info.duration_seconds,
        "profile": video.get("profile"),
    }


def decode_audio(path: Path, sample_rate: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate),
        "-f", "f32le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise SystemExit(f"ffmpeg could not read audio from {path}: {detail}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise SystemExit(f"no audio decoded from {path}")
    return audio


def rolling_ncc(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    """Normalized correlation of needle at every start in haystack."""
    n = len(needle)
    centered = needle - needle.mean()
    norm = float(np.linalg.norm(centered))
    if norm < 1e-8 or len(haystack) < n:
        return np.zeros(0, dtype=np.float64)
    size = len(haystack) + n - 1
    corr = np.fft.irfft(
        np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(centered, size)),
        size,
    )[: len(haystack) - n + 1]
    data = haystack.astype(np.float64)
    csum = np.cumsum(data)
    csum2 = np.cumsum(data * data)
    total = np.empty_like(corr)
    total2 = np.empty_like(corr)
    total[0] = csum[n - 1]
    total2[0] = csum2[n - 1]
    total[1:] = csum[n:] - csum[:-n]
    total2[1:] = csum2[n:] - csum2[:-n]
    var = np.maximum(total2 - (total * total) / n, 1e-12)
    return corr / (np.sqrt(var) * norm)


def refine_anchor(final: np.ndarray, raw: np.ndarray, final_s: float, raw_s: float) -> tuple[float, float]:
    """Snap one stored anchor to the best sample within 8 ms. Returns offset, ncc."""
    n = int(0.50 * AUDIO_SR)
    fp = int(round(final_s * AUDIO_SR))
    rp = int(round(raw_s * AUDIO_SR))
    rad = int(0.008 * AUDIO_SR)
    if fp < 0 or fp + n > len(final):
        return raw_s - final_s, 0.0
    needle = final[fp : fp + n]
    start = max(0, rp - rad)
    stop = min(len(raw), rp + rad + n)
    scores = rolling_ncc(raw[start:stop], needle)
    if scores.size == 0:
        return raw_s - final_s, 0.0
    at = int(np.argmax(scores))
    found = (start + at) / AUDIO_SR
    return found - final_s, float(scores[at])


def ncc_slice(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """NCC and the RMS of `a`. Both slices must be the same length."""
    if a.size == 0 or a.size != b.size:
        return -1.0, 0.0
    rms = float(np.sqrt(np.mean(np.square(a))))
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom < 1e-8:
        return 0.0, rms
    return float(np.dot(x, y) / denom), rms


def build_segments(anchors: list[dict]) -> tuple[list[list[dict]], list[dict]]:
    """Split on large offset steps. Also return the smaller steps the aligner ignored."""
    segments: list[list[dict]] = [[anchors[0]]]
    missed: list[dict] = []
    for prev, nxt in zip(anchors, anchors[1:]):
        step = nxt["offset"] - prev["offset"]
        if step > JUMP_S:
            segments.append([nxt])
        else:
            if step > MISSED_STEP_S:
                missed.append({
                    "final_s": nxt["final_s"],
                    "step_s": round(step, 4),
                    "from_final_s": prev["final_s"],
                    "left_offset_s": round(prev["offset"], 4),
                    "right_offset_s": round(nxt["offset"], 4),
                })
            segments[-1].append(nxt)
    return segments, missed


def segment_offset(segment: list[dict]) -> dict:
    good = [item["offset"] for item in segment if item["ncc"] >= 0.75]
    used = good or [item["offset"] for item in segment]
    values = np.array(used, dtype=np.float64)
    return {
        "offset_s": float(np.median(values)),
        "spread_s": float(values.max() - values.min()),
        "good_anchors": len(good),
        "anchors": len(segment),
        "final_s": [segment[0]["final_s"], segment[-1]["final_s"]],
    }


def search_crop(final_luma: np.ndarray, raw_luma: np.ndarray) -> tuple[float, int, int, int, int]:
    """Best (score, x, y, width, height) of a 16:9 window of raw, resized to the final."""
    height, width = final_luma.shape
    best: tuple[float, int, int, int, int] | None = None
    for scale in np.round(np.arange(1.0, 1.85, 0.05), 2):
        cw = int(round(width / scale))
        ch = int(round(height / scale))
        if cw < 16 or ch < 16 or cw > width or ch > height:
            continue
        step = 2 if scale > 1.02 else max(width, 1)
        xs = range(0, width - cw + 1, step)
        ys = range(0, height - ch + 1, step)
        if scale <= 1.02:
            xs = [0]
            ys = [0]
            cw, ch = width, height
        for y in ys:
            for x in xs:
                window = raw_luma[y : y + ch, x : x + cw]
                resized = cv2_resize(window, width, height)
                score = pair_ncc(final_luma, resized)
                if best is None or score > best[0]:
                    best = (score, x, y, cw, ch)
    assert best is not None
    return best


def refine_crop(
    final_luma: np.ndarray, raw_luma: np.ndarray, crop: tuple[float, int, int, int, int]
) -> tuple[float, int, int, int, int]:
    _, x0, y0, cw0, ch0 = crop
    height, width = final_luma.shape
    best = crop
    for ds in (-4, -2, 0, 2, 4):
        cw = cw0 + ds
        ch = ch0 + int(round(ds * height / width))
        if cw < 16 or ch < 16:
            continue
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                x = x0 + dx
                y = y0 + dy
                if x < 0 or y < 0 or x + cw > width or y + ch > height:
                    continue
                resized = cv2_resize(raw_luma[y : y + ch, x : x + cw], width, height)
                score = pair_ncc(final_luma, resized)
                if score > best[0]:
                    best = (score, x, y, cw, ch)
    return best


def cv2_resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def pair_ncc(left: np.ndarray, right: np.ndarray) -> float:
    a = left.astype(np.float32).ravel()
    b = right.astype(np.float32).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def luma_of(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float32) @ LUMA


def normalize(image: np.ndarray) -> np.ndarray | None:
    values = np.asarray(image, dtype=np.float32).ravel()
    values = values - values.mean()
    norm = float(np.linalg.norm(values))
    if norm < 1e-6:
        return None
    return values / norm


def cropped_matrix(frames: np.ndarray, x: int, y: int, cw: int, ch: int) -> np.ndarray:
    """Each raw frame, cropped and resized, as one normalized luma row."""
    count, height, width, _ = frames.shape
    out = np.zeros((count, height * width), np.float32)
    for index in range(count):
        window = frames[index, y : y + ch, x : x + cw]
        resized = cv2_resize(window, width, height)
        row = normalize(luma_of(resized))
        if row is not None:
            out[index] = row
    return out


def frame_vec(frame: np.ndarray) -> np.ndarray | None:
    return normalize(luma_of(frame))


def best_raw(vec: np.ndarray, raw_z: np.ndarray, seconds: float, offset: float) -> tuple[int, float]:
    """Raw frame nearest `seconds + offset`, the one with the higher match."""
    exact = (seconds + offset) * FRAME_RATE
    first = int(np.floor(exact))
    choices = [first, first + 1] if abs(exact - first) > 1e-6 else [first]
    best_index = choices[0]
    best_score = -2.0
    for index in choices:
        if index < 0 or index >= len(raw_z):
            continue
        score = float(raw_z[index] @ vec)
        if score > best_score:
            best_index = index
            best_score = score
    return best_index, best_score


def picture_switch(
    final_rgb: np.ndarray,
    raw_z: np.ndarray,
    offset_left: float,
    offset_right: float,
    start_s: float,
    end_s: float,
    floor: float,
) -> dict:
    """Where the final picture changes from the outgoing shot to the incoming one."""
    first = max(0, int(np.floor(start_s * FRAME_RATE)))
    last = min(len(final_rgb) - 1, int(np.ceil(end_s * FRAME_RATE)))
    rows = []
    for index in range(first, last + 1):
        vec = frame_vec(final_rgb[index])
        if vec is None:
            continue
        seconds = index / FRAME_RATE
        left_i, left_s = best_raw(vec, raw_z, seconds, offset_left)
        right_i, right_s = best_raw(vec, raw_z, seconds, offset_right)
        margin = left_s - right_s
        # 0.008 is a bit above the re-encode wobble. A smaller gap is a tie.
        if left_s >= floor and margin >= 0.008:
            label = "L"
        elif right_s >= floor and -margin >= 0.008:
            label = "R"
        else:
            label = "?"
        rows.append({
            "final_frame": index,
            "final_s": round(seconds, 4),
            "raw_out_frame": left_i,
            "raw_in_frame": right_i,
            "ncc_out": round(left_s, 4),
            "ncc_in": round(right_s, 4),
            "label": label,
        })
    found = _transition(rows)
    if found is None:
        return {"found": False, "trace": rows, "reason": _switch_reason(rows, floor)}
    outgoing, incoming = found
    uncertain = [
        row["final_frame"]
        for row in rows
        if outgoing["final_frame"] < row["final_frame"] < incoming["final_frame"]
    ]
    span = [outgoing["final_frame"], incoming["final_frame"], *uncertain]
    return {
        "found": True,
        "outgoing_final_frame": outgoing["final_frame"],
        "incoming_final_frame": incoming["final_frame"],
        "raw_out_picture": outgoing["raw_out_frame"],
        "raw_in_picture": incoming["raw_in_frame"],
        "ncc_out": outgoing["ncc_out"],
        "ncc_in": incoming["ncc_in"],
        "uncertain_final_frames": uncertain,
        "range_final_frames": [min(span), max(span)],
        "sharp": not uncertain and incoming["final_frame"] == outgoing["final_frame"] + 1,
        "trace": [
            row for row in rows
            if outgoing["final_frame"] - 2 <= row["final_frame"] <= incoming["final_frame"] + 2
        ],
    }


def _transition(rows: list[dict]) -> tuple[dict, dict] | None:
    """Last confident outgoing frame and first confident incoming frame.

    Ties in between are allowed. A run of the outgoing shot followed later by
    a run of the incoming shot is one join, and the ties are the range.
    """
    decided = [row for row in rows if row["label"] != "?"]
    for index in range(1, len(decided)):
        if decided[index - 1]["label"] != "L" or decided[index]["label"] != "R":
            continue
        before = [row["label"] for row in decided[max(0, index - 3) : index]]
        after = [row["label"] for row in decided[index : index + 3]]
        if "R" in before or "L" in after:
            continue
        if before.count("L") < 1 or after.count("R") < 2:
            continue
        return decided[index - 1], decided[index]
    return None


def _switch_reason(rows: list[dict], floor: float) -> str:
    if not rows:
        return "the search window has no frames"
    best_out = max(row["ncc_out"] for row in rows)
    best_in = max(row["ncc_in"] for row in rows)
    labels = "".join(row["label"] for row in rows)
    return (
        f"no stable picture switch (match floor {floor:.3f}; "
        f"best outgoing ncc {best_out:.3f}, best incoming ncc {best_in:.3f}; "
        f"labels {labels})"
    )


def audio_switch(
    final: np.ndarray,
    raw: np.ndarray,
    offset_left: float,
    offset_right: float,
    start_s: float,
    end_s: float,
) -> dict:
    """Where a 40 ms slice of the finished audio changes shot."""
    width = int(0.04 * AUDIO_SR)
    rows = []
    ms = int(round(start_s * 1000))
    end_ms = int(round(end_s * 1000))
    while ms <= end_ms:
        seconds = ms / 1000
        start = int(round(seconds * AUDIO_SR))
        left = int(round((seconds + offset_left) * AUDIO_SR))
        right = int(round((seconds + offset_right) * AUDIO_SR))
        if start < 0 or start + width > len(final) or left < 0 or right < 0:
            ms += 5
            continue
        if left + width > len(raw) or right + width > len(raw):
            ms += 5
            continue
        left_ncc, rms = ncc_slice(final[start : start + width], raw[left : left + width])
        right_ncc, _ = ncc_slice(final[start : start + width], raw[right : right + width])
        # Quiet room tone still matches the shot it came from. Gate on the
        # correlation, not the level, so a cut in a pause is not thrown out.
        if left_ncc >= 0.6 and left_ncc >= right_ncc + 0.25:
            label = "L"
        elif right_ncc >= 0.6 and right_ncc >= left_ncc + 0.25:
            label = "R"
        else:
            label = "?"
        rows.append({
            "t": round(seconds, 4),
            "rms": round(rms, 5),
            "ncc_out": round(left_ncc, 3),
            "ncc_in": round(right_ncc, 3),
            "label": label,
        })
        ms += 5
    found = _transition(rows)
    if found is None:
        return {
            "found": False,
            "reason": "the audio did not change from the outgoing shot to the incoming shot",
            "trace": _thin(rows),
        }
    outgoing, incoming = found
    return {
        "found": True,
        "t": incoming["t"],
        "t_out": outgoing["t"],
        "width_s": round(incoming["t"] - outgoing["t"], 4),
        "ncc_out_before": outgoing["ncc_out"],
        "ncc_in_at": incoming["ncc_in"],
        "trace": [
            row for row in rows
            if outgoing["t"] - 0.06 <= row["t"] <= incoming["t"] + 0.06
        ],
    }


def _thin(rows: list[dict]) -> list[dict]:
    """Keep every other 5 ms sample so the JSON stays readable."""
    return rows[::2]


def in_segment_ncc(
    final_rgb: np.ndarray,
    raw_z: np.ndarray,
    segments: list[dict],
) -> dict:
    """How well interior frames match the shot the audio offset predicts."""
    scores = []
    for segment in segments:
        start = segment["final_s"][0] + 0.4
        end = segment["final_s"][1] - 0.15
        if end <= start:
            continue
        frame = int(round(start * FRAME_RATE))
        stop = int(round(end * FRAME_RATE))
        while frame < stop and frame < len(final_rgb):
            vec = frame_vec(final_rgb[frame])
            if vec is not None:
                _, score = best_raw(vec, raw_z, frame / FRAME_RATE, segment["offset_s"])
                scores.append(score)
            frame += 6
    if not scores:
        return {"n": 0, "median": None, "p10": None}
    values = np.array(scores)
    return {
        "n": int(values.size),
        "median": round(float(np.median(values)), 4),
        "p10": round(float(np.percentile(values, 10)), 4),
        "min": round(float(values.min()), 4),
    }


def words_around(words, start: float, end: float) -> dict:
    removed = []
    before = None
    after = None
    for word in words:
        if word.end > start + 0.02 and word.start < end - 0.02:
            removed.append(word)
            continue
        if word.end <= start + 0.02:
            before = word
        elif after is None and word.start >= end - 0.02:
            after = word
    return {
        "word_before": _word(before),
        "words_removed": [_word(word) for word in removed],
        "word_after": _word(after),
    }


def _word(word) -> dict | None:
    if word is None:
        return None
    return {"word": word.text, "start_s": round(word.start, 3), "end_s": round(word.end, 3)}


def score_join(samples, duration: float, source: dict, visual, faces, out_frame: int, in_frame: int) -> dict:
    """Audio, whole frame, and the four face scores for one frame pair."""
    if in_frame <= out_frame:
        return {"infeasible": "the incoming frame is not after the outgoing frame"}
    request = parse_request(
        {
            "outgoing_end_s": frame_seconds(out_frame),
            "incoming_start_s": frame_seconds(in_frame),
        },
        need_cut=True,
    )
    payload = evaluate(samples, duration, request, source)
    if payload.get("best") is None:
        return {"infeasible": payload.get("infeasible")}
    apply_visual(payload, visual, 0)
    apply_expression(payload, faces, 0)
    best = payload["best"]
    measurements = best["measurements"]
    scores = best["scores"]
    return {
        "outgoing_frame": best["outgoing_frame"],
        "incoming_frame": best["incoming_frame"],
        "outgoing_picture_frame": best.get("outgoing_picture_frame"),
        "incoming_picture_frame": best.get("incoming_picture_frame"),
        "outgoing_end_s": best["outgoing_end_s"],
        "incoming_start_s": best["incoming_start_s"],
        "removed_s": best["removed_duration_s"],
        "audio": {
            "outgoing_edge_db": measurements.get("outgoing_edge_db"),
            "incoming_edge_db": measurements.get("incoming_edge_db"),
            "louder_edge_db": measurements.get("louder_edge_db"),
            "level_step_db": measurements.get("level_step_db"),
            "score": scores.get("audio"),
        },
        "picture": {
            "visual": scores.get("visual"),
            "mean_abs_diff": measurements.get("mean_abs_diff"),
            "ssim": measurements.get("ssim"),
            "gaze": scores.get("gaze"),
            "mouth": scores.get("mouth"),
            "expression": scores.get("expression"),
            "head": scores.get("head"),
            "rotation_delta_deg": measurements.get("rotation_delta_deg"),
            "translation_delta": measurements.get("translation_delta"),
        },
        "unmeasured": list(best.get("unmeasured") or []),
        "warnings": list(best.get("warnings") or []),
    }


def uncut_visual(frames: np.ndarray) -> dict:
    buckets = {lag: [] for lag in LAGS}
    limit = len(frames)
    for index in range(0, limit - LAGS[-1], 8):
        for lag in LAGS:
            if index + lag >= limit:
                continue
            stats = compare_frames(frames[index], frames[index + lag])
            buckets[lag].append(stats)
    return {str(lag): _visual_pct(rows) for lag, rows in buckets.items()}


def _visual_pct(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "visual": _pct([row["visual"] for row in rows]),
        "mean_abs_diff": _pct([row["mean_abs_diff"] for row in rows]),
    }


def uncut_faces(frames: np.ndarray, origins: int = 120) -> dict:
    """Face-score percentiles for uncut pairs. Each frame is read once."""
    limit = len(frames)
    if limit < 40:
        return {}
    count = min(origins, max(1, (limit - 30) // 24))
    starts = np.unique(np.linspace(12, limit - 30, count).astype(int))
    needed: set[int] = set()
    for start in starts:
        for lag in LAGS:
            needed.add(int(start))
            needed.add(int(start) + lag)
    cache: dict[int, dict | None] = {}
    for index in sorted(needed):
        if 0 <= index < limit:
            cache[index] = _read_face(frames[index])
        else:
            cache[index] = None
    buckets = {lag: [] for lag in LAGS}
    for start in starts:
        for lag in LAGS:
            other = int(start) + lag
            stats = score_faces(cache.get(int(start)), cache.get(other))
            buckets[lag].append(stats)
    summary = {}
    for lag, rows in buckets.items():
        summary[str(lag)] = {
            "n": len(rows),
            "missing_face": sum(1 for row in rows if row.get("missing")),
            "gaze": _pct([row["gaze"] for row in rows]),
            "mouth": _pct([row["mouth"] for row in rows]),
            "expression": _pct([row["expression"] for row in rows]),
            "head": _pct([row["head"] for row in rows]),
            "rotation_delta_deg": _pct([row["rotation_delta_deg"] for row in rows]),
            "translation_delta": _pct([row["translation_delta"] for row in rows]),
        }
    return summary


def _pct(values) -> dict | None:
    clean = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not clean:
        return None
    data = np.array(clean)
    keys = (10, 25, 50, 75, 90)
    out = {f"p{key}": round(float(np.percentile(data, key)), 4) for key in keys}
    out["n"] = int(data.size)
    return out


def nearest_lag(median: float | None, reference: dict, key: str) -> str | None:
    if median is None:
        return None
    best_lag = None
    best_gap = None
    for lag in LAGS:
        block = reference.get(str(lag), {}).get(key)
        if not block or block.get("p50") is None:
            continue
        gap = abs(block["p50"] - median)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_lag = lag
    if best_lag is None:
        return None
    return f"{best_lag} frames"


def recording_sources() -> dict[str, dict]:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    videos: dict[str, str] = {}
    for clip in manifest["clips"]:
        videos.setdefault(clip["recording"], clip["source_video"])
    audio = {item["id"]: item for item in manifest["audio"]}
    return {"videos": videos, "audio": audio, "clips": manifest["clips"]}


def measure_recording(name: str, wav_rel: str, final_rel: str, sources: dict) -> dict:
    started = time.perf_counter()
    timing: dict[str, float] = {}
    wav_path = ROOT / wav_rel
    final_path = ROOT / final_rel
    video_rel = sources["videos"].get(name)
    if video_rel is None:
        raise SystemExit(f"{name} has no source_video in fixtures/manifest.json")
    raw_video = ROOT / video_rel
    print(f"\n== {name}", flush=True)
    probed = {
        "raw_video": require_video(raw_video),
        "final": require_video(final_path),
        "wav": probe_file(wav_path).duration_seconds,
    }
    print(
        f"  video raw {probed['raw_video']['frames']} frames, "
        f"final {probed['final']['frames']} frames, both h264 1920x1080 24fps",
        flush=True,
    )

    t0 = time.perf_counter()
    raw_audio = decode_audio(wav_path, AUDIO_SR)
    final_audio = decode_audio(final_path, AUDIO_SR)
    timing["audio_decode_s"] = round(time.perf_counter() - t0, 2)
    alignment = json.loads((ROOT / "out" / "alignments" / f"{name}.json").read_text(encoding="utf-8"))
    anchors = []
    for item in alignment["anchor_track"]:
        offset, score = refine_anchor(final_audio, raw_audio, item["final_s"], item["raw_s"])
        anchors.append({
            "final_s": item["final_s"],
            "raw_s": round(item["final_s"] + offset, 4),
            "offset": offset,
            "ncc": round(score, 3),
            "stored_score": item["score"],
        })
    segments_raw, missed_steps = build_segments(anchors)
    segments = [segment_offset(segment) for segment in segments_raw]
    jumps = []
    for index in range(len(segments) - 1):
        jumps.append({
            "left": segments[index],
            "right": segments[index + 1],
            "coarse_final_s": segments_raw[index + 1][0]["final_s"],
        })
    print(
        f"  anchors {len(anchors)} segments {len(segments)} jumps {len(jumps)} "
        f"small offset steps {len(missed_steps)}",
        flush=True,
    )

    t0 = time.perf_counter()
    raw_small = read_downscaled_video(raw_video, probed["raw_video"]["frames"], width=MATCH_W, height=MATCH_H)
    final_small = read_downscaled_video(final_path, probed["final"]["frames"], width=MATCH_W, height=MATCH_H)
    timing["decode_160_s"] = round(time.perf_counter() - t0, 2)
    print(f"  decoded 160x90 in {timing['decode_160_s']}s ({len(raw_small)} raw, {len(final_small)} final)", flush=True)

    t0 = time.perf_counter()
    crop = calibrate(final_small, raw_small, anchors)
    timing["crop_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"  crop x={crop['x']} y={crop['y']} {crop['width']}x{crop['height']} "
        f"scale {crop['scale']:.3f} median ncc {crop['median_ncc']:.3f} "
        f"min {crop['min_ncc']:.3f}",
        flush=True,
    )
    t0 = time.perf_counter()
    raw_z = cropped_matrix(raw_small, crop["x"], crop["y"], crop["width"], crop["height"])
    timing["crop_apply_s"] = round(time.perf_counter() - t0, 2)
    interior = in_segment_ncc(final_small, raw_z, segments)
    floor = 0.90
    if interior["median"] is not None:
        floor = max(0.90, interior["median"] - 0.04)
    print(f"  interior match median {interior['median']} floor {floor:.3f}", flush=True)

    pinned = []
    for jump_index, jump in enumerate(jumps):
        start_s, end_s = search_window(segments_raw, jump_index, len(final_small))
        picture = picture_switch(
            final_small, raw_z, jump["left"]["offset_s"], jump["right"]["offset_s"],
            start_s, end_s, floor,
        )
        sound = audio_switch(
            final_audio, raw_audio, jump["left"]["offset_s"], jump["right"]["offset_s"],
            start_s, end_s,
        )
        pinned.append(assemble_jump(name, jump_index, jump, picture, sound, "alignment"))

    extra = []
    for step in missed_steps:
        start_s = step["from_final_s"] - 0.1
        end_s = step["final_s"] + 0.6
        picture = picture_switch(
            final_small, raw_z, step["left_offset_s"], step["right_offset_s"],
            start_s, min(end_s, len(final_small) / FRAME_RATE), floor,
        )
        sound = audio_switch(
            final_audio, raw_audio, step["left_offset_s"], step["right_offset_s"],
            start_s, min(end_s, len(final_audio) / AUDIO_SR),
        )
        row = assemble_jump(
            name, None, {"left": {"offset_s": step["left_offset_s"]},
                         "right": {"offset_s": step["right_offset_s"]},
                         "coarse_final_s": step["final_s"]},
            picture, sound, "missed-by-alignment",
        )
        row["offset_step_s"] = step["step_s"]
        if row["status"] == "unmeasured":
            step["picture"] = "no separate join"
            continue
        extra.append(row)

    # Drop the big match matrix before the face decode.
    del raw_z
    trims = locate_trims(name, final_small, raw_small, crop, segments[0], segments[-1], probed)
    del final_small

    transcript_rel = sources["audio"][name]["transcript"]
    words = load_transcript(ROOT / "fixtures" / transcript_rel).words
    pcm_bytes = _pcm(wav_path)
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    duration = probed["wav"]
    source = {"path": str(wav_path), "duration_s": duration}

    t0 = time.perf_counter()
    face_frames = read_downscaled_video(
        raw_video, probed["raw_video"]["frames"], width=320, height=180
    )
    timing["decode_320_s"] = round(time.perf_counter() - t0, 2)
    print(f"  decoded 320x180 in {timing['decode_320_s']}s", flush=True)

    t0 = time.perf_counter()
    rows = []
    for row in pinned + extra:
        attach_scores(row, samples, duration, source, raw_small, face_frames, words)
        rows.append(row)
    for trim in trims:
        rows.append(trim)
    timing["score_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    reference = {
        "visual": uncut_visual(raw_small),
        "face": uncut_faces(face_frames),
    }
    timing["uncut_s"] = round(time.perf_counter() - t0, 2)
    timing["total_s"] = round(time.perf_counter() - started, 2)
    counts = _count(rows)
    print(
        f"  joins pinned {counts['pinned']} ambiguous {counts['ambiguous']} "
        f"unmeasured {counts['unmeasured']} in {timing['total_s']}s",
        flush=True,
    )
    return {
        "recording": name,
        "probe": probed,
        "crop": crop,
        "interior_match": interior,
        "match_floor": round(floor, 4),
        "segments": segments,
        "missed_steps": missed_steps,
        "rows": rows,
        "uncut": reference,
        "timing_s": timing,
        "recording_levels": _levels_from(samples, duration),
    }


def _pcm(path: Path) -> bytes:
    from video_transition.media import read_pcm

    return read_pcm(path)


def _levels_from(samples: np.ndarray, duration: float) -> dict:
    """The same 10th/90th anchors evaluate uses, read from one exact cut at frame 1."""
    if len(samples) < 44100:
        return {}
    payload = evaluate(
        samples,
        duration,
        parse_request(
            {"outgoing_end_s": frame_seconds(24), "incoming_start_s": frame_seconds(48)},
            need_cut=True,
        ),
        {"path": "levels"},
    )
    return payload.get("recording_levels", {})


def calibrate(final_rgb: np.ndarray, raw_rgb: np.ndarray, anchors: list[dict]) -> dict:
    good = [item for item in anchors if item["ncc"] >= 0.8]
    pool = good or anchors
    picks = [pool[int(i)] for i in np.linspace(0, len(pool) - 1, num=min(4, len(pool)))]
    samples = []
    for anchor in picks:
        final_index = int(round(anchor["final_s"] * FRAME_RATE))
        raw_index = int(round((anchor["final_s"] + anchor["offset"]) * FRAME_RATE))
        if not (0 <= final_index < len(final_rgb) and 0 <= raw_index < len(raw_rgb)):
            continue
        samples.append((luma_of(final_rgb[final_index]), luma_of(raw_rgb[raw_index])))
    if not samples:
        raise SystemExit("could not take a frame to measure the finished edit's crop")
    crops = []
    for final_luma, raw_luma in samples:
        found = search_crop(final_luma, raw_luma)
        crops.append(refine_crop(final_luma, raw_luma, found))
    # One crop for the whole edit: the candidate with the best median on every sample.
    best = None
    best_scores: list[float] = []
    for crop in crops:
        _, x, y, cw, ch = crop
        scores = []
        for final_luma, raw_luma in samples:
            resized = cv2_resize(raw_luma[y : y + ch, x : x + cw], MATCH_W, MATCH_H)
            scores.append(pair_ncc(final_luma, resized))
        median = float(np.median(scores))
        if best is None or median > best[0]:
            best = (median, crop, scores)
            best_scores = scores
    assert best is not None
    _, chosen, _ = best
    _, x, y, cw, ch = chosen
    return {
        "x": x,
        "y": y,
        "width": cw,
        "height": ch,
        "scale": round(MATCH_W / cw, 4),
        "origin_x": round(x / MATCH_W, 4),
        "origin_y": round(y / MATCH_H, 4),
        "median_ncc": round(float(np.median(best_scores)), 4),
        "min_ncc": round(float(np.min(best_scores)), 4),
        "sample_ncc": [round(value, 4) for value in best_scores],
    }


def search_window(segments_raw: list[list[dict]], index: int, final_frames: int) -> tuple[float, float]:
    left = segments_raw[index]
    right = segments_raw[index + 1]
    start = left[-1]["final_s"] - 0.05
    end = right[0]["final_s"] + 1.05
    if index + 2 < len(segments_raw):
        end = min(end, segments_raw[index + 2][0]["final_s"] - 0.05)
    start = max(0.0, start)
    end = min(end, (final_frames - 1) / FRAME_RATE)
    if end < start + 0.3:
        end = min((final_frames - 1) / FRAME_RATE, start + 0.8)
    return start, end


def _sound_point(sound: dict, jump: dict) -> dict | None:
    if not sound.get("found"):
        return None
    seconds = float(sound["t"])
    return {
        "t": seconds,
        "width_s": sound.get("width_s"),
        "sharp": (sound.get("width_s") or 1) <= 0.045,
        "final_frame": int(np.floor(seconds * FRAME_RATE + 0.5)),
        "raw_out": int(np.floor((seconds + jump["left"]["offset_s"]) * FRAME_RATE + 0.5)),
        "raw_in": int(np.floor((seconds + jump["right"]["offset_s"]) * FRAME_RATE + 0.5)),
        "ncc_out": sound.get("ncc_out_before"),
        "ncc_in": sound.get("ncc_in_at"),
    }


def assemble_jump(name, index, jump, picture, sound, source: str) -> dict:
    row = {
        "recording": name,
        "index": index,
        "kind": "jump",
        "source": source,
        "coarse_final_s": jump.get("coarse_final_s"),
        "offset_out_s": round(jump["left"]["offset_s"], 4),
        "offset_in_s": round(jump["right"]["offset_s"], 4),
        "how": (
            "The finished frame is a zoomed crop of a raw frame. "
            "Each final frame was matched to the raw frame the outgoing shot's "
            "audio offset predicts and to the one the incoming shot predicts. "
            "The join is where that winner changes. A 40 ms audio slice was matched the same way."
        ),
    }
    heard = _sound_point(sound, jump)
    if heard:
        row["audio_join_final_s"] = heard["t"]
        row["audio_join_width_s"] = heard["width_s"]
        row["audio_final_frame"] = heard["final_frame"]
        row["audio_raw_out_frame"] = heard["raw_out"]
        row["audio_raw_in_frame"] = heard["raw_in"]
        row["audio_flank_ncc"] = {"outgoing": heard["ncc_out"], "incoming": heard["ncc_in"]}
    else:
        row["audio_note"] = sound.get("reason")

    seen = None
    if picture.get("found"):
        raw_out = picture["raw_out_picture"] + 1
        raw_in = picture["raw_in_picture"]
        width = picture["incoming_final_frame"] - picture["outgoing_final_frame"]
        seen = {
            "final_in": picture["incoming_final_frame"],
            "final_out": picture["outgoing_final_frame"],
            "raw_out": raw_out,
            "raw_in": raw_in,
            "range": picture["range_final_frames"],
            "uncertain": picture["uncertain_final_frames"],
            "width": width,
            "sharp": picture["sharp"] and raw_in > raw_out,
            "ncc_out": picture["ncc_out"],
            "ncc_in": picture["ncc_in"],
            "trace": picture.get("trace", []),
        }

    def use_picture(status: str, reason: str | None, located_by: str) -> None:
        assert seen is not None
        row.update({
            "status": status,
            "reason": reason,
            "located_by": located_by,
            "final_s": round(seen["final_in"] / FRAME_RATE, 4),
            "final_frame_in": seen["final_in"],
            "final_frame_out": seen["final_out"],
            "final_frame_range": seen["range"],
            "uncertain_final_frames": seen["uncertain"],
            "raw_out_frame": seen["raw_out"],
            "raw_in_frame": seen["raw_in"],
            "raw_out_s": round(seen["raw_out"] / FRAME_RATE, 4),
            "raw_in_s": round(seen["raw_in"] / FRAME_RATE, 4),
            "removed_s": round((seen["raw_in"] - seen["raw_out"]) / FRAME_RATE, 4),
            "picture_ncc_out": seen["ncc_out"],
            "picture_ncc_in": seen["ncc_in"],
            "picture_trace": seen["trace"],
        })

    def use_audio(status: str, reason: str, located_by: str) -> None:
        assert heard is not None
        row.update({
            "status": status,
            "reason": reason,
            "located_by": located_by,
            "final_s": round(heard["t"], 4),
            "final_frame_in": heard["final_frame"],
            "raw_out_frame": heard["raw_out"],
            "raw_in_frame": heard["raw_in"],
            "raw_out_s": round(heard["raw_out"] / FRAME_RATE, 4),
            "raw_in_s": round(heard["raw_in"] / FRAME_RATE, 4),
            "removed_s": round((heard["raw_in"] - heard["raw_out"]) / FRAME_RATE, 4),
        })
        if seen:
            row["final_frame_range"] = seen["range"]
            row["picture_ncc_out"] = seen["ncc_out"]
            row["picture_ncc_in"] = seen["ncc_in"]
            row["picture_trace"] = seen["trace"]
        else:
            start = heard["t"] - (heard["width_s"] or 0)
            row["final_frame_range"] = [
                int(np.floor(start * FRAME_RATE)),
                heard["final_frame"],
            ]

    audio_inside = False
    if seen and heard:
        audio_inside = seen["final_out"] / FRAME_RATE <= heard["t"] <= seen["final_in"] / FRAME_RATE + 1 / FRAME_RATE

    if seen and seen["sharp"]:
        use_picture("pinned", None, "picture")
        # A sound change spread over more than about three frames was not located.
        if heard and (heard["width_s"] or 1) <= 0.12:
            delta = heard["t"] - seen["final_in"] / FRAME_RATE
            row["audio_minus_picture_s"] = round(delta, 4)
            row["audio_minus_picture_frames"] = round(delta * FRAME_RATE, 2)
            if abs(delta) <= 2.5 / FRAME_RATE:
                row["located_by"] = "picture and audio"
            elif abs(delta) > 3 / FRAME_RATE:
                row["av_split"] = True
                row["reason"] = (
                    f"the sound join is {delta * FRAME_RATE:.1f} frames from the picture join"
                )
        elif heard:
            row["audio_note"] = (
                f"the sound change is spread over {heard['width_s'] * 1000:.0f} ms, "
                "so it was not compared with the picture"
            )
            row.pop("audio_raw_out_frame", None)
            row.pop("audio_raw_in_frame", None)
    elif seen and seen["raw_in"] > seen["raw_out"]:
        # A wide run of ties is still a range. Score one end of it and say which.
        if heard and heard["sharp"] and audio_inside:
            use_audio(
                "ambiguous",
                "neighbouring final frames match the two shots about equally; "
                f"the picture allows final frames {seen['range']}, and the sound join is inside that range. "
                "The scores are at the sound join.",
                "audio inside a picture range",
            )
        else:
            use_picture(
                "ambiguous",
                "neighbouring final frames match the two shots about equally; "
                f"the incoming frame could be any of {seen['range']}. "
                "The scores are at the first frame that clearly belongs to the incoming shot.",
                "picture range",
            )
    elif heard and heard["raw_in"] > heard["raw_out"] and (heard["width_s"] or 1) <= 0.25:
        # The picture never separated the two shots. A sound change narrower than
        # a quarter of a second is still a place, and wider than one frame is a range.
        tight = bool(heard["sharp"])
        if seen:
            note = (
                f"the picture stays similar from final frame {seen['range'][0]} "
                f"to {seen['range'][1]}; the sound join"
                + (" is one frame" if tight else f" is spread over {heard['width_s'] * 1000:.0f} ms")
            )
        else:
            note = (
                "the two shots look alike, so this place is the sound join"
                + ("" if tight else f", spread over {heard['width_s'] * 1000:.0f} ms")
            )
        use_audio("pinned" if tight else "ambiguous", note, "audio")
    else:
        row["status"] = "unmeasured"
        row["reason"] = picture.get("reason") or sound.get("reason") or "the join was not found"
        if picture.get("trace"):
            row["picture_trace"] = picture["trace"][-8:]
        return row
    if row["raw_in_frame"] <= row["raw_out_frame"]:
        row["status"] = "unmeasured"
        row["reason"] = "the matched raw frames are not in order, so the join was not scored"
    return row


def locate_trims(name, final_small, raw_small, crop, first, last, probed) -> list[dict]:
    """Head and tail are trims, not joins. Record where the edit starts and ends."""
    del raw_small, crop
    rows = []
    head_raw = int(np.floor((0.5 + first["offset_s"]) * FRAME_RATE + 0.5))
    rows.append({
        "recording": name,
        "kind": "head",
        "source": "alignment",
        "status": "trim",
        "reason": "the opening is a trim, not a join of two shots, so it has no cut scores",
        "final_s": 0.0,
        "raw_out_s": 0.0,
        "raw_in_s": round(max(head_raw, 0) / FRAME_RATE, 4),
        "raw_in_frame": max(head_raw, 0),
        "how": "raw time of a frame half a second into the finished edit, minus that half second",
    })
    tail_final = (len(final_small) - 1) / FRAME_RATE
    tail_raw = int(np.floor((tail_final + last["offset_s"]) * FRAME_RATE + 0.5))
    rows.append({
        "recording": name,
        "kind": "tail",
        "source": "alignment",
        "status": "trim",
        "reason": "the ending is a trim, not a join of two shots, so it has no cut scores",
        "final_s": round(tail_final, 4),
        "raw_out_s": round(tail_raw / FRAME_RATE, 4),
        "raw_out_frame": tail_raw,
        "raw_in_s": round(probed["raw_video"]["duration_s"], 4),
        "how": "raw time of the last finished frame",
    })
    return rows


def attach_scores(row, samples, duration, source, visual, faces, words) -> None:
    if row.get("status") == "unmeasured" or row.get("kind") != "jump":
        return
    out_frame = row["raw_out_frame"]
    in_frame = row["raw_in_frame"]
    if out_frame < 1 or in_frame >= len(visual) or in_frame >= len(faces):
        row["status"] = "unmeasured"
        row["reason"] = "the matched raw frame is outside the decoded video"
        return
    scored = score_join(samples, duration, source, visual, faces, out_frame, in_frame)
    located = row.get("located_by") or ""
    row["scored_at"] = "sound join" if located.startswith("audio") else "picture join"
    row["scores"] = scored
    row.update(words_around(words, out_frame / FRAME_RATE, in_frame / FRAME_RATE))
    audio_out = row.get("audio_raw_out_frame")
    audio_in = row.get("audio_raw_in_frame")
    if (
        audio_out is not None
        and audio_in is not None
        and (audio_out != out_frame or audio_in != in_frame)
        and audio_in > audio_out
        and audio_in < len(faces)
    ):
        row["scores_at_sound_join"] = score_join(
            samples, duration, source, visual, faces, audio_out, audio_in
        )


def _count(rows: list[dict]) -> dict:
    jumps = [row for row in rows if row["kind"] == "jump"]
    return {
        "jumps": len(jumps),
        "pinned": sum(1 for row in jumps if row["status"] == "pinned"),
        "ambiguous": sum(1 for row in jumps if row["status"] == "ambiguous"),
        "unmeasured": sum(1 for row in jumps if row["status"] == "unmeasured"),
        "missed_found": sum(
            1 for row in jumps if row["source"] == "missed-by-alignment" and row["status"] != "unmeasured"
        ),
        "missed_unmeasured": sum(
            1 for row in jumps if row["source"] == "missed-by-alignment" and row["status"] == "unmeasured"
        ),
    }


def check_fixtures(payloads: list[dict]) -> dict:
    """Compare pinned joins with the manifest intervals and with recover()."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_fixture_eval import load_ds, recover

    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    by_recording: dict[str, list[dict]] = {}
    for payload in payloads:
        by_recording[payload["recording"]] = [
            row for row in payload["rows"] if row["kind"] == "jump" and row.get("raw_out_s") is not None
        ]
    audio_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pairs = {name: (wav, final) for name, wav, final in load_pairs()}
    checks = []
    removed = [clip for clip in manifest["clips"] if str(clip["kind"]).startswith("removed")]
    for clip in removed:
        recording = clip["recording"]
        event_a = float(clip["event_start_s"])
        event_b = float(clip["event_end_s"])
        mid = (event_a + event_b) / 2
        rows = by_recording.get(recording, [])
        cover = [
            row for row in rows
            if row["raw_out_s"] - 0.05 <= mid <= row["raw_in_s"] + 0.05
        ]
        chosen = None
        if cover:
            chosen = min(cover, key=lambda row: row["raw_in_s"] - row["raw_out_s"])
        elif rows:
            chosen = min(rows, key=lambda row: abs(((row["raw_out_s"] + row["raw_in_s"]) / 2) - mid))
        entry = {
            "clip": clip["id"],
            "recording": recording,
            "event_s": [event_a, event_b],
            "kind": clip["kind"],
        }
        if chosen is None:
            entry["pinned"] = None
        else:
            inside = chosen["raw_out_s"] <= event_a + 0.05 and event_b - 0.05 <= chosen["raw_in_s"]
            entry["pinned"] = {
                "status": chosen["status"],
                "final_s": chosen.get("final_s"),
                "raw_out_s": chosen["raw_out_s"],
                "raw_in_s": chosen["raw_in_s"],
                "event_inside": inside,
                "slack_before_s": round(event_a - chosen["raw_out_s"], 3),
                "slack_after_s": round(chosen["raw_in_s"] - event_b, 3),
            }
        if recording not in audio_cache:
            wav_rel, final_rel = pairs[recording]
            audio_cache[recording] = (load_ds(ROOT / wav_rel), load_ds(ROOT / final_rel))
        raw_ds, final_ds = audio_cache[recording]
        found = recover(raw_ds, final_ds, event_a, event_b)
        entry["recover"] = {
            "confident": found.get("confident"),
            "decision": found.get("decision"),
            "cut": found.get("cut"),
            "flank_score": found.get("flank_score"),
            "jump_s": found.get("jump_s"),
        }
        if found.get("confident") and found.get("cut") and chosen and chosen.get("raw_out_s") is not None:
            out_d = found["cut"][0] - chosen["raw_out_s"]
            in_d = found["cut"][1] - chosen["raw_in_s"]
            entry["recover_minus_pinned_s"] = [round(out_d, 3), round(in_d, 3)]
            entry["recover_minus_pinned_frames"] = [
                round(out_d * FRAME_RATE, 2),
                round(in_d * FRAME_RATE, 2),
            ]
        checks.append(entry)
    confident = [item for item in checks if item["recover"].get("confident") and item["recover"].get("decision") == "cut"]
    compared = [item for item in confident if "recover_minus_pinned_frames" in item]
    deltas = [max(abs(item["recover_minus_pinned_frames"][0]), abs(item["recover_minus_pinned_frames"][1])) for item in compared]
    inside = [item for item in checks if item.get("pinned") and item["pinned"].get("event_inside")]
    return {
        "removed_clips": len(checks),
        "event_inside_a_pinned_removal": len(inside),
        "recover_confident_cuts": len(confident),
        "recover_compared": len(compared),
        "recover_max_abs_frames": None if not deltas else round(float(max(deltas)), 2),
        "recover_median_abs_frames": None if not deltas else round(float(np.median(deltas)), 2),
        "clips": checks,
    }


def summarize(payloads: list[dict], checks: dict) -> str:
    lines = ["# Hand-made cuts, measured", ""]
    lines.append(
        "These are the cuts in the finished edits, scored with the same audio and "
        "picture measures the tools report. They are a reference for reading the "
        "numbers, not a target and not a ground truth."
    )
    lines.append("")
    total = {"pinned": 0, "ambiguous": 0, "unmeasured": 0, "jumps": 0, "missed_found": 0}
    for payload in payloads:
        counts = _count(payload["rows"])
        for key in total:
            total[key] += counts[key]
        crop = payload["crop"]
        lines.append(
            f"- **{payload['recording']}**: {counts['pinned']} pinned, "
            f"{counts['ambiguous']} ambiguous, {counts['unmeasured']} unmeasured "
            f"of {counts['jumps']} joins "
            f"(crop {crop['scale']:.2f}x, match ncc {crop['median_ncc']:.3f}). "
            f"Ran in {payload['timing_s']['total_s']}s."
        )
    lines.append("")
    lines.append(
        f"Overall joins: {total['jumps']}. Pinned {total['pinned']}, "
        f"ambiguous {total['ambiguous']}, unmeasured {total['unmeasured']}. "
        f"Offset steps the alignment's 0.08 s threshold ignored, and that the picture "
        f"confirmed as a separate join: {total['missed_found']}."
    )
    lines.append("")
    deltas = []
    for payload in payloads:
        for row in payload["rows"]:
            if row["kind"] == "jump" and row.get("audio_minus_picture_frames") is not None:
                deltas.append(row["audio_minus_picture_frames"])
    if deltas:
        values = np.array(deltas)
        lines.append(
            f"Sound join minus picture join: median {np.median(values):.2f} frames, "
            f"p10 {np.percentile(values, 10):.2f}, p90 {np.percentile(values, 90):.2f} "
            f"(negative means the sound changes first). n={len(deltas)}."
        )
        lines.append("")
    lines.append("## Scores of the pinned joins")
    lines.append("")
    lines.append(
        "Each row is scored at the frame it names. A row located by the picture uses "
        "that picture join for both the audio and the picture numbers. A row located "
        "by the sound uses the sound join for both. When the two joins differ, the "
        "other one is stored on the row and is not in this table. An ambiguous row "
        "is one frame of its stated range. Lower is more alike, or quieter."
    )
    lines.append("")
    scored = [
        row for payload in payloads for row in payload["rows"]
        if row["kind"] == "jump" and row["status"] == "pinned" and isinstance(row.get("scores"), dict)
        and "audio" in row["scores"]
    ]
    amb = [
        row for payload in payloads for row in payload["rows"]
        if row["kind"] == "jump" and row["status"] == "ambiguous" and isinstance(row.get("scores"), dict)
        and "audio" in row["scores"]
    ]
    lines.append(_score_table("Pinned joins", scored, payloads))
    if amb:
        lines.append("")
        lines.append(_score_table("Ambiguous joins (a range of frames matched)", amb, payloads))
    lines.append("")
    lines.append("## By recording, pinned medians")
    lines.append("")
    lines.append("| recording | n | audio | visual | gaze | mouth | expression | head |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for payload in payloads:
        rows = [
            row for row in payload["rows"]
            if row["kind"] == "jump" and row["status"] == "pinned" and isinstance(row.get("scores"), dict)
            and "picture" in row["scores"]
        ]
        lines.append(
            "| {name} | {n} | {audio} | {visual} | {gaze} | {mouth} | {expression} | {head} |".format(
                name=payload["recording"],
                n=len(rows),
                audio=_med(rows, "audio", "score"),
                visual=_med(rows, "picture", "visual"),
                gaze=_med(rows, "picture", "gaze"),
                mouth=_med(rows, "picture", "mouth"),
                expression=_med(rows, "picture", "expression"),
                head=_med(rows, "picture", "head"),
            )
        )
    lines.append("")
    lines.append("## Checks")
    lines.append("")
    shifts = []
    overlaps = []
    for clip in checks["clips"]:
        pinned = clip.get("pinned")
        if not pinned or pinned.get("raw_out_s") is None:
            continue
        event_a, event_b = clip["event_s"]
        shifts.append(pinned["raw_out_s"] - event_a)
        duration = event_b - event_a
        overlap = max(0.0, min(event_b, pinned["raw_in_s"]) - max(event_a, pinned["raw_out_s"]))
        overlaps.append(overlap / duration if duration else 0.0)
    shift_txt = "n/a" if not shifts else f"{float(np.median(shifts)):.2f}s"
    overlap_txt = "n/a" if not overlaps else f"{float(np.median(overlaps)):.2f}"
    lines.append(
        f"Of {checks['removed_clips']} removed fixture clips, "
        f"{checks['event_inside_a_pinned_removal']} have the hand-recorded event "
        f"fully inside the measured removal. The event overlaps the removal "
        f"(median {overlap_txt} of the event) and the measured cut starts a median of "
        f"{shift_txt} later than the note, so the note is a label of the same passage, "
        f"not the edit boundary. "
        f"recover() was confident on {checks['recover_confident_cuts']} cuts; "
        f"{checks['recover_compared']} of those could be compared, "
        f"median absolute difference {checks['recover_median_abs_frames']} frames, "
        f"worst {checks['recover_max_abs_frames']} frames."
    )
    lines.append("")
    lines.append("Rerun from the repository root: `uv run python scripts/measure_finished_cuts.py`.")
    lines.append("")
    return "\n".join(lines)


def _med(rows: list[dict], group: str, key: str) -> str:
    values = []
    for row in rows:
        block = row["scores"].get(group) or {}
        value = block.get(key)
        if value is not None:
            values.append(value)
    if not values:
        return ""
    return f"{float(np.median(values)):.3f}"


def _score_table(title: str, rows: list[dict], payloads: list[dict]) -> str:
    # Pooled uncut reference across recordings, visual and face separately.
    reference = _pool_uncut(payloads)
    fields = [
        ("audio score", "audio", "score", "audio"),
        ("louder edge dB", "audio", "louder_edge_db", None),
        ("visual", "picture", "visual", "visual"),
        ("mean abs diff", "picture", "mean_abs_diff", "mean_abs_diff"),
        ("gaze", "picture", "gaze", "gaze"),
        ("mouth", "picture", "mouth", "mouth"),
        ("expression", "picture", "expression", "expression"),
        ("head", "picture", "head", "head"),
        ("rotation deg", "picture", "rotation_delta_deg", "rotation_delta_deg"),
        ("translation", "picture", "translation_delta", "translation_delta"),
    ]
    lines = [f"### {title}", "", "| measure | n | p10 | p50 | p90 | uncut, similar to |", "| --- | ---: | ---: | ---: | ---: | --- |"]
    for label, group, key, ref_key in fields:
        values = []
        for row in rows:
            block = row["scores"].get(group) or {}
            value = block.get(key)
            if value is not None:
                values.append(float(value))
        if not values:
            lines.append(f"| {label} | 0 |  |  |  |  |")
            continue
        data = np.array(values)
        median = float(np.median(data))
        like = nearest_lag(median, reference, ref_key) if ref_key else None
        lines.append(
            f"| {label} | {len(values)} | {np.percentile(data, 10):.3f} | "
            f"{median:.3f} | {np.percentile(data, 90):.3f} | {like or ''} |"
        )
    lines.append("")
    lines.append(
        "Uncut reference, median by gap. Each cell is the mean of the four recordings' medians:"
    )
    lines.append("")
    lines.append("| gap | visual | mad | gaze | mouth | expression | head | rotation | translation |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for lag in LAGS:
        block = reference.get(str(lag), {})
        lines.append(
            "| {lag} | {visual} | {mad} | {gaze} | {mouth} | {expression} | {head} | {rotation} | {translation} |".format(
                lag=lag,
                visual=_ref(block, "visual"),
                mad=_ref(block, "mean_abs_diff"),
                gaze=_ref(block, "gaze"),
                mouth=_ref(block, "mouth"),
                expression=_ref(block, "expression"),
                head=_ref(block, "head"),
                rotation=_ref(block, "rotation_delta_deg"),
                translation=_ref(block, "translation_delta"),
            )
        )
    return "\n".join(lines)


def _ref(block: dict, key: str) -> str:
    item = block.get(key)
    if not item or item.get("p50") is None:
        return ""
    return f"{item['p50']:.3f}"


def _pool_uncut(payloads: list[dict]) -> dict:
    """Average of per-recording medians is the wrong pool. Recompute is not possible
    without the pairs, so report the unweighted mean of the four medians, and keep
    each recording's own table in the JSON. The 'similar to' column uses that mean.
    """
    pooled = {}
    for lag in LAGS:
        pooled[str(lag)] = {}
        for key in (
            "visual", "mean_abs_diff", "gaze", "mouth", "expression", "head",
            "rotation_delta_deg", "translation_delta",
        ):
            medians = []
            for payload in payloads:
                if key in ("visual", "mean_abs_diff"):
                    block = payload["uncut"]["visual"].get(str(lag), {}).get(key)
                else:
                    block = payload["uncut"]["face"].get(str(lag), {}).get(key)
                if block and block.get("p50") is not None:
                    medians.append(block["p50"])
            if medians:
                pooled[str(lag)][key] = {"p50": float(np.mean(medians))}
    return pooled


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the cuts in the finished edits.")
    parser.add_argument("recording", nargs="*", help="Optional recording id. Default: all four.")
    args = parser.parse_args()
    sources = recording_sources()
    wanted = set(args.recording)
    OUT.mkdir(parents=True, exist_ok=True)
    payloads = []
    for name, wav_rel, final_rel in load_pairs():
        if wanted and name not in wanted:
            continue
        payloads.append(measure_recording(name, wav_rel, final_rel, sources))
    checks = check_fixtures(payloads) if not wanted or wanted >= {
        "ai-agents", "client-project-scoping", "reranking", "semantic-similarity"
    } else {"clips": [], "note": "fixture check runs only with all four recordings"}
    summary = summarize(payloads, checks if "removed_clips" in checks else {
        "removed_clips": 0,
        "event_inside_a_pinned_removal": 0,
        "recover_confident_cuts": 0,
        "recover_compared": 0,
        "recover_median_abs_frames": None,
        "recover_max_abs_frames": None,
    })
    document = {
        "note": (
            "Hand-made cuts measured for reference. Not ground truth, and no score "
            "was adjusted to agree with them."
        ),
        "recordings": payloads,
        "checks": checks,
    }
    (OUT / "finished-cuts.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)


if __name__ == "__main__":
    main()
