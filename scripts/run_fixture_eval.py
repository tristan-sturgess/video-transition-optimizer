"""Run evaluate and optimize on the fixture clips and compare with the final edits.

One-off. The tools themselves live in video_transition.cuts.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from video_transition.cuts import apply_face, apply_visual, evaluate, nearest_frame, optimize, parse_request
from video_transition.faces import (
    FACE_HEIGHT,
    FACE_WIDTH,
    HEAD_SMOOTH,
    measure_head,
    score_face_pair,
)
from video_transition.frames import compare_frames, read_downscaled_video
from video_transition.media import probe_file, read_pcm
from video_transition.view import load_transcript

ROOT = Path(__file__).resolve().parents[1]
SR = 44100
DS = 5  # correlation rate 8820 Hz
PAD = 0.35  # how far the search may move, kept inside the pause when the pause has a frame
FRAME = 1 / 24

FINALS = {
    "ai-agents": next((ROOT / "samples/ai agents").glob("*.mp4")),
    "client-project-scoping": next((ROOT / "samples/client project scoping").glob("*.mp4")),
    "reranking": next((ROOT / "samples/reranking").glob("*.mp4")),
    "semantic-similarity": next((ROOT / "samples/semantic similarity").glob("*.mp4")),
}


def load_ds(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-map", "0:a:0", "-vn", "-f", "s16le", "-ac", "1", "-ar", str(SR),
        "-c:a", "pcm_s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.decode()[:300])
    pcm = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)
    return pcm[::DS]


def fft_valid(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    n = needle.size
    m = haystack.size
    size = 1 << (m + n - 1).bit_length()
    product = np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size))
    return np.fft.irfft(product, size)[: m - n + 1]


def locate(needle: np.ndarray, haystack: np.ndarray) -> tuple[float, float]:
    rate = SR / DS
    centered = needle - needle.mean()
    norm = np.linalg.norm(centered)
    if norm == 0 or haystack.size <= needle.size:
        return 0.0, 0.0
    corr = fft_valid(haystack, centered)
    n = centered.size
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * norm)
    lag = int(np.argmax(ncc))
    return lag / rate, float(ncc[lag])


def piece(pcm: np.ndarray, start: float, length: float) -> np.ndarray:
    rate = SR / DS
    a = int(round(start * rate))
    b = a + int(round(length * rate))
    a = max(0, min(pcm.size, a))
    b = max(a, min(pcm.size, b))
    return pcm[a:b]


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or a.size != b.size:
        return -1.0
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def recover(raw: np.ndarray, final: np.ndarray, event_a: float, event_b: float) -> dict:
    """Find whether the final edit joins the audio around this event, and where."""
    rate = SR / DS
    before_t, before_s = locate(piece(raw, event_a - 0.85, 0.40), final)
    after_t, after_s = locate(piece(raw, event_b + 0.20, 0.40), final)
    # A second, wider flank if the first landed on silence and scored poorly.
    if before_s < 0.8:
        alt_t, alt_s = locate(piece(raw, event_a - 1.6, 0.40), final)
        if alt_s > before_s:
            before_t, before_s = alt_t, alt_s
            before_raw = event_a - 1.6
        else:
            before_raw = event_a - 0.85
    else:
        before_raw = event_a - 0.85
    after_raw = event_b + 0.20
    offset_before = before_t - before_raw
    offset_after = after_t - after_raw
    jump = offset_before - offset_after
    confident = before_s >= 0.8 and after_s >= 0.8
    if not confident:
        return {
            "confident": False,
            "before_score": round(before_s, 3),
            "after_score": round(after_s, 3),
            "jump_s": None,
            "cut": None,
        }
    if abs(jump) < 0.08:
        return {
            "confident": True,
            "decision": "kept",
            "before_score": round(before_s, 3),
            "after_score": round(after_s, 3),
            "jump_s": round(jump, 3),
            "cut": None,
        }
    if jump < 0:
        # The audio after the event matched somewhere earlier. That is not a join.
        return {
            "confident": False,
            "before_score": round(before_s, 3),
            "after_score": round(after_s, 3),
            "jump_s": round(jump, 3),
            "cut": None,
        }
    # Search the outgoing boundary. The incoming boundary is one `jump` later.
    flank = int(0.12 * rate)
    best = None
    guess = event_a
    for step in range(-120, 121):
        raw_out = guess + step * 0.005
        raw_in = raw_out + jump
        join = raw_out + offset_before
        if min(raw_out, raw_in, join) < 0.15:
            continue
        pre = int(round(join * rate))
        out_i = int(round(raw_out * rate))
        in_i = int(round(raw_in * rate))
        if pre + flank > final.size or in_i + flank > raw.size or out_i - flank < 0:
            continue
        score = ncc(final[pre - flank : pre], raw[out_i - flank : out_i])
        score += ncc(final[pre : pre + flank], raw[in_i : in_i + flank])
        if best is None or score > best[0]:
            best = (score, raw_out, raw_in)
    assert best is not None
    return {
        "confident": best[0] >= 1.3,
        "decision": "cut",
        "before_score": round(before_s, 3),
        "after_score": round(after_s, 3),
        "jump_s": round(jump, 3),
        "flank_score": round(best[0], 3),
        "cut": [round(best[1], 3), round(best[2], 3)],
    }


def _contains_frame(start: float, end: float) -> bool:
    first = math.ceil((start - 1e-6) * 24)
    last = math.floor((end + 1e-6) * 24)
    return last >= first


def build_windows(words, event_a: float, event_b: float, *, protect: bool = True) -> dict:
    """Search windows for one fixture event.

    The 0.35 s pad stays in the pause when that pause contains a frame, and
    that neighbor is passed as protected speech, so a short word such as "to"
    is not part of the search. When the pause is shorter than a frame, that
    side keeps the old pad and is not protected: the word and the removal
    leave no frame that satisfies both. `protect=False` is the first report's
    windows, kept so the two changes can be scored apart.
    """
    targets = [word for word in words if event_a <= (word.start + word.end) / 2 <= event_b]
    target_ids = {id(word) for word in targets}
    note = None
    if targets:
        req = (targets[0].start, targets[-1].end)
        if req[1] <= req[0]:
            req = (req[0], req[0] + FRAME)
            note = "the target word has no duration; the required removal is one frame"
    else:
        req = (event_a, event_b)
        note = "no timestamped word has its midpoint inside the event; the event interval is the required removal"
    prev = None
    nxt = None
    for word in words:
        if id(word) in target_ids:
            continue
        if word.end <= req[0] + 0.02:
            prev = word
        if nxt is None and word.start >= req[1] - 0.02:
            nxt = word
    old_out = (prev.end - PAD) if prev is not None else req[0] - 0.40
    old_in = (nxt.start + PAD) if nxt is not None else req[1] + 0.40
    out_in_pause = False
    in_in_pause = False
    if protect:
        out_lo = prev.end if prev is not None else req[0] - PAD
        in_hi = nxt.start if nxt is not None else req[1] + PAD
        # A pause shorter than a frame has nowhere to put the pad except into
        # the word. Keep the old pad there. Protecting that word as well would
        # leave no legal frame, because the removal and the word overlap.
        if out_lo >= req[0] or not _contains_frame(max(0.0, out_lo), req[0]):
            out_lo = old_out
            note = "the outgoing pause has no frame; the 0.35 s pad stays"
        else:
            out_in_pause = True
        if in_hi <= req[1] or not _contains_frame(req[1], in_hi):
            in_hi = old_in
            note = "the incoming pause has no frame; the 0.35 s pad stays"
        else:
            in_in_pause = True
    else:
        out_lo = old_out
        in_hi = old_in
    out_hi = req[0]
    in_lo = req[1]
    if out_lo >= out_hi:
        out_lo = out_hi - 0.40
        note = "the previous word overlaps the target; the outgoing window is 0.40 s wide"
    if in_hi <= in_lo:
        in_hi = in_lo + 0.40
        note = "the next word overlaps the target; the incoming window is 0.40 s wide"
    protected: list[tuple[float, float]] = []
    if protect:
        # Only the side whose pad fits in the pause. The protected range is the
        # neighbor outside the required removal, so a frame that still lands in
        # the word is rejected.
        if out_in_pause and prev is not None:
            end = min(prev.end, req[0])
            if end - prev.start > 0.01:
                protected.append((prev.start, end))
        if in_in_pause and nxt is not None:
            start = max(nxt.start, req[1])
            if nxt.end - start > 0.01:
                protected.append((start, nxt.end))
    return {
        "required": req,
        "outgoing": (max(0.0, out_lo), out_hi),
        "incoming": (in_lo, in_hi),
        "protected": protected,
        "note": note,
        "targets": [word.text for word in targets],
        "prev": None if prev is None else prev.text,
        "next": None if nxt is None else nxt.text,
    }


def to_clip(window: tuple[float, float], origin: float, duration: float) -> list[float] | None:
    start = max(0.0, window[0] - origin)
    end = min(duration - 0.01, window[1] - origin)
    if end - start < FRAME:
        return None
    return [round(start, 6), round(end, 6)]


def louder(candidate: dict | None) -> float | None:
    if candidate is None:
        return None
    value = candidate.get("louder_edge_db")
    if value is None and any("digital silence" in note for note in candidate.get("warnings", [])):
        return -200.0
    return value


def frame_delta(candidate: dict, ref_out: float, ref_in: float) -> tuple[int, int]:
    return (
        candidate["outgoing_frame"] - nearest_frame(ref_out),
        candidate["incoming_frame"] - nearest_frame(ref_in),
    )


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    transcripts = {}
    unmeasured = {}
    for audio in manifest["audio"]:
        path = ROOT / "fixtures" / audio["transcript"]
        transcripts[audio["id"]] = load_transcript(path)
        unmeasured[audio["id"]] = json.loads(path.read_text(encoding="utf-8")).get("unmeasured", [])

    print("loading final edits", flush=True)
    raw_ds = {}
    final_ds = {}
    for audio in manifest["audio"]:
        if audio["id"] not in FINALS:
            continue
        print(f"  {audio['id']}", flush=True)
        raw_ds[audio["id"]] = load_ds(ROOT / audio["source_wav"])
        final_ds[audio["id"]] = load_ds(FINALS[audio["id"]])

    results = []
    for clip in manifest["clips"]:
        recording = clip["recording"]
        origin = clip["raw_start_s"]
        path = ROOT / "fixtures" / clip["file"]
        info = probe_file(path)
        samples = np.frombuffer(read_pcm(path), dtype="<i2")
        source = {
            "path": info.path.resolve().as_posix(),
            "duration_seconds": round(info.duration_seconds, 3),
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "frame_rate": 24,
            "video": info.video is not None,
        }
        windows = build_windows(transcripts[recording].words, clip["event_start_s"], clip["event_end_s"])
        out_w = to_clip(windows["outgoing"], origin, info.duration_seconds)
        in_w = to_clip(windows["incoming"], origin, info.duration_seconds)
        req = to_clip(windows["required"], origin, info.duration_seconds)
        protected = []
        for start, end in windows["protected"]:
            clipped = to_clip((start, end), origin, info.duration_seconds)
            if clipped is not None and clipped[1] > clipped[0]:
                protected.append(clipped)
        reference = recover(raw_ds[recording], final_ds[recording], clip["event_start_s"], clip["event_end_s"])
        row = {
            "id": clip["id"],
            "kind": clip["kind"],
            "note": clip["note"],
            "recording": recording,
            "unmeasured": unmeasured[recording],
            "window_note": windows["note"],
            "targets": windows["targets"],
            "manifest": [clip["event_start_s"], clip["event_end_s"]],
            "reference": reference,
            "request": None,
            "optimize": None,
            "naive": None,
            "reference_score": None,
        }
        if out_w is None or in_w is None or req is None:
            row["optimize"] = {"infeasible": "the search window does not fit in the clip"}
            results.append(row)
            print(f"{clip['id']}: window does not fit", flush=True)
            continue
        body = {
            "outgoing_window_s": out_w,
            "incoming_window_s": in_w,
            "constraints": {"required_removal_s": req, "protected_speech_s": protected},
            "top_k": 5,
        }
        row["request"] = {
            "outgoing_raw": [round(origin + out_w[0], 3), round(origin + out_w[1], 3)],
            "incoming_raw": [round(origin + in_w[0], 3), round(origin + in_w[1], 3)],
            "required_raw": [round(origin + req[0], 3), round(origin + req[1], 3)],
            "protected": [
                [round(origin + start, 3), round(origin + end, 3)] for start, end in protected
            ],
            "neighbors": [windows["prev"], windows["next"]],
        }
        started = time.perf_counter()
        optimized = optimize(samples, info.duration_seconds, parse_request(body, need_cut=False), source)
        ref_out = nearest_frame(clip["event_start_s"] - origin)
        ref_in = nearest_frame(clip["event_end_s"] - origin)
        through = ref_in
        if optimized.get("best") is not None:
            through = max(
                through,
                optimized["best"]["incoming_frame"],
                *[item["incoming_frame"] for item in optimized["alternatives"]],
            )
        pixels = read_downscaled_video(path, through)
        apply_visual(optimized, pixels, 0)
        face_pixels = read_downscaled_video(
            path, through + HEAD_SMOOTH - 1, width=FACE_WIDTH, height=FACE_HEIGHT
        )
        apply_face(optimized, face_pixels, 0)
        row["elapsed_s"] = round(time.perf_counter() - started, 3)
        row["optimize"] = _shrink(optimized, origin)
        row["visual_manifest"] = _visual_at(pixels, ref_out, ref_in)
        row["visual_span"] = {
            "frames_read": int(pixels.shape[0]),
            "ssim_min": _ssim_span(pixels),
        }
        row["face_manifest"] = _face_at(face_pixels, ref_out, ref_in)
        row["face_span"] = _face_span(face_pixels)
        row["head_manifest"] = _head_at(face_pixels, ref_out, ref_in)
        row["head_span"] = _head_span(face_pixels)

        naive_out = _outward_frame(windows["required"][0], origin, side="out")
        naive_in = _outward_frame(windows["required"][1], origin, side="in")
        row["naive"] = _score_clip(samples, info.duration_seconds, source, naive_out, naive_in, origin)

        ref_cut = reference.get("cut")
        ref_times = ref_cut if ref_cut else [clip["event_start_s"], clip["event_end_s"]]
        ref_out = nearest_frame(ref_times[0] - origin)
        ref_in = nearest_frame(ref_times[1] - origin)
        row["reference_frames_raw"] = [
            round(origin + ref_out / 24, 3),
            round(origin + ref_in / 24, 3),
        ]
        row["reference_score"] = _score_clip(samples, info.duration_seconds, source, ref_out, ref_in, origin)
        row["comparison"] = _compare(row, origin)
        results.append(row)
        comp = row["comparison"]
        print(
            f"{clip['id']}: {comp['placement']}  best {comp['best_delta_frames']}  "
            f"closer {comp['closest_delta_frames']}  vs naive {comp['versus_naive']}  "
            f"ref {reference.get('decision')} jump {reference.get('jump_s')}",
            flush=True,
        )

    destination = ROOT / "out" / "fixture-results.json"
    destination.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = _visual_summary(results)
    summary_path = ROOT / "out" / "video-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    face_summary = _face_summary(results)
    face_path = ROOT / "out" / "face-summary.json"
    face_path.write_text(json.dumps(face_summary, indent=2) + "\n", encoding="utf-8")
    head_summary = _head_summary(results)
    head_path = ROOT / "out" / "head-summary.json"
    head_path.write_text(json.dumps(head_summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}", flush=True)
    print(json.dumps(head_summary["headline"], indent=2), flush=True)


def _visual_at(pixels: np.ndarray, out_frame: int, in_frame: int) -> dict | None:
    if out_frame < 1 or in_frame < 0:
        return None
    if out_frame - 1 >= len(pixels) or in_frame >= len(pixels):
        return None
    stats = compare_frames(pixels[out_frame - 1], pixels[in_frame])
    stats["outgoing_frame"] = out_frame
    stats["incoming_frame"] = in_frame
    return stats


def _face_at(pixels: np.ndarray, out_frame: int, in_frame: int) -> dict | None:
    if out_frame < 1 or in_frame < 0:
        return None
    if out_frame - 1 >= len(pixels) or in_frame >= len(pixels):
        return None
    stats = score_face_pair(pixels[out_frame - 1], pixels[in_frame])
    stats["outgoing_frame"] = out_frame
    stats["incoming_frame"] = in_frame
    return stats


def _face_span(pixels: np.ndarray) -> dict:
    """Face SSIM of ordinary steps, so a join can be compared with no cut at all."""

    def pack(values: list[float]) -> dict | None:
        if not values:
            return None
        return {
            "min": round(min(values), 4),
            "median": round(float(np.median(values)), 4),
            "max": round(max(values), 4),
            "n": len(values),
        }

    def take(step: int, stride: int) -> list[float]:
        values = []
        for index in range(0, len(pixels) - step, stride):
            stats = score_face_pair(pixels[index], pixels[index + step])
            if stats["ssim"] is not None:
                values.append(stats["ssim"])
        return values

    return {"adjacent": pack(take(1, 6)), "one_second": pack(take(24, 12))}


def _head_at(pixels: np.ndarray, out_frame: int, in_frame: int) -> dict | None:
    if out_frame < 1 or in_frame < 0:
        return None
    if out_frame - 1 >= len(pixels) or in_frame >= len(pixels):
        return None
    stats = measure_head(pixels, out_frame - 1, in_frame)
    stats["outgoing_frame"] = out_frame
    stats["incoming_frame"] = in_frame
    return stats


def _head_span(pixels: np.ndarray) -> dict:
    """Smoothed head jump of ordinary steps. This is the noise floor."""

    def pack(values: list[float]) -> dict | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))
        return {
            "min": round(min(values), 4),
            "median": round(float(np.median(values)), 4),
            "p90": round(ordered[index], 4),
            "max": round(max(values), 4),
            "n": len(values),
        }

    def take(step: int, stride: int) -> dict:
        jumps = []
        shared = []
        start = HEAD_SMOOTH
        stop = len(pixels) - step - HEAD_SMOOTH
        for index in range(start, max(start, stop), stride):
            stats = measure_head(pixels, index, index + step)
            if stats["head_jump"] is not None:
                jumps.append(stats["head_jump"])
            if stats["shared_ssim"] is not None:
                shared.append(stats["shared_ssim"])
        return {"jump": pack(jumps), "shared_ssim": pack(shared)}

    return {"adjacent": take(1, 6), "one_second": take(24, 12)}


def _face_summary(results: list[dict]) -> dict:
    """Same questions as the whole-frame report, using the face crop."""
    removed = [row for row in results if str(row["kind"]).startswith("removed")]
    kept = [row for row in results if str(row["kind"]).startswith("kept")]
    rows = []
    his_smoother = 0
    near_closer = 0
    near_groups = 0
    gaps = []
    missing = 0
    for row in removed:
        best = row["optimize"]["best"]
        manifest = row.get("face_manifest")
        if (
            best is None
            or manifest is None
            or best.get("face_ssim") is None
            or manifest.get("ssim") is None
        ):
            missing += 1
            rows.append({"id": row["id"], "missing": True})
            continue
        candidates = [best, *row["optimize"]["alternatives"]]
        best_delta = tuple(row["comparison"]["best_delta_frames"])
        best_level = _level(best)
        near = []
        for candidate in candidates:
            level = _level(candidate)
            if best_level is None or level is None or candidate.get("face_ssim") is None:
                continue
            if level <= best_level + 1.0:
                delta = (
                    candidate["outgoing_frame"] - manifest["outgoing_frame"],
                    candidate["incoming_frame"] - manifest["incoming_frame"],
                )
                near.append((candidate, delta))
        if len(near) >= 2:
            near_groups += 1
        smoothest = max(near, key=lambda item: item[0]["face_ssim"]) if near else None
        closer = False
        if smoothest is not None and _worse(smoothest[1]) < _worse(best_delta):
            closer = True
            near_closer += 1
        if manifest["ssim"] > best["face_ssim"] + 0.001:
            his_smoother += 1
        gaps.append(round(manifest["ssim"] - best["face_ssim"], 4))
        rows.append({
            "id": row["id"],
            "kind": row["kind"],
            "best_delta_frames": list(best_delta),
            "manifest_ssim": manifest["ssim"],
            "manifest_mad": manifest["mean_abs_diff"],
            "best_ssim": best["face_ssim"],
            "best_mad": best["face_mean_abs_diff"],
            "best_frame_ssim": best.get("ssim"),
            "his_smoother": manifest["ssim"] > best["face_ssim"] + 0.001,
            "near_count": len(near),
            "smoothest_is_closer": closer,
            "smoothest_delta": list(smoothest[1]) if smoothest else None,
            "smoothest_ssim": smoothest[0]["face_ssim"] if smoothest else None,
            "returned": [
                {
                    "delta": [
                        candidate["outgoing_frame"] - manifest["outgoing_frame"],
                        candidate["incoming_frame"] - manifest["incoming_frame"],
                    ],
                    "face_ssim": candidate.get("face_ssim"),
                    "face_mad": candidate.get("face_mean_abs_diff"),
                    "frame_ssim": candidate.get("ssim"),
                    "louder_db": candidate.get("louder_edge_db"),
                }
                for candidate in candidates
            ],
            "adjacent": (row.get("face_span") or {}).get("adjacent"),
            "one_second": (row.get("face_span") or {}).get("one_second"),
            "outgoing_box": manifest.get("outgoing_box"),
            "incoming_box": manifest.get("incoming_box"),
            "best_outgoing_box": best.get("outgoing_face_box"),
            "best_incoming_box": best.get("incoming_face_box"),
        })

    def values(group, key):
        found = []
        for row in group:
            best = row["optimize"]["best"]
            if best and best.get(key) is not None:
                found.append(best[key])
        return found

    return {
        "headline": {
            "removed": len(removed),
            "kept": len(kept),
            "missing": missing,
            "his_ssim_higher": his_smoother,
            "near_quiet_groups": near_groups,
            "smoothest_near_cut_closer": near_closer,
            "ssim_gap_manifest_minus_best": {
                "min": min(gaps) if gaps else None,
                "median": round(float(np.median(gaps)), 4) if gaps else None,
                "max": max(gaps) if gaps else None,
            },
            "best_face_ssim_removed": _pack_values(values(removed, "face_ssim")),
            "best_face_ssim_kept": _pack_values(values(kept, "face_ssim")),
            "best_face_mad_removed": _pack_values(values(removed, "face_mean_abs_diff")),
            "best_face_mad_kept": _pack_values(values(kept, "face_mean_abs_diff")),
        },
        "removed": rows,
        "kept": [
            {
                "id": row["id"],
                "best_face_ssim": row["optimize"]["best"].get("face_ssim") if row["optimize"]["best"] else None,
                "best_face_mad": row["optimize"]["best"].get("face_mean_abs_diff") if row["optimize"]["best"] else None,
                "manifest_ssim": (row.get("face_manifest") or {}).get("ssim"),
                "manifest_mad": (row.get("face_manifest") or {}).get("mean_abs_diff"),
                "adjacent": (row.get("face_span") or {}).get("adjacent"),
                "one_second": (row.get("face_span") or {}).get("one_second"),
            }
            for row in kept
        ],
    }


def _head_summary(results: list[dict]) -> dict:
    """Smaller head_jump is a smaller move. Audio order is left alone."""
    removed = [row for row in results if str(row["kind"]).startswith("removed")]
    kept = [row for row in results if str(row["kind"]).startswith("kept")]
    rows = []
    his_smaller = 0
    near_closer = 0
    near_groups = 0
    above_floor = 0
    gaps = []
    missing = 0
    for row in removed:
        best = row["optimize"]["best"]
        manifest = row.get("head_manifest") or {}
        if best is None or best.get("head_jump") is None or manifest.get("head_jump") is None:
            missing += 1
            rows.append({"id": row["id"], "missing": True})
            continue
        candidates = [best, *row["optimize"]["alternatives"]]
        best_delta = tuple(row["comparison"]["best_delta_frames"])
        best_level = _level(best)
        near = []
        for candidate in candidates:
            level = _level(candidate)
            if best_level is None or level is None or candidate.get("head_jump") is None:
                continue
            if level <= best_level + 1.0:
                delta = (
                    candidate["outgoing_frame"] - manifest["outgoing_frame"],
                    candidate["incoming_frame"] - manifest["incoming_frame"],
                )
                near.append((candidate, delta))
        if len(near) >= 2:
            near_groups += 1
        smallest = min(near, key=lambda item: item[0]["head_jump"]) if near else None
        closer = False
        if smallest is not None and _worse(smallest[1]) < _worse(best_delta):
            closer = True
            near_closer += 1
        if manifest["head_jump"] + 0.01 < best["head_jump"]:
            his_smaller += 1
        gaps.append(round(manifest["head_jump"] - best["head_jump"], 4))
        floor = ((row.get("head_span") or {}).get("adjacent") or {}).get("jump") or {}
        one_second = ((row.get("head_span") or {}).get("one_second") or {}).get("jump") or {}
        if floor.get("p90") is not None and best["head_jump"] > floor["p90"]:
            above_floor += 1
        rows.append({
            "id": row["id"],
            "best_delta_frames": list(best_delta),
            "manifest_jump": manifest["head_jump"],
            "manifest_shift": manifest.get("head_shift"),
            "manifest_scale": manifest.get("head_scale"),
            "manifest_dx": manifest.get("head_dx"),
            "manifest_dy": manifest.get("head_dy"),
            "manifest_shared": manifest.get("shared_ssim"),
            "best_jump": best["head_jump"],
            "best_shift": best.get("head_shift"),
            "best_scale": best.get("head_scale"),
            "best_dx": best.get("head_dx"),
            "best_dy": best.get("head_dy"),
            "best_shared": best.get("shared_ssim"),
            "his_smaller": manifest["head_jump"] + 0.01 < best["head_jump"],
            "near_count": len(near),
            "smallest_is_closer": closer,
            "smallest_delta": list(smallest[1]) if smallest else None,
            "smallest_jump": smallest[0]["head_jump"] if smallest else None,
            "adjacent": floor,
            "one_second": one_second,
            "best_above_adjacent_p90": (
                floor.get("p90") is not None and best["head_jump"] > floor["p90"]
            ),
            "his_above_adjacent_p90": (
                floor.get("p90") is not None and manifest["head_jump"] > floor["p90"]
            ),
        })

    def values(group, key):
        found = []
        for item in group:
            best = item["optimize"]["best"]
            if best and best.get(key) is not None:
                found.append(best[key])
        return found

    return {
        "headline": {
            "removed": len(removed),
            "kept": len(kept),
            "missing": missing,
            "his_jump_smaller": his_smaller,
            "near_quiet_groups": near_groups,
            "smallest_jump_closer": near_closer,
            "best_above_adjacent_p90": above_floor,
            "jump_gap_manifest_minus_best": {
                "min": min(gaps) if gaps else None,
                "median": round(float(np.median(gaps)), 4) if gaps else None,
                "max": max(gaps) if gaps else None,
            },
            "best_jump_removed": _pack_values(values(removed, "head_jump")),
            "best_jump_kept": _pack_values(values(kept, "head_jump")),
            "best_shared_removed": _pack_values(values(removed, "shared_ssim")),
            "best_shared_kept": _pack_values(values(kept, "shared_ssim")),
        },
        "removed": rows,
        "kept": [
            {
                "id": row["id"],
                "best_jump": row["optimize"]["best"].get("head_jump") if row["optimize"]["best"] else None,
                "best_shift": row["optimize"]["best"].get("head_shift") if row["optimize"]["best"] else None,
                "best_scale": row["optimize"]["best"].get("head_scale") if row["optimize"]["best"] else None,
                "best_shared": row["optimize"]["best"].get("shared_ssim") if row["optimize"]["best"] else None,
                "span_jump": (row.get("head_manifest") or {}).get("head_jump"),
                "adjacent": ((row.get("head_span") or {}).get("adjacent") or {}).get("jump"),
                "one_second": ((row.get("head_span") or {}).get("one_second") or {}).get("jump"),
            }
            for row in kept
        ],
    }


def _ssim_span(pixels: np.ndarray) -> dict:
    """How much the whole frame moves inside the decoded prefix, apart from any cut."""

    def pack(values: list[float]) -> dict | None:
        if not values:
            return None
        return {
            "min": round(min(values), 4),
            "median": round(float(np.median(values)), 4),
            "max": round(max(values), 4),
        }

    adjacent = [
        compare_frames(pixels[index], pixels[index + 1])["ssim"]
        for index in range(0, len(pixels) - 1, 6)
    ]
    one_second = [
        compare_frames(pixels[index], pixels[index + 24])["ssim"]
        for index in range(0, len(pixels) - 24, 12)
    ]
    return {"adjacent": pack(adjacent), "one_second": pack(one_second)}


def _level(candidate: dict | None) -> float | None:
    if candidate is None:
        return None
    value = candidate.get("louder_edge_db")
    if value is None and any("digital silence" in note for note in candidate.get("warnings", [])):
        return -200.0
    return value


def _worse(delta: tuple[int, int]) -> int:
    return max(abs(delta[0]), abs(delta[1]))


def _visual_summary(results: list[dict]) -> dict:
    """Compare the manifest cut, the best audio cut, and the other returned cuts."""
    removed = [row for row in results if str(row["kind"]).startswith("removed")]
    kept = [row for row in results if str(row["kind"]).startswith("kept")]
    rows = []
    his_smoother = 0
    near_closer = 0
    near_groups = 0
    ssim_gaps = []
    for row in removed:
        best = row["optimize"]["best"]
        manifest = row.get("visual_manifest")
        if best is None or manifest is None or best.get("ssim") is None:
            rows.append({"id": row["id"], "missing": True})
            continue
        candidates = [best, *row["optimize"]["alternatives"]]
        best_delta = tuple(row["comparison"]["best_delta_frames"])
        best_level = _level(best)
        near = []
        for candidate in candidates:
            level = _level(candidate)
            if best_level is None or level is None or candidate.get("ssim") is None:
                continue
            if level <= best_level + 1.0:
                delta = (
                    candidate["outgoing_frame"] - manifest["outgoing_frame"],
                    candidate["incoming_frame"] - manifest["incoming_frame"],
                )
                near.append((candidate, delta))
        near_groups += 1 if len(near) >= 2 else 0
        smoothest = max(near, key=lambda item: item[0]["ssim"]) if near else None
        closer = False
        if smoothest is not None and _worse(smoothest[1]) < _worse(best_delta):
            closer = True
            near_closer += 1
        if manifest["ssim"] > best["ssim"] + 0.001:
            his_smoother += 1
        ssim_gaps.append(round(manifest["ssim"] - best["ssim"], 4))
        rows.append({
            "id": row["id"],
            "kind": row["kind"],
            "best_delta_frames": list(best_delta),
            "manifest_ssim": manifest["ssim"],
            "manifest_mad": manifest["mean_abs_diff"],
            "manifest_visual": manifest["visual"],
            "best_ssim": best["ssim"],
            "best_mad": best["mean_abs_diff"],
            "best_visual": best["visual"],
            "best_louder_db": best.get("louder_edge_db"),
            "his_smoother": manifest["ssim"] > best["ssim"] + 0.001,
            "returned": [
                {
                    "delta": [
                        candidate["outgoing_frame"] - manifest["outgoing_frame"],
                        candidate["incoming_frame"] - manifest["incoming_frame"],
                    ],
                    "ssim": candidate.get("ssim"),
                    "mad": candidate.get("mean_abs_diff"),
                    "louder_db": candidate.get("louder_edge_db"),
                    "visual": candidate.get("visual"),
                }
                for candidate in candidates
            ],
            "near_count": len(near),
            "smoothest_is_closer": closer,
            "smoothest_delta": list(smoothest[1]) if smoothest else None,
            "smoothest_ssim": smoothest[0]["ssim"] if smoothest else None,
            "one_second": row.get("visual_span", {}).get("ssim_min", {}).get("one_second"),
            "adjacent": row.get("visual_span", {}).get("ssim_min", {}).get("adjacent"),
        })

    def best_ssims(group):
        values = []
        for row in group:
            best = row["optimize"]["best"]
            if best and best.get("ssim") is not None:
                values.append(best["ssim"])
        return values

    removed_ssim = best_ssims(removed)
    kept_ssim = best_ssims(kept)
    return {
        "headline": {
            "removed": len(removed),
            "kept": len(kept),
            "his_ssim_higher": his_smoother,
            "near_quiet_groups": near_groups,
            "smoothest_near_cut_closer": near_closer,
            "ssim_gap_manifest_minus_best": {
                "min": min(ssim_gaps) if ssim_gaps else None,
                "median": round(float(np.median(ssim_gaps)), 4) if ssim_gaps else None,
                "max": max(ssim_gaps) if ssim_gaps else None,
            },
            "best_ssim_removed": _pack_values(removed_ssim),
            "best_ssim_kept": _pack_values(kept_ssim),
        },
        "removed": rows,
        "kept": [
            {
                "id": row["id"],
                "kind": row["kind"],
                "best_ssim": row["optimize"]["best"].get("ssim") if row["optimize"]["best"] else None,
                "best_mad": row["optimize"]["best"].get("mean_abs_diff") if row["optimize"]["best"] else None,
                "best_visual": row["optimize"]["best"].get("visual") if row["optimize"]["best"] else None,
                "manifest_ssim": (row.get("visual_manifest") or {}).get("ssim"),
                "manifest_mad": (row.get("visual_manifest") or {}).get("mean_abs_diff"),
            }
            for row in kept
        ],
    }


def _pack_values(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "min": round(min(values), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(max(values), 4),
    }


def _outward_frame(raw_time: float, origin: float, side: str) -> int:
    """Nearest frame to a transcript boundary, pushed outward so the word stays removed."""
    clip_time = raw_time - origin
    frame = nearest_frame(clip_time)
    if side == "out" and frame / 24 > clip_time + 1e-6:
        frame -= 1
    if side == "in" and frame / 24 < clip_time - 1e-6:
        frame += 1
    return max(0, frame)


def _score_clip(samples, duration, source, out_frame: int, in_frame: int, origin: float) -> dict | None:
    if in_frame <= out_frame:
        return {"infeasible": "the snapped cut removes no time"}
    body = {"outgoing_end_s": out_frame / 24, "incoming_start_s": in_frame / 24}
    try:
        result = evaluate(samples, duration, parse_request(body, need_cut=True), source)
    except Exception as exc:  # a cut past the file, or between frames
        return {"infeasible": str(exc)}
    return _shrink(result, origin)


def _shrink(result: dict, origin: float) -> dict:
    """Keep the fields the report needs, with times put back on the raw clock."""

    def one(candidate: dict | None) -> dict | None:
        if candidate is None:
            return None
        return {
            "outgoing_raw_s": round(origin + candidate["outgoing_end_s"], 3),
            "incoming_raw_s": round(origin + candidate["incoming_start_s"], 3),
            "outgoing_frame": candidate["outgoing_frame"],
            "incoming_frame": candidate["incoming_frame"],
            "removed_duration_s": candidate["removed_duration_s"],
            "audio": candidate["scores"]["audio"],
            "visual": candidate["scores"].get("visual"),
            "ssim": candidate["measurements"].get("ssim"),
            "mean_abs_diff": candidate["measurements"].get("mean_abs_diff"),
            "face_ssim": candidate["measurements"].get("face_ssim"),
            "face_mean_abs_diff": candidate["measurements"].get("face_mean_abs_diff"),
            "head_jump": candidate["measurements"].get("head_jump"),
            "head_shift": candidate["measurements"].get("head_shift"),
            "head_scale": candidate["measurements"].get("head_scale"),
            "head_dx": candidate["measurements"].get("head_dx"),
            "head_dy": candidate["measurements"].get("head_dy"),
            "shared_ssim": candidate["measurements"].get("shared_ssim"),
            "head": candidate["scores"].get("head"),
            "face": candidate["scores"].get("face"),
            "outgoing_face_box": candidate["measurements"].get("outgoing_face_box"),
            "incoming_face_box": candidate["measurements"].get("incoming_face_box"),
            "outgoing_picture_frame": candidate.get("outgoing_picture_frame"),
            "incoming_picture_frame": candidate.get("incoming_picture_frame"),
            "louder_edge_db": candidate["measurements"]["louder_edge_db"],
            "outgoing_edge_db": candidate["measurements"]["outgoing_edge_db"],
            "incoming_edge_db": candidate["measurements"]["incoming_edge_db"],
            "warnings": candidate["warnings"],
            "unmeasured": candidate["unmeasured"],
        }

    best = one(result["best"])
    alternatives = [item for item in (one(candidate) for candidate in result["alternatives"]) if item]
    return {
        "infeasible": result["infeasible"],
        "quiet_db": result["recording_levels"]["quiet_db"],
        "low_db": result["recording_levels"]["low_db"],
        "high_db": result["recording_levels"]["high_db"],
        "feasible_pairs": result["analysis"]["feasible_pairs"],
        "returned": result["analysis"]["returned"],
        "notes": result["analysis"]["notes"],
        "best": best,
        "alternatives": alternatives,
    }


def _compare(row: dict, origin: float) -> dict:
    # The manifest interval is the reference position. Recovery is only a check on it.
    cut = row["manifest"]
    ref_out = cut[0] - origin
    ref_in = cut[1] - origin
    optimized = row["optimize"]
    candidates = []
    if optimized["best"] is not None:
        candidates.append(optimized["best"])
        candidates.extend(optimized["alternatives"])

    def deltas(candidate: dict) -> tuple[int, int]:
        return frame_delta(
            {"outgoing_frame": candidate["outgoing_frame"], "incoming_frame": candidate["incoming_frame"]},
            ref_out,
            ref_in,
        )

    closest = None
    if candidates:
        closest = min(candidates, key=lambda candidate: sum(abs(part) for part in deltas(candidate)))
    best_delta = deltas(optimized["best"]) if optimized["best"] is not None else None
    close_delta = deltas(closest) if closest is not None else None

    def placement(delta: tuple[int, int] | None) -> str:
        if delta is None:
            return "no candidate"
        if max(abs(delta[0]), abs(delta[1])) <= 1:
            return "match"
        if max(abs(delta[0]), abs(delta[1])) <= 2:
            return "close"
        return "miss"

    tool_level = louder(optimized["best"]) if optimized["best"] else None
    naive_level = louder(row["naive"]["best"]) if row["naive"] and row["naive"].get("best") else None
    if tool_level is None or naive_level is None:
        versus = "unmeasured"
    elif tool_level <= naive_level - 1:
        versus = "quieter"
    elif naive_level <= tool_level - 1:
        versus = "louder"
    else:
        versus = "same"

    inside = False
    if optimized["best"] is not None and row["request"] is not None:
        req = row["request"]
        inside = (
            req["outgoing_raw"][0] - 0.02 <= cut[0] <= req["outgoing_raw"][1] + 0.02
            and req["incoming_raw"][0] - 0.02 <= cut[1] <= req["incoming_raw"][1] + 0.02
        )
    return {
        "placement": placement(best_delta),
        "closest_placement": placement(close_delta),
        "best_delta_frames": best_delta,
        "closest_delta_frames": close_delta,
        "reference_inside_window": inside,
        "versus_naive": versus,
        "tool_louder_db": tool_level,
        "naive_louder_db": naive_level,
        "reference_louder_db": louder(row["reference_score"]["best"]) if row["reference_score"] and row["reference_score"].get("best") else None,
    }


if __name__ == "__main__":
    main()
