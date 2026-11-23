"""Run evaluate and optimize on the fixture clips and compare with the final edits.

One-off. The tools themselves live in video_transition.cuts.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from video_transition.cuts import evaluate, nearest_frame, optimize, parse_request
from video_transition.media import probe_file, read_pcm
from video_transition.view import load_transcript

ROOT = Path(__file__).resolve().parents[1]
SR = 44100
DS = 5  # correlation rate 8820 Hz
PAD = 0.35  # how far past the neighboring word the search may move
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


def build_windows(words, event_a: float, event_b: float) -> dict:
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
    out_lo = (prev.end - PAD) if prev is not None else req[0] - 0.40
    out_hi = req[0]
    in_lo = req[1]
    in_hi = (nxt.start + PAD) if nxt is not None else req[1] + 0.40
    if out_lo >= out_hi:
        out_lo = out_hi - 0.40
        note = "the previous word overlaps the target; the outgoing window is 0.40 s wide"
    if in_hi <= in_lo:
        in_hi = in_lo + 0.40
        note = "the next word overlaps the target; the incoming window is 0.40 s wide"
    return {
        "required": req,
        "outgoing": (max(0.0, out_lo), out_hi),
        "incoming": (in_lo, in_hi),
        "note": note,
        "targets": [word.text for word in targets],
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
            "constraints": {"required_removal_s": req},
            "top_k": 5,
        }
        row["request"] = {
            "outgoing_raw": [round(origin + out_w[0], 3), round(origin + out_w[1], 3)],
            "incoming_raw": [round(origin + in_w[0], 3), round(origin + in_w[1], 3)],
            "required_raw": [round(origin + req[0], 3), round(origin + req[1], 3)],
        }
        started = time.perf_counter()
        optimized = optimize(samples, info.duration_seconds, parse_request(body, need_cut=False), source)
        row["elapsed_s"] = round(time.perf_counter() - started, 3)
        row["optimize"] = _shrink(optimized, origin)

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
    print(f"wrote {destination}", flush=True)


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
