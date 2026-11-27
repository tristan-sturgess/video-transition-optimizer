"""Edge levels at the manifest cut and at the transcript boundary, per clip."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video_transition.levels import measure, to_db
from video_transition.media import probe_file, read_pcm
from video_transition.view import load_transcript, measure_scale

ROOT = Path(__file__).resolve().parents[1]
HOP = 441


def edge_db(samples: np.ndarray, sample_at: int, side: str) -> float:
    if side == "before":
        start, end = sample_at - HOP, sample_at
    else:
        start, end = sample_at, sample_at + HOP
    if start < 0 or end > samples.size:
        return float("nan")
    chunk = samples[start:end].astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    if rms == 0:
        return -200.0
    return float(20 * np.log10(rms))


def nearest_frame_sample(seconds: float) -> tuple[int, float]:
    frame = int(round(seconds * 24))
    sample = (frame * 44100 + 12) // 24
    return sample, frame / 24


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    transcripts = {
        a["id"]: load_transcript(ROOT / "fixtures" / a["transcript"]) for a in manifest["audio"]
    }
    for clip in manifest["clips"]:
        path = ROOT / "fixtures" / clip["file"]
        info = probe_file(path)
        pcm = np.frombuffer(read_pcm(path), dtype="<i2")
        levels = measure(info, pcm.tobytes())
        quiet = measure_scale(to_db(levels.rms), None).quiet_db
        raw0 = clip["raw_start_s"]
        a = clip["event_start_s"]
        b = clip["event_end_s"]
        out_s, out_t = nearest_frame_sample(a - raw0)
        in_s, in_t = nearest_frame_sample(b - raw0)
        words = transcripts[clip["recording"]].words
        targets = [w for w in words if (w.start + w.end) / 2 >= a and (w.start + w.end) / 2 <= b]
        if targets:
            naive_a = targets[0].start - raw0
            naive_b = targets[-1].end - raw0
            ns, nt = nearest_frame_sample(naive_a)
            ms, mt = nearest_frame_sample(naive_b)
            naive = f"naive {edge_db(pcm, ns, 'before'):6.1f} / {edge_db(pcm, ms, 'after'):6.1f}"
        else:
            naive = "naive (no target word)"
        print(
            f"{clip['id'][:40]:40} {clip['kind'][:18]:18} "
            f"ref {edge_db(pcm, out_s, 'before'):6.1f}/{edge_db(pcm, in_s, 'after'):6.1f}  "
            f"{naive}  quiet {quiet:.1f}  words {len(targets)}"
        )


if __name__ == "__main__":
    main()
