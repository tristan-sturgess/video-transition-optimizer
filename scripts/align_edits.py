"""Locate each finished edit inside its raw recording.

The final is treated as an in-order subsequence of the raw audio. A jump
forward in the raw, while the final plays continuously, is a removal.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 4000
NEEDLE_S = 1.0
HOP_S = 0.25
# Ignore alignment jitter from the AAC encode. A real removal is longer.
JUMP_S = 0.08
ACCEPT = 0.72
# Most removals are a few seconds. Look here first, then further if needed.
NEAR_S = 12.0
FAR_S = 45.0

PAIRS = [
    (
        "ai-agents",
        "samples/ai agents/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0001.wav",
        "samples/ai agents/riverside_what_are ai agents__tristan_sturgess's .mp4",
    ),
    (
        "client-project-scoping",
        "samples/client project scoping/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0041.wav",
        "samples/client project scoping/riverside_2026_07 10 12 57 15_tristan_sturgess's  (1).mp4",
    ),
    (
        "reranking",
        "samples/reranking/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0004.wav",
        "samples/reranking/riverside_reranking_- final_tristan_sturgess's .mp4",
    ),
    (
        "semantic-similarity",
        "samples/semantic similarity/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0006.wav",
        "samples/semantic similarity/riverside_semantic_similarity - final_tristan_sturgess's .mp4",
    ),
]


def decode(path: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "f32le",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise RuntimeError(f"no audio decoded from {path}")
    return audio


def rolling_ncc(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    """Normalized correlation at every start position of needle in haystack."""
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
    csum = np.cumsum(haystack, dtype=np.float64)
    csum2 = np.cumsum(haystack.astype(np.float64) ** 2)
    total = np.empty_like(corr)
    total2 = np.empty_like(corr)
    total[0] = csum[n - 1]
    total2[0] = csum2[n - 1]
    total[1:] = csum[n:] - csum[:-n]
    total2[1:] = csum2[n:] - csum2[:-n]
    var = np.maximum(total2 - (total * total) / n, 1e-12)
    return corr / (np.sqrt(var) * norm)


def first_good(scores: np.ndarray, accept: float) -> int | None:
    """Earliest start whose nearby peak clears the threshold."""
    hits = np.flatnonzero(scores >= accept)
    if hits.size == 0:
        return None
    start = int(hits[0])
    window = scores[start : start + int(0.3 * SR)]
    return start + int(np.argmax(window))


def match_in(raw: np.ndarray, start: int, span: int, needle: np.ndarray, accept: float) -> tuple[int, float] | None:
    region = raw[start : start + span]
    scores = rolling_ncc(region, needle)
    at = first_good(scores, accept)
    if at is None:
        return None
    return start + at, float(scores[at])


def align(raw: np.ndarray, final: np.ndarray) -> list[dict]:
    needle_n = int(NEEDLE_S * SR)
    hop_n = int(HOP_S * SR)
    near_n = int(NEAR_S * SR)
    far_n = int(FAR_S * SR)
    anchors: list[dict] = []
    search_from = 0
    final_pos = 0
    while final_pos + needle_n <= len(final):
        needle = final[final_pos : final_pos + needle_n]
        energy = float(np.sqrt(np.mean(needle**2)))
        if energy < 0.005:
            final_pos += hop_n
            continue
        found = match_in(raw, search_from, near_n, needle, ACCEPT)
        if found is None:
            found = match_in(raw, search_from, far_n, needle, ACCEPT)
        if found is None:
            # A long removal still has to match clearly. A weak score far
            # ahead is usually a repeated phrase, not the continuation.
            found = match_in(raw, search_from, len(raw) - search_from, needle, ACCEPT)
        if found is None:
            final_pos += hop_n
            continue
        raw_at, score = found
        anchors.append(
            {
                "final_s": round(final_pos / SR, 3),
                "raw_s": round(raw_at / SR, 3),
                "score": round(score, 3),
            }
        )
        # Next window should continue from here. A removal shows up as a
        # later window matching further ahead than this hop.
        search_from = max(0, raw_at + hop_n - int(0.2 * SR))
        final_pos += hop_n
    return anchors


def removals(anchors: list[dict], raw_duration: float, final_duration: float) -> list[dict]:
    cuts: list[dict] = []
    if not anchors:
        return cuts
    first = anchors[0]
    if first["raw_s"] > JUMP_S:
        cuts.append(
            {
                "raw_start_s": 0.0,
                "raw_end_s": first["raw_s"],
                "duration_s": round(first["raw_s"], 3),
                "kind": "head",
                "score": first["score"],
            }
        )
    for prev, nxt in zip(anchors, anchors[1:]):
        final_step = nxt["final_s"] - prev["final_s"]
        raw_step = nxt["raw_s"] - prev["raw_s"]
        gap = raw_step - final_step
        if gap > JUMP_S:
            # The later window starts after the cut. The raw material between
            # the two matched starts, beyond the final's own advance, is what
            # was removed. This is coarse by up to one hop; the boundary pass
            # tightens it.
            raw_start = prev["raw_s"] + final_step
            raw_end = nxt["raw_s"]
            cuts.append(
                {
                    "raw_start_s": round(raw_start, 3),
                    "raw_end_s": round(raw_end, 3),
                    "duration_s": round(raw_end - raw_start, 3),
                    "kind": "jump",
                    "final_s": round(prev["final_s"] + final_step, 3),
                    "score": min(prev["score"], nxt["score"]),
                }
            )
    last = anchors[-1]
    tail = raw_duration - (last["raw_s"] + NEEDLE_S)
    if tail > JUMP_S:
        cuts.append(
            {
                "raw_start_s": round(last["raw_s"] + NEEDLE_S, 3),
                "raw_end_s": round(raw_duration, 3),
                "duration_s": round(tail, 3),
                "kind": "tail",
                "score": last["score"],
            }
        )
    return cuts


def main() -> None:
    out_dir = ROOT / "out" / "alignments"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, raw_rel, final_rel in PAIRS:
        raw_path = ROOT / raw_rel
        final_path = ROOT / final_rel
        print(f"aligning {name}", flush=True)
        raw = decode(raw_path)
        final = decode(final_path)
        anchors = align(raw, final)
        cuts = removals(anchors, len(raw) / SR, len(final) / SR)
        scores = [a["score"] for a in anchors]
        payload = {
            "name": name,
            "raw_duration_s": round(len(raw) / SR, 3),
            "final_duration_s": round(len(final) / SR, 3),
            "anchors": len(anchors),
            "score_min": min(scores) if scores else None,
            "score_median": round(float(np.median(scores)), 3) if scores else None,
            "removed_s": round(sum(c["duration_s"] for c in cuts), 3),
            "cuts": cuts,
            "anchor_track": anchors,
        }
        dest = out_dir / f"{name}.json"
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(
            f"  raw {payload['raw_duration_s']:.1f}s final {payload['final_duration_s']:.1f}s "
            f"removed {payload['removed_s']:.1f}s cuts {len(cuts)} "
            f"median score {payload['score_median']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
