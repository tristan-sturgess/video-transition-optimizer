"""Locate final-edit cuts in the raw recordings by waveform correlation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 8000


def load(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-vn",
        "-f", "s16le", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"{path}: {proc.stderr.decode()[:300]}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)


def fft_valid(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    n = needle.size
    m = haystack.size
    size = 1 << (m + n - 1).bit_length()
    product = np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size))
    return np.fft.irfft(product, size)[: m - n + 1]


def best_lag(needle: np.ndarray, haystack: np.ndarray) -> tuple[int, float]:
    needle = needle - needle.mean()
    norm = np.linalg.norm(needle)
    if norm == 0 or haystack.size <= needle.size + 1:
        return 0, 0.0
    corr = fft_valid(haystack, needle)
    n = needle.size
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * norm)
    lag = int(np.argmax(ncc))
    return lag, float(ncc[lag])


def match_at(raw: np.ndarray, final: np.ndarray, final_t: float, expect: float | None) -> tuple[float, float]:
    win = int(0.45 * SR)
    start = int(final_t * SR)
    needle = final[start : start + win]
    if needle.size < win:
        return final_t, 0.0

    def search(a: float, b: float) -> tuple[float, float]:
        lo = max(0, int(a * SR))
        hi = min(raw.size, int(b * SR) + win)
        if hi - lo <= win + 1:
            return 0.0, 0.0
        lag, score = best_lag(needle, raw[lo:hi])
        return (lo + lag) / SR, score

    if expect is None:
        return search(0.0, raw.size / SR)
    found, score = search(expect - 0.3, expect + 0.6)
    if score >= 0.8:
        return found, score
    found, score = search(expect - 0.4, expect + 25.0)
    if score >= 0.75:
        return found, score
    return search(max(0.0, expect - 1.0), raw.size / SR)


def probes(raw: np.ndarray, final: np.ndarray) -> list[tuple[float, float, float]]:
    hop = 0.2
    rows = []
    last_t = None
    last_raw = None
    t = 0.0
    duration = final.size / SR - 0.5
    while t < duration:
        expect = None if last_raw is None else last_raw + (t - last_t)
        raw_t, score = match_at(raw, final, t, expect)
        rows.append((t, raw_t, score))
        if score >= 0.8:
            last_t = t
            last_raw = raw_t
        t += hop
    return rows


def segments(rows: list[tuple[float, float, float]]) -> list[list[tuple[float, float, float]]]:
    groups: list[list[tuple[float, float, float]]] = []
    for row in rows:
        t, raw_t, score = row
        if score < 0.8:
            continue
        offset = raw_t - t
        if not groups or abs(offset - (groups[-1][-1][1] - groups[-1][-1][0])) > 0.08:
            groups.append([row])
        else:
            groups[-1].append(row)
    return [group for group in groups if len(group) >= 2]


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or a.size != b.size:
        return -1.0
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def refine(raw: np.ndarray, final: np.ndarray, left: list, right: list) -> tuple[float, float, float, float]:
    """Cut between two matched segments. Returns final_t, raw_out, raw_in, score."""
    # Offsets from the probes nearest the gap, which are the least likely to straddle it.
    offset_before = left[-1][1] - left[-1][0]
    offset_after = right[0][1] - right[0][0]
    flank = int(0.1 * SR)
    # Search from the last confident probe of the left segment to the first of the right.
    t0 = left[-1][0]
    t1 = right[0][0] + 0.45
    best = None
    step = int(0.005 * SR)
    for pre_i in range(int(t0 * SR), int(t1 * SR), step):
        out_i = pre_i + int(round(offset_before * SR))
        in_i = pre_i + int(round(offset_after * SR))
        if min(pre_i, out_i, in_i) < flank:
            continue
        if pre_i + flank > final.size or in_i + flank > raw.size:
            continue
        score = ncc(final[pre_i - flank : pre_i], raw[out_i - flank : out_i])
        score += ncc(final[pre_i : pre_i + flank], raw[in_i : in_i + flank])
        if best is None or score > best[0]:
            best = (score, pre_i / SR, out_i / SR, in_i / SR)
    assert best is not None
    return best[1], best[2], best[3], best[0]


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    finals = {
        "ai-agents": next((ROOT / "samples/ai agents").glob("*.mp4")),
        "client-project-scoping": next((ROOT / "samples/client project scoping").glob("*.mp4")),
        "reranking": next((ROOT / "samples/reranking").glob("*.mp4")),
        "semantic-similarity": next((ROOT / "samples/semantic similarity").glob("*.mp4")),
    }
    raws = {audio["id"]: ROOT / audio["source_wav"] for audio in manifest["audio"]}

    for recording, final_path in finals.items():
        print("=" * 78, flush=True)
        print(recording, flush=True)
        raw = load(raws[recording])
        final = load(final_path)
        rows = probes(raw, final)
        good = [row for row in rows if row[2] >= 0.8]
        print(
            f"  probes {len(rows)} good {len(good)} "
            f"median {np.median([r[2] for r in rows]):.3f}",
            flush=True,
        )
        print(f"  first good final {good[0][0]:.2f} -> raw {good[0][1]:.2f} ({good[0][2]:.3f})", flush=True)
        print(f"  last good final {good[-1][0]:.2f} -> raw {good[-1][1]:.2f} ({good[-1][2]:.3f})", flush=True)
        groups = segments(rows)
        print(f"  segments {len(groups)}", flush=True)
        cuts = []
        for left, right in zip(groups, groups[1:]):
            jump = (right[0][1] - right[0][0]) - (left[-1][1] - left[-1][0])
            if jump < 0.12:
                continue
            t, out_t, in_t, score = refine(raw, final, left, right)
            cuts.append((out_t, in_t, t, score, jump))
            print(
                f"  cut raw {out_t:8.3f} .. {in_t:8.3f}  ({in_t - out_t:6.3f}s) "
                f"final {t:7.3f} flank {score:.3f}",
                flush=True,
            )
        for clip in manifest["clips"]:
            if clip["recording"] != recording or clip["kind"].startswith("kept"):
                continue
            if not cuts:
                print(f"  NO CUTS for {clip['id']}")
                continue
            nearest = min(cuts, key=lambda cut: abs(cut[0] - clip["event_start_s"]) + abs(cut[1] - clip["event_end_s"]))
            err_out = nearest[0] - clip["event_start_s"]
            err_in = nearest[1] - clip["event_end_s"]
            print(
                f"  {clip['id']}: manifest {clip['event_start_s']:.3f}..{clip['event_end_s']:.3f} "
                f"cut {nearest[0]:.3f}..{nearest[1]:.3f} "
                f"delta {err_out:+.3f}/{err_in:+.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
