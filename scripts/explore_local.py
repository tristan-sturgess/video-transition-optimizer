"""Check each manifest event against the final edit, locally."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 16000


def load(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-map", "0:a:0", "-vn",
        "-f", "s16le", "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.decode()[:300])
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)


def fft_valid(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    n = needle.size
    m = haystack.size
    size = 1 << (m + n - 1).bit_length()
    product = np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size))
    return np.fft.irfft(product, size)[: m - n + 1]


def locate(needle: np.ndarray, haystack: np.ndarray) -> tuple[float, float]:
    needle = needle - needle.mean()
    norm = np.linalg.norm(needle)
    corr = fft_valid(haystack, needle)
    n = needle.size
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * norm)
    lag = int(np.argmax(ncc))
    return lag / SR, float(ncc[lag])


def slice_at(pcm: np.ndarray, start: float, end: float) -> np.ndarray:
    a = max(0, int(start * SR))
    b = min(pcm.size, int(end * SR))
    return pcm[a:b]


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    finals = {
        "ai-agents": next((ROOT / "samples/ai agents").glob("*.mp4")),
        "client-project-scoping": next((ROOT / "samples/client project scoping").glob("*.mp4")),
        "reranking": next((ROOT / "samples/reranking").glob("*.mp4")),
        "semantic-similarity": next((ROOT / "samples/semantic similarity").glob("*.mp4")),
    }
    raws = {a["id"]: ROOT / a["source_wav"] for a in manifest["audio"]}
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for clip in manifest["clips"]:
        rec = clip["recording"]
        if rec not in cache:
            print(f"loading {rec}", flush=True)
            cache[rec] = (load(raws[rec]), load(finals[rec]))
        raw, final = cache[rec]
        a = clip["event_start_s"]
        b = clip["event_end_s"]
        before_t, before_s = locate(slice_at(raw, a - 0.55, a - 0.15), final)
        after_t, after_s = locate(slice_at(raw, b + 0.15, b + 0.55), final)
        mid_t, mid_s = locate(slice_at(raw, (a + b) / 2 - 0.15, (a + b) / 2 + 0.15), final)
        # Where the kept flank ends and the next flank starts in the final.
        before_end = before_t + 0.40
        gap = after_t - before_end
        kept = "kept" if clip["kind"].startswith("kept") else "cut"
        print(
            f"{clip['id']} [{kept}] before {before_s:.2f} after {after_s:.2f} "
            f"mid {mid_s:.2f}@{mid_t:.2f} final_gap {gap:+.3f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
