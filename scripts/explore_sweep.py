"""Sweep short raw slices and keep the ones that match the final edit."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 8000


def load(path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-map", "0:a:0", "-vn", "-f", "s16le", "-ac", "1", "-ar", str(SR),
        "-c:a", "pcm_s16le", "-",
    ]
    return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype="<i2").astype(np.float64)


def locate(needle, haystack):
    needle = needle - needle.mean()
    norm = np.linalg.norm(needle)
    n = needle.size
    m = haystack.size
    size = 1 << (m + n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size)), size)[: m - n + 1]
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * norm)
    # Best and second best, 0.3s apart, so a repeat doesn't hide the local match.
    lag = int(np.argmax(ncc))
    return lag / SR, float(ncc[lag])


def sweep(label, raw, final, start, end):
    print(label)
    t = start
    while t < end:
        sl = raw[int(t * SR) : int((t + 0.4) * SR)]
        at, score = locate(sl, final)
        flag = "  " if score < 0.75 else ">>"
        print(f"  {flag} raw {t:7.2f} -> final {at:7.2f}  {score:.3f}")
        t += 0.2


def main():
    raw = load(next((ROOT / "samples/ai agents/original").glob("*.wav")))
    final = load(next((ROOT / "samples/ai agents").glob("*.mp4")))
    sweep("um-that-first", raw, final, 26.4, 30.8)
    sweep("uh-achieve", raw, final, 47.4, 51.6)
    sweep("kept-uh-lm", raw, final, 59.2, 61.2)


if __name__ == "__main__":
    main()
