"""Where the odd clips' audio actually sits in the final edit."""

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
    proc = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)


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
    lag = int(np.argmax(ncc))
    return lag / SR, float(ncc[lag])


def at(pcm, start, end):
    return pcm[int(start * SR) : int(end * SR)]


def show(label, raw, final, a, b):
    for name, sl in {
        "before": (a - 0.7, a - 0.2),
        "start": (a - 0.05, a + 0.35),
        "mid": ((a + b) / 2 - 0.2, (a + b) / 2 + 0.2),
        "end": (b - 0.35, b + 0.05),
        "after": (b + 0.2, b + 0.7),
    }.items():
        t, s = locate(at(raw, *sl), final)
        print(f"  {label} {name:6} raw {sl[0]:7.2f} -> final {t:7.2f}  {s:.3f}")


def main():
    raw = load(next((ROOT / "samples/ai agents/original").glob("*.wav")))
    final = load(next((ROOT / "samples/ai agents").glob("*.mp4")))
    show("cutoff-h", raw, final, 123.31, 126.04)
    show("kept-uh-lm", raw, final, 60.16, 60.38)
    show("um-that-first", raw, final, 27.72, 28.94)
    show("uh-achieve", raw, final, 48.49, 50.25)


if __name__ == "__main__":
    main()
