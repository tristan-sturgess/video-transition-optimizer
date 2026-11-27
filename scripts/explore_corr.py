"""Check whether final-edit audio matches the raw waveform."""

from __future__ import annotations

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
        raise SystemExit(proc.stderr.decode()[:400])
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float64)


def fft_valid(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray:
    n = needle.size
    m = haystack.size
    size = 1 << (m + n - 1).bit_length()
    product = np.fft.rfft(haystack, size) * np.conj(np.fft.rfft(needle, size))
    return np.fft.irfft(product, size)[: m - n + 1]


def best(needle: np.ndarray, haystack: np.ndarray) -> tuple[float, float]:
    needle = needle - needle.mean()
    corr = fft_valid(haystack, needle)
    n = needle.size
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * np.linalg.norm(needle))
    lag = int(np.argmax(ncc))
    return lag / SR, float(ncc[lag])


def main() -> None:
    # Self-check the correlator.
    rng = np.random.default_rng(0)
    hay = rng.normal(size=5000)
    needle = hay[1234:2234] + rng.normal(scale=0.01, size=1000)
    at, score = best(needle, hay)
    print(f"synthetic lag {at * SR:.1f} score {score:.4f} (expect 1234)")

    raw_path = ROOT / "samples/ai agents/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0001.wav"
    final_path = next((ROOT / "samples/ai agents").glob("*.mp4"))
    raw = load(raw_path)
    final = load(final_path)
    print(f"raw {raw.size / SR:.2f}s final {final.size / SR:.2f}s")

    # "My name's Tristan" is about 13.98-15.5 in the raw recording.
    needle = raw[int(14.0 * SR) : int(16.0 * SR)]
    at, score = best(needle, final)
    print(f"raw 14-16s best in final at {at:.3f}s score {score:.3f}")

    needle = final[int(2.0 * SR) : int(4.0 * SR)]
    at, score = best(needle, raw)
    print(f"final 2-4s best in raw at {at:.3f}s score {score:.3f}")

    needle = final[: int(2.0 * SR)]
    at, score = best(needle, raw)
    print(f"final 0-2s best in raw at {at:.3f}s score {score:.3f}")


if __name__ == "__main__":
    main()
