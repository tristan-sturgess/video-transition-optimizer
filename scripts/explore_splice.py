"""Score the manifest cut by matching a splice, and the uncut audio, to the final edit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 8000
FLANK = 0.45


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
    if needle.size < int(0.2 * SR):
        return 0.0, 0.0
    centered = needle - needle.mean()
    norm = np.linalg.norm(centered)
    if norm == 0:
        return 0.0, 0.0
    corr = fft_valid(haystack, centered)
    n = centered.size
    energy = np.cumsum(haystack * haystack)
    local = energy[n - 1 :] - np.concatenate(([0.0], energy[: energy.size - n]))
    ncc = corr / (np.sqrt(np.maximum(local, 1e-12)) * norm)
    lag = int(np.argmax(ncc))
    return lag / SR, float(ncc[lag])


def at(pcm: np.ndarray, start: float, end: float) -> np.ndarray:
    a = int(round(start * SR))
    b = int(round(end * SR))
    a = max(0, min(pcm.size, a))
    b = max(a, min(pcm.size, b))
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
        splice = np.concatenate([at(raw, a - FLANK, a), at(raw, b, b + FLANK)])
        uncut = at(raw, a - FLANK, b + FLANK)
        # A long uncut (an aside) is not a fair comparison. Score the middle second too.
        _, splice_s = locate(splice, final)
        _, uncut_s = locate(uncut, final)
        _, mid_s = locate(at(raw, (a + b) / 2 - 0.2, (a + b) / 2 + 0.2), final)
        kind = "kept" if clip["kind"].startswith("kept") else "cut"
        print(
            f"{clip['id']} [{kind}] splice {splice_s:.3f} uncut {uncut_s:.3f} mid {mid_s:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
