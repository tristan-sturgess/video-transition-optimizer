"""Transcribe the raw recordings that do not have a word-level transcript yet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from video_transition.media import probe_file
from video_transition.transcribe import _audio_path, _load_model, _payload

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    (
        "client-project-scoping",
        "samples/client project scoping/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0041.wav",
    ),
    (
        "reranking",
        "samples/reranking/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0004.wav",
    ),
    (
        "semantic-similarity",
        "samples/semantic similarity/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0006.wav",
    ),
]


def main() -> None:
    out_dir = ROOT / "out" / "transcripts"
    out_dir.mkdir(parents=True, exist_ok=True)
    model, device, compute_type = _load_model("large")
    for name, rel in SOURCES:
        path = ROOT / rel
        dest = out_dir / f"{name}.json"
        print(f"transcribing {name}", file=sys.stderr, flush=True)
        info = probe_file(path)
        audio = _audio_path(info, dest.parent / f".tmp-{name}")
        result = model.transcribe(
            str(audio),
            language="en",
            mode="verbatim",
            word_timestamps=True,
            word_confidence=True,
        )
        payload = _payload(info, result, "large", "en", device, compute_type)
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  {len(payload['words'])} words -> {dest.name}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
