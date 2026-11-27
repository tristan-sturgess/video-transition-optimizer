"""Transcribe each fixture FLAC. Times match that file, which matches the WAV."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from video_transition.media import probe_file
from video_transition.transcribe import _audio_path, _load_model, _payload

ROOT = Path(__file__).resolve().parents[1]
RECORDINGS = [
    "ai-agents",
    "client-project-scoping",
    "hiden-context",
    "reranking",
    "semantic-similarity",
]


def main() -> None:
    audio_dir = ROOT / "fixtures" / "audio"
    model, device, compute_type = _load_model("large")
    for name in RECORDINGS:
        flac = audio_dir / f"{name}.flac"
        dest = audio_dir / f"{name}.json"
        print(f"transcribing {name}", file=sys.stderr, flush=True)
        info = probe_file(flac)
        result = model.transcribe(
            str(_audio_path(info, audio_dir / f".tmp-{name}")),
            language="en",
            mode="verbatim",
            word_timestamps=True,
            word_confidence=True,
        )
        payload = _payload(info, result, "large", "en", device, compute_type)
        payload["source"]["path"] = f"fixtures/audio/{name}.flac"
        dest.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"  {len(payload['words'])} words", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
