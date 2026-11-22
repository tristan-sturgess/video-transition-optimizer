"""Command line for the video-transition tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from video_transition.media import MediaError, assert_output_safe, probe_file


def main() -> None:
    sys.exit(run(None))


def run(argv: list[str] | None) -> int:
    try:
        return _run(argv)
    except MediaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _run(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-transition",
        description="Tools for placing cuts in talking-head recordings.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    transcribe = sub.add_parser(
        "transcribe",
        help="Word-level verbatim transcript with timestamps.",
    )
    transcribe.add_argument("source", help="Recording to transcribe (.wav or .mp4).")
    transcribe.add_argument(
        "--output",
        "-o",
        required=True,
        help="Where to write the transcript JSON. Must be outside samples/.",
    )
    transcribe.add_argument(
        "--model",
        default="large",
        choices=["large", "medium", "small", "turbo"],
        help="CrisperWhisper 2.0 size. Default: large.",
    )
    transcribe.add_argument(
        "--language",
        default="en",
        help="Language passed to the model. Default: en.",
    )
    args = parser.parse_args(argv)

    if args.command == "transcribe":
        _transcribe(args)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


def _transcribe(args: argparse.Namespace) -> None:
    source = Path(args.source)
    output = Path(args.output)
    assert_output_safe(source, output)
    if not source.is_file():
        raise MediaError(f"No such file: {source}")
    print("Checking format...", file=sys.stderr, flush=True)
    info = probe_file(source)
    from video_transition.transcribe import transcribe_file

    payload = transcribe_file(info, args.model, args.language)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    word_count = len(payload["words"])
    print(f"Wrote {output.resolve().as_posix()} ({word_count} words).", file=sys.stderr)
    if payload["unmeasured"]:
        print("Unmeasured:", file=sys.stderr)
        for item in payload["unmeasured"]:
            print(f"  {item}", file=sys.stderr)
