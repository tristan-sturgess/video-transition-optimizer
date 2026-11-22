"""Command line for the video-transition tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from video_transition.levels import LevelsError
from video_transition.media import MediaError, assert_output_safe, probe_file, read_pcm


def main() -> None:
    sys.exit(run(None))


def run(argv: list[str] | None) -> int:
    try:
        return _run(argv)
    except (MediaError, LevelsError) as exc:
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
    inspect = sub.add_parser(
        "inspect",
        help="Show the audio level over a range, as text and as an image.",
        description=(
            "Show the audio level over a range of a recording. Prints the words, "
            "quiet spans, and dips in the range with their times. Start wide to "
            "find a place, then repeat with a narrower --start and --end."
        ),
    )
    inspect.add_argument("source", help="Recording to look at (.wav or .mp4).")
    inspect.add_argument(
        "--transcript",
        help="Transcript JSON from the transcribe command, to show the words.",
    )
    inspect.add_argument(
        "--start",
        type=float,
        help="Start of the range in seconds. Default: the start of the recording.",
    )
    inspect.add_argument(
        "--end",
        type=float,
        help="End of the range in seconds. Default: the end of the recording.",
    )
    inspect.add_argument(
        "--image",
        help="Also draw the range to this PNG file. Must be outside samples/.",
    )
    inspect.add_argument(
        "--table",
        action="store_true",
        help="Also print the level as numbers, one row per 10 ms for ranges up to 3 s.",
    )
    inspect.add_argument(
        "--quiet-db",
        type=float,
        help=(
            "Levels below this many dBFS count as quiet. Default: halfway between "
            "the recording's 10th and 90th percentile levels."
        ),
    )
    args = parser.parse_args(argv)

    if args.command == "transcribe":
        _transcribe(args)
        return 0
    if args.command == "inspect":
        _inspect(args)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


def _inspect(args: argparse.Namespace) -> None:
    from video_transition import levels, plot, view

    source = Path(args.source)
    image_path = Path(args.image) if args.image else None
    if image_path is not None:
        assert_output_safe(source, image_path)
    info = probe_file(source)
    measured = levels.measure(info, read_pcm(source))
    transcript = view.load_transcript(Path(args.transcript)) if args.transcript else None
    shown = view.build(
        measured, transcript, args.start, args.end, args.quiet_db, plot.DETAIL_HOPS
    )
    image = plot.draw(shown, image_path) if image_path is not None else None
    # The report holds characters such as brackets and accents from the transcript.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(view.report(shown, image, args.table))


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
