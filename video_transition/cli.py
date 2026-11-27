"""Command line for the video-transition tools."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from video_transition.cuts import CutError
from video_transition.levels import LevelsError
from video_transition.media import MediaError, assert_output_safe, probe_file, read_pcm


def main() -> None:
    sys.exit(run(None))


def run(argv: list[str] | None) -> int:
    try:
        return _run(argv)
    except (MediaError, LevelsError, CutError) as exc:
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
    evaluate = sub.add_parser(
        "evaluate",
        help="Score one frame-aligned cut.",
        description=(
            "Score one cut exactly. Audio and video share the cut, on a frame "
            "boundary. The rank is the audio level at that boundary. When the "
            "file has video, the result also says how different the two frames "
            "at the join are. A cut that breaks a window or protected speech is "
            "reported as not feasible, not given a low score."
        ),
    )
    _add_request_arguments(evaluate)
    optimize = sub.add_parser(
        "optimize",
        help="Search the windows for quieter cut points.",
        description=(
            "Search the outgoing and incoming windows for frame-aligned cuts and "
            "return the quietest ones. The result also lists every frame the "
            "search considered and the level at its edge. A loud cut is still "
            "returned when it is the best one the constraints allow. The picture "
            "difference is reported on those cuts and does not change the order. "
            "The score does not accept or reject the edit."
        ),
    )
    _add_request_arguments(optimize)
    match = sub.add_parser(
        "match",
        help="Search the windows for the closest-looking joins.",
        description=(
            "Search the outgoing and incoming windows for frame-aligned cuts and "
            "return the closest-looking ones. The order is a provisional sum of "
            "the gaze, mouth, expression, and head scores. The whole-frame score "
            "is reported and is not part of that order. The search does not read "
            "the audio. A pair whose face could not be read is still returned, "
            "with the missing side named. Nothing here accepts or rejects the edit."
        ),
    )
    _add_request_arguments(match)
    preview = sub.add_parser(
        "preview",
        help="Render a short clip of one cut so a person can watch and hear the join.",
        description=(
            "Render the cut applied to the recording: a hard cut, with audio and "
            "video on the same frame, and two seconds of what stays on either "
            "side. Candidate 0 is the best cut in an optimize result. Later "
            "numbers are the alternatives, in the order they were returned."
        ),
    )
    preview.add_argument(
        "--analysis",
        required=True,
        help="JSON written by optimize or evaluate.",
    )
    preview.add_argument(
        "--candidate",
        type=int,
        default=0,
        help="Which returned cut to play. 0 is the best. Default: 0.",
    )
    preview.add_argument(
        "--output",
        "-o",
        required=True,
        help="Where to write the mp4. Must be outside samples/.",
    )
    args = parser.parse_args(argv)

    if args.command == "transcribe":
        _transcribe(args)
        return 0
    if args.command == "inspect":
        _inspect(args)
        return 0
    if args.command in ("evaluate", "optimize"):
        _cut(args)
        return 0
    if args.command == "match":
        _match(args)
        return 0
    if args.command == "preview":
        _preview(args)
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


def _add_request_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--request", required=True, help="Request JSON.")
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Where to write the result JSON. Must be outside samples/.",
    )


def _cut(args: argparse.Namespace) -> None:
    import numpy as np

    from video_transition.cuts import evaluate, optimize, parse_request
    from video_transition.expression import FACE_HEIGHT, FACE_WIDTH
    from video_transition.frames import read_downscaled_video

    request_path = Path(args.request)
    try:
        data = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CutError(f"could not read the request {request_path}: {exc}") from exc
    if not isinstance(data, dict) or "source" not in data:
        raise CutError("the request needs a source file")
    source = Path(data["source"])
    output = Path(args.output)
    assert_output_safe(source, output)
    info = probe_file(source)
    samples = np.frombuffer(read_pcm(source), dtype="<i2")
    request = parse_request(data, need_cut=args.command == "evaluate")
    source_info = {
        "path": info.path.resolve().as_posix(),
        "duration_seconds": round(info.duration_seconds, 3),
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "frame_rate": 24,
        "video": info.video is not None,
    }
    run = evaluate if args.command == "evaluate" else optimize
    payload = run(samples, info.duration_seconds, request, source_info)
    if info.video is not None:
        _attach_visual(source, payload, read_downscaled_video)
        _attach_expression(
            source, payload, read_downscaled_video, FACE_WIDTH, FACE_HEIGHT, request.detail
        )
    if info.video is None:
        payload["analysis"]["notes"].append(
            "no video stream; cut points are on a 24 fps grid, "
            "the rate of the sample recordings"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(_cut_summary(payload), file=sys.stderr)


def _attach_visual(source: Path, payload: dict, read_frames) -> None:
    """Measure the frames of the cuts already chosen. Does not reorder them."""
    from video_transition.cuts import apply_visual
    needed: list[int] = []
    for candidate in [payload.get("best"), *payload.get("alternatives", [])]:
        if candidate is None:
            continue
        if candidate["outgoing_frame"] > 0:
            needed.append(candidate["outgoing_frame"] - 1)
        needed.append(candidate["incoming_frame"])
    if not needed:
        return
    try:
        frames = read_frames(source, max(needed))
    except MediaError as exc:
        payload["analysis"]["notes"].append(f"visual frames could not be read: {exc}")
        return
    apply_visual(payload, frames, 0)


def _attach_expression(
    source: Path,
    payload: dict,
    read_frames,
    width: int,
    height: int,
    detail: tuple[str, ...],
) -> None:
    """Measure blendshapes and head pose. Does not reorder the cuts."""
    from video_transition.cuts import apply_expression

    needed: list[int] = []
    for candidate in [payload.get("best"), *payload.get("alternatives", [])]:
        if candidate is None:
            continue
        if candidate["outgoing_frame"] > 0:
            needed.append(candidate["outgoing_frame"] - 1)
        needed.append(candidate["incoming_frame"])
    if not needed:
        return
    try:
        frames = read_frames(source, max(needed), width=width, height=height)
    except MediaError as exc:
        payload["analysis"]["notes"].append(f"expression frames could not be read: {exc}")
        return
    try:
        apply_expression(payload, frames, 0, detail)
    except MediaError as exc:
        payload["analysis"]["notes"].append(f"expression could not be measured: {exc}")


def _match(args: argparse.Namespace) -> None:
    from video_transition.cuts import frame_limit, frames_needed, match, parse_request
    from video_transition.expression import FACE_HEIGHT, FACE_WIDTH
    from video_transition.frames import read_downscaled_video

    request_path = Path(args.request)
    try:
        data = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CutError(f"could not read the request {request_path}: {exc}") from exc
    if not isinstance(data, dict) or "source" not in data:
        raise CutError("the request needs a source file")
    source = Path(data["source"])
    output = Path(args.output)
    assert_output_safe(source, output)
    info = probe_file(source)
    if info.video is None:
        raise CutError(f"{source} has no video stream, so there is no picture to compare")
    request = parse_request(data, need_cut=False)
    source_info = {
        "path": info.path.resolve().as_posix(),
        "duration_seconds": round(info.duration_seconds, 3),
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "frame_rate": 24,
        "video": True,
    }
    notes: list[str] = []
    visual = None
    faces = None
    through = frames_needed(request, info.duration_seconds)
    if through is not None:
        try:
            visual = read_downscaled_video(source, through)
        except MediaError as exc:
            notes.append(f"visual frames could not be read: {exc}")
        try:
            faces = read_downscaled_video(source, through, width=FACE_WIDTH, height=FACE_HEIGHT)
        except MediaError as exc:
            notes.append(f"expression frames could not be read: {exc}")
    payload = match(
        request,
        source_info,
        info.duration_seconds,
        visual,
        faces,
        limit=frame_limit(info.duration_seconds),
    )
    for note in notes:
        if note not in payload["analysis"]["notes"]:
            payload["analysis"]["notes"].append(note)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(_match_summary(payload), file=sys.stderr)


def _match_summary(payload: dict) -> str:
    reason = payload["infeasible"]
    if reason:
        return f"No feasible cut: {reason}"
    best = payload["best"]
    returned = payload["analysis"]["returned"]
    parts = []
    for name in ("gaze", "mouth", "expression", "head", "visual"):
        value = best["scores"].get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parts.append(f"{name} {value:.3f}")
        else:
            parts.append(f"{name} unmeasured")
    return (
        f"{returned} candidate{'s' if returned != 1 else ''}. "
        f"First in the picture order {best['outgoing_end_s']:.3f}s .. "
        f"{best['incoming_start_s']:.3f}s, {', '.join(parts)}."
    )


def _cut_summary(payload: dict) -> str:
    reason = payload["infeasible"]
    if reason:
        return f"No feasible cut: {reason}"
    best = payload["best"]
    louder = best["measurements"]["louder_edge_db"]
    if louder is None:
        level = "digital silence" if best["warnings"] else "unmeasured"
    else:
        level = f"{louder:.1f} dBFS"
    returned = payload["analysis"]["returned"]
    visual = best["scores"].get("visual")
    picture = f", visual {visual:.3f}" if isinstance(visual, (int, float)) else ""
    for name in ("gaze", "mouth", "expression", "head"):
        value = best["scores"].get(name)
        if isinstance(value, (int, float)):
            picture += f", {name} {value:.3f}"
    return (
        f"{returned} candidate{'s' if returned != 1 else ''}. "
        f"Best cut {best['outgoing_end_s']:.3f}s .. {best['incoming_start_s']:.3f}s, "
        f"louder edge {level}{picture}."
    )


def _preview(args: argparse.Namespace) -> None:
    from video_transition.preview import candidate_cut, render_preview

    analysis_path = Path(args.analysis)
    try:
        data = json.loads(analysis_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CutError(f"could not read the analysis {analysis_path}: {exc}") from exc
    source, outgoing, incoming = candidate_cut(data, args.candidate)
    result = render_preview(source, Path(args.output), outgoing, incoming)
    print(
        f"Wrote {result['output']} ({result['before_frames'] + result['after_frames']} frames). "
        f"The join is at {result['join_at_s']:.3f}s, "
        f"between source frames {outgoing - 1} and {incoming}."
    )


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
