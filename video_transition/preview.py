"""Render a short clip of one hard cut so a person can watch and hear the join.

The cut is the same one `optimize` returns: frames `outgoing_frame` through
`incoming_frame - 1` are removed, and the audio is cut on those same frame
boundaries. There is no fade. Two seconds of what stays is kept on either
side, less when the file runs out.
"""

from __future__ import annotations

import math
from pathlib import Path

from video_transition.cuts import FRAME_RATE, frame_sample, frame_seconds
from video_transition.media import MediaError, MediaInfo, assert_output_safe, probe_file

# A few seconds is enough to hear a click and see a jump. Two seconds is
# 48 frames at 24 fps.
PREVIEW_SECONDS = 2.0
PREVIEW_PAD_FRAMES = int(PREVIEW_SECONDS * FRAME_RATE)


def render_preview(
    source: Path,
    output: Path,
    outgoing_frame: int,
    incoming_frame: int,
    *,
    pad_frames: int = PREVIEW_PAD_FRAMES,
) -> dict:
    """Write a short mp4 of the cut applied to `source`.

    The picture and the sound are cut on the same frame. The file is H.264
    and AAC so an ordinary player can open it. The join is a hard cut.
    """
    if pad_frames < 1:
        raise MediaError(f"preview pad is {pad_frames} frames")
    if outgoing_frame < 1:
        raise MediaError(
            "the cut removes the start of the file, so there is no picture before the join"
        )
    if incoming_frame <= outgoing_frame:
        raise MediaError("the incoming cut is not after the outgoing cut, so nothing would be removed")
    info = probe_file(source)
    if info.video is None:
        raise MediaError(f"{source} has no video to preview")
    limit = _exclusive_end(info)
    if outgoing_frame > limit or incoming_frame > limit:
        raise MediaError(
            f"the cut frames {outgoing_frame} and {incoming_frame} run past the end of {source}"
        )
    before_start = max(0, outgoing_frame - pad_frames)
    before_end = outgoing_frame
    after_start = incoming_frame
    after_end = min(limit, incoming_frame + pad_frames)
    if after_end <= after_start:
        raise MediaError("the incoming cut is at the end of the file, so there is nothing after the join")
    assert_output_safe(source, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _encode(
        info,
        output,
        before_start,
        before_end,
        after_start,
        after_end,
    )
    before_frames = before_end - before_start
    return {
        "output": output.resolve().as_posix(),
        "outgoing_frame": outgoing_frame,
        "incoming_frame": incoming_frame,
        "before_frames": before_frames,
        "after_frames": after_end - after_start,
        "join_at_s": round(frame_seconds(before_frames), 3),
        "pad_frames": pad_frames,
        "fade": "none",
    }


def candidate_cut(analysis: dict, candidate: int) -> tuple[Path, int, int]:
    """Source and frames for candidate 0 (the best) or a later alternative."""
    if not isinstance(analysis, dict):
        raise MediaError("the analysis must be a JSON object")
    source_info = analysis.get("source")
    if not isinstance(source_info, dict) or not source_info.get("path"):
        raise MediaError("the analysis has no source path")
    if candidate < 0:
        raise MediaError(f"candidate {candidate} is not a returned cut")
    chosen = analysis.get("best") if candidate == 0 else None
    if candidate > 0:
        alternatives = analysis.get("alternatives") or []
        index = candidate - 1
        if index >= len(alternatives):
            raise MediaError(
                f"candidate {candidate} is not in the analysis "
                f"({1 + len(alternatives)} cuts were returned)"
            )
        chosen = alternatives[index]
    if not isinstance(chosen, dict):
        raise MediaError("the analysis has no cut to preview")
    try:
        outgoing = int(chosen["outgoing_frame"])
        incoming = int(chosen["incoming_frame"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError("the candidate has no frame cut") from exc
    return Path(str(source_info["path"])), outgoing, incoming


def _exclusive_end(info: MediaInfo) -> int:
    """First frame index past the end of the file."""
    return max(0, int(math.floor((info.duration_seconds + 1e-3) * FRAME_RATE)))


def _encode(
    info: MediaInfo,
    output: Path,
    before_start: int,
    before_end: int,
    after_start: int,
    after_end: int,
) -> None:
    """Concat the kept frames and samples on either side of the cut."""
    from video_transition.media import _run

    before_audio = (frame_sample(before_start), frame_sample(before_end))
    after_audio = (frame_sample(after_start), frame_sample(after_end))
    graph = ";".join(
        [
            f"[0:v]trim=start_frame={before_start}:end_frame={before_end},setpts=PTS-STARTPTS[v0]",
            f"[0:a]atrim=start_sample={before_audio[0]}:end_sample={before_audio[1]},asetpts=PTS-STARTPTS[a0]",
            f"[0:v]trim=start_frame={after_start}:end_frame={after_end},setpts=PTS-STARTPTS[v1]",
            f"[0:a]atrim=start_sample={after_audio[0]}:end_sample={after_audio[1]},asetpts=PTS-STARTPTS[a1]",
            "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
        ]
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(info.path),
        "-filter_complex",
        graph,
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(output),
    ]
    proc = _run(cmd, "ffmpeg")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MediaError(f"ffmpeg could not write the preview {output}: {detail}")
