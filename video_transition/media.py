"""Read media files with ffprobe and ffmpeg.

Sample recordings are 44.1 kHz mono. When a file has video, it is 1920×1080
at a constant 24 fps. Audio and video both start at time 0. A file that
differs is an error, so later timestamps are not computed against the wrong
timebase.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Rates equal to this many fps count as 24. 23.976 is about 0.024 away.
_FPS = 24.0
_FPS_TOLERANCE = 0.001
# Half of one audio sample at 44.1 kHz.
_START_TOLERANCE = 0.5 / 44100

_NOT_INSTALLED = (
    "Could not run {program}. Install FFmpeg and make sure {program} is on PATH. "
    "See the setup section in README.md."
)


class MediaError(Exception):
    """The file could not be read, or it is not in the sample format."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    r_frame_rate: float
    avg_frame_rate: float
    start_seconds: float = 0.0


@dataclass(frozen=True)
class MediaInfo:
    path: Path
    duration_seconds: float
    audio_codec: str | None
    sample_rate: int
    channels: int
    video: VideoInfo | None
    audio_start_seconds: float = 0.0


def probe_file(path: Path) -> MediaInfo:
    if not path.is_file():
        raise MediaError(f"No such file: {path}")
    info = parse_probe(path, _run_ffprobe(path))
    check_sample_format(info)
    return info


def parse_probe(path: Path, probe: dict) -> MediaInfo:
    """Turn ffprobe JSON into measured fields. Missing fields are an error."""
    streams = probe.get("streams")
    if not isinstance(streams, list):
        raise MediaError(f"ffprobe returned no streams for {path}")

    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not _attached_picture(s)
    ]
    if len(audio) == 0:
        raise MediaError(f"{path} has no audio stream")
    if len(audio) != 1:
        raise MediaError(f"{path} has {len(audio)} audio streams; expected 1")
    if len(video) > 1:
        raise MediaError(f"{path} has {len(video)} video streams; expected 1")

    audio_stream = audio[0]
    codec = audio_stream.get("codec_name")
    audio_codec = str(codec) if codec else None
    info = MediaInfo(
        path=path,
        duration_seconds=_duration(probe, audio_stream, path),
        audio_codec=audio_codec,
        sample_rate=_as_int(audio_stream.get("sample_rate"), f"{path} audio sample rate"),
        channels=_as_int(audio_stream.get("channels"), f"{path} audio channels"),
        video=_video(video[0], path) if video else None,
        audio_start_seconds=_start(audio_stream, f"{path} audio start time"),
    )
    return info


def check_sample_format(info: MediaInfo) -> None:
    problems: list[str] = []
    if info.duration_seconds <= 0:
        problems.append(f"duration is {info.duration_seconds} seconds")
    if info.sample_rate != 44100:
        problems.append(f"audio sample rate is {info.sample_rate} Hz, expected 44100")
    if info.channels != 1:
        problems.append(f"audio channels are {info.channels}, expected 1 (mono)")
    # Decoded sample 0 is treated as time 0, and so is video frame 0.
    if abs(info.audio_start_seconds) > _START_TOLERANCE:
        problems.append(
            f"audio starts at {info.audio_start_seconds:.6f} s, expected 0"
        )
    if info.video is not None:
        video = info.video
        if abs(video.start_seconds) > _START_TOLERANCE:
            problems.append(f"video starts at {video.start_seconds:.6f} s, expected 0")
        if video.width != 1920 or video.height != 1080:
            problems.append(
                f"video size is {video.width}x{video.height}, expected 1920x1080"
            )
        if abs(video.r_frame_rate - video.avg_frame_rate) > _FPS_TOLERANCE:
            problems.append(
                "video frame rate is not constant "
                f"(r_frame_rate {video.r_frame_rate:.3f}, "
                f"avg_frame_rate {video.avg_frame_rate:.3f})"
            )
        elif abs(video.r_frame_rate - _FPS) > _FPS_TOLERANCE:
            problems.append(
                f"video frame rate is {video.r_frame_rate:.3f} fps, expected constant 24"
            )
    if problems:
        details = "\n".join(f"- {problem}" for problem in problems)
        raise MediaError(
            f"{info.path} does not match the sample format "
            "(44.1 kHz mono starting at 0; 1920x1080 at constant 24 fps when video "
            "is present):\n"
            f"{details}"
        )


def assert_output_safe(source: Path, output: Path) -> None:
    """Keep outputs out of the source file and out of samples/."""
    source_resolved = source.resolve()
    output_resolved = output.resolve()
    if output_resolved == source_resolved:
        raise MediaError(f"Refusing to overwrite the source file: {source_resolved}")
    if any(part.lower() == "samples" for part in output_resolved.parts):
        raise MediaError(
            f"Refusing to write {output_resolved}. "
            "Write outputs outside samples/."
        )


def needs_pcm_extraction(info: MediaInfo) -> bool:
    """A 16-bit PCM wav can be read as-is. Anything else is decoded first."""
    if info.video is not None:
        return True
    if info.audio_codec != "pcm_s16le":
        return True
    return info.path.suffix.lower() != ".wav"


def extract_wav(source: Path, dest: Path) -> None:
    """Decode the first audio stream to 44.1 kHz mono 16-bit PCM."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(dest),
    ]
    proc = _run(cmd, "ffmpeg")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MediaError(f"ffmpeg could not read the audio from {source}: {detail}")


def read_pcm(source: Path) -> bytes:
    """Decode the first audio stream from its start, as 16-bit little-endian PCM.

    The whole stream is decoded. Seeking to a window first returned slightly
    different sample values on the sample recordings.
    """
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-f",
        "s16le",
        "-c:a",
        "pcm_s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True)
    except FileNotFoundError as exc:
        raise MediaError(_NOT_INSTALLED.format(program="ffmpeg")) from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        detail = detail or f"exit code {proc.returncode}"
        raise MediaError(f"ffmpeg could not read the audio from {source}: {detail}")
    return proc.stdout


def _run_ffprobe(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-hide_banner",
        "-loglevel",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = _run(cmd, "ffprobe")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MediaError(f"ffprobe could not read {path}: {detail}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError(f"ffprobe returned unreadable output for {path}") from exc
    if not isinstance(data, dict):
        raise MediaError(f"ffprobe returned unreadable output for {path}")
    return data


def _run(cmd: list[str], program: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise MediaError(_NOT_INSTALLED.format(program=program)) from exc


def _attached_picture(stream: dict) -> bool:
    disposition = stream.get("disposition") or {}
    return bool(disposition.get("attached_pic"))


def _duration(probe: dict, audio_stream: dict, path: Path) -> float:
    # Container duration is the file timeline. An AAC stream can be a few
    # milliseconds shorter than the video because of encoder delay.
    raw = (probe.get("format") or {}).get("duration")
    if raw is None:
        raw = audio_stream.get("duration")
    if raw is None:
        raise MediaError(f"duration could not be measured for {path}")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"duration could not be measured for {path}") from exc


def _video(stream: dict, path: Path) -> VideoInfo:
    width = _as_int(stream.get("width"), f"{path} video width")
    height = _as_int(stream.get("height"), f"{path} video height")
    r_rate = _frame_rate(stream.get("r_frame_rate"), path)
    avg_rate = _frame_rate(stream.get("avg_frame_rate"), path)
    return VideoInfo(
        width=width,
        height=height,
        r_frame_rate=r_rate,
        avg_frame_rate=avg_rate,
        start_seconds=_start(stream, f"{path} video start time"),
    )


def _start(stream: dict, what: str) -> float:
    # A wav file reports no stream start time. Its first sample is time 0.
    value = stream.get("start_time")
    if value is None or value == "N/A" or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"{what} could not be measured") from exc


def _frame_rate(value: object, path: Path) -> float:
    if value is None or value == "N/A" or value == "":
        raise MediaError(f"video frame rate could not be measured for {path}")
    text = str(value)
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            den_f = float(den)
            if den_f == 0:
                raise MediaError(f"video frame rate could not be measured for {path}")
            return float(num) / den_f
        return float(text)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"video frame rate could not be measured for {path}") from exc


def _as_int(value: object, what: str) -> int:
    if value is None or value == "N/A" or value == "":
        raise MediaError(f"{what} could not be measured")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"{what} could not be measured") from exc
