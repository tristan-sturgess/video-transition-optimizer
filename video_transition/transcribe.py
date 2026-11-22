"""Verbatim transcription with CrisperWhisper 2.0."""

from __future__ import annotations

import importlib.metadata
import math
import sys
import tempfile
from pathlib import Path

from video_transition.media import MediaInfo, extract_wav, needs_pcm_extraction

MODEL_IDS = {
    "large": "nyralabs/CrisperWhisper2.0_large",
    "medium": "nyralabs/CrisperWhisper2.0_medium",
    "small": "nyralabs/CrisperWhisper2.0_small",
    "turbo": "nyralabs/CrisperWhisper2.0_turbo",
}


def transcribe_file(info: MediaInfo, model_size: str, language: str) -> dict:
    if model_size not in MODEL_IDS:
        known = ", ".join(MODEL_IDS)
        raise ValueError(f"Unknown model {model_size!r}. Expected one of: {known}")

    with tempfile.TemporaryDirectory(prefix="video-transition-") as tmp:
        audio_path = _audio_path(info, Path(tmp))
        model, device, compute_type = _load_model(model_size)
        print("Transcribing...", file=sys.stderr, flush=True)
        result = model.transcribe(
            str(audio_path),
            language=language,
            mode="verbatim",
            word_timestamps=True,
            word_confidence=True,
        )
    return _payload(info, result, model_size, language, device, compute_type)


def uncovered_transcript(text: str | None, words: list[dict]) -> str | None:
    """Note when the transcript text goes beyond the timestamped words.

    The aligner drops words it cannot place. Those words stay in the text
    and are not given invented times.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    norm_text = " ".join(text.split())
    pieces = []
    for word in words:
        raw = word.get("word")
        if isinstance(raw, str) and raw.strip():
            pieces.append(" ".join(raw.split()))
    norm_joined = " ".join(pieces)
    if norm_text == norm_joined:
        return None
    if norm_joined and norm_text.startswith(norm_joined + " "):
        rest = norm_text[len(norm_joined) :].strip()
        return "timestamps were not returned for the end of the transcript: " + repr(rest)
    if not norm_joined:
        return "timestamps were not returned for the transcript: " + repr(norm_text)
    return "transcript text and timestamped words do not match"


def words_from_model(model_words, unmeasured: list[str]) -> list[dict]:
    """Copy word timings. A missing time stays missing."""
    if model_words is None:
        unmeasured.append("word timestamps were not returned")
        return []

    records: list[dict] = []
    missing_time_indexes: list[int] = []
    missing_probability = 0
    for index, model_word in enumerate(model_words):
        text = _word_text(model_word)
        start = _seconds(_field(model_word, "start"))
        end = _seconds(_field(model_word, "end"))
        probability = _probability(_field(model_word, "probability"))
        if text is None:
            unmeasured.append(f"word index {index}: text could not be read")
        if start is None or end is None:
            missing_time_indexes.append(index)
        elif end < start:
            shown = text if text is not None else ""
            unmeasured.append(
                f"word index {index} ({shown!r}): end {end:.3f} is before start {start:.3f}"
            )
        if probability is None:
            missing_probability += 1
        records.append(
            {
                "word": text,
                "start": start,
                "end": end,
                "probability": probability,
            }
        )

    count = len(records)
    if missing_time_indexes:
        if len(missing_time_indexes) == count:
            unmeasured.append(f"start or end time missing for all {count} words")
        else:
            for index in missing_time_indexes:
                shown = records[index]["word"]
                label = shown if shown is not None else ""
                unmeasured.append(
                    f"word index {index} ({label!r}): start or end time missing"
                )
    if missing_probability:
        unmeasured.append(
            f"word probability missing for {missing_probability} of {count} words"
        )
    return records


def _audio_path(info: MediaInfo, tmp: Path) -> Path:
    if not needs_pcm_extraction(info):
        return info.path
    dest = tmp / "audio.wav"
    print("Decoding audio...", file=sys.stderr, flush=True)
    extract_wav(info.path, dest)
    return dest


def _load_model(model_size: str):
    import os

    # Windows without Developer Mode cannot symlink the Hugging Face cache.
    # The cache still works; this only skips the repeated warning.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    import torch
    from crisperwhisper import CrisperWhisperModel

    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
    else:
        device = "cpu"
        compute_type = "float32"

    # PyTorch runs on Windows and macOS. CTranslate2 does not.
    print(
        f"Loading CrisperWhisper 2.0 {model_size} "
        f"(transformers, {device}, {compute_type}).",
        file=sys.stderr,
        flush=True,
    )
    model = CrisperWhisperModel(
        MODEL_IDS[model_size],
        backend="transformers",
        device=device,
        compute_type=compute_type,
    )
    return model, device, compute_type


def _payload(
    info: MediaInfo,
    result,
    model_size: str,
    language: str,
    device: str,
    compute_type: str,
) -> dict:
    unmeasured: list[str] = []
    text = getattr(result, "text", None)
    if text is None:
        unmeasured.append("transcript text was not returned")
    elif not isinstance(text, str):
        text = str(text)

    model_words = getattr(result, "words", None)
    words = words_from_model(model_words, unmeasured)
    if model_words is not None and isinstance(text, str):
        note = uncovered_transcript(text, words)
        if note:
            unmeasured.append(note)
    processing = _seconds(getattr(result, "processing_time", None))
    if processing is None:
        unmeasured.append("processing time was not returned")
    timing_method = getattr(result, "timing_method", None)
    if timing_method is None:
        unmeasured.append("timing method was not returned")

    video = None
    if info.video is not None:
        video = {
            "width": info.video.width,
            "height": info.video.height,
            "frame_rate": 24,
        }
    if info.audio_codec is None:
        unmeasured.append("audio codec could not be measured")

    return {
        "tool": "video-transition",
        "tool_version": _package_version("video-transition", "tool version", unmeasured),
        "source": {
            "path": info.path.resolve().as_posix(),
            "duration_seconds": round(info.duration_seconds, 3),
            "audio": {
                "codec": info.audio_codec,
                "sample_rate": info.sample_rate,
                "channels": info.channels,
            },
            "video": video,
        },
        "model": {
            "name": model_size,
            "id": MODEL_IDS[model_size],
            "backend": "transformers",
            "device": device,
            "compute_type": compute_type,
            "mode": "verbatim",
            "language": language,
            "timing_method": timing_method,
            "crisperwhisper_version": _package_version(
                "crisperwhisper", "crisperwhisper version", unmeasured
            ),
            "torch_version": _torch_version(unmeasured),
        },
        "text": text,
        "words": words,
        "processing_time_seconds": processing,
        "unmeasured": unmeasured,
    }


def _package_version(name: str, label: str, unmeasured: list[str]) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        unmeasured.append(f"{label} could not be read")
        return None


def _torch_version(unmeasured: list[str]) -> str | None:
    try:
        import torch
    except ImportError:
        unmeasured.append("torch version could not be read")
        return None
    version = getattr(torch, "__version__", None)
    if not version:
        unmeasured.append("torch version could not be read")
        return None
    return str(version)


def _word_text(model_word) -> str | None:
    value = _field(model_word, "word")
    if value is None:
        return None
    return str(value)


def _field(model_word, name: str):
    if isinstance(model_word, dict):
        return model_word.get(name)
    return getattr(model_word, name, None)


def _seconds(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, 3)


def _probability(value) -> float | None:
    number = _seconds(value)
    if number is None:
        return None
    return number
