"""Audio level over time for a whole recording.

The level is the RMS of each 10 ms of audio. At 44.1 kHz that is 441 samples
exactly, so level number n starts at sample n * 441 and at n / 100 seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from video_transition.media import MediaInfo

HOP_SAMPLES = 441

# Stands in for digital silence when two levels have to be compared.
_SILENCE_DB = -200.0


class LevelsError(Exception):
    """The audio or the requested range cannot be used."""


@dataclass(frozen=True)
class Levels:
    """One RMS value per hop. 1.0 is full scale. 0.0 is digital silence."""

    rms: np.ndarray
    sample_rate: int
    hop_samples: int
    sample_count: int
    source_path: str
    frame_rate: int | None

    @property
    def hop_seconds(self) -> float:
        return self.hop_samples / self.sample_rate

    @property
    def count(self) -> int:
        return int(self.rms.size)

    @property
    def unmeasured_samples(self) -> int:
        """Samples after the last whole hop. They have no level."""
        return self.sample_count - self.count * self.hop_samples

    def seconds(self, hop: int) -> float:
        return hop * self.hop_samples / self.sample_rate


def measure(info: MediaInfo, pcm: bytes) -> Levels:
    """Levels for a whole decoded recording. `pcm` is 16-bit mono."""
    if len(pcm) % 2:
        raise LevelsError(
            f"decoded audio from {info.path} is {len(pcm)} bytes, "
            "which is not a whole number of 16-bit samples"
        )
    samples = np.frombuffer(pcm, dtype="<i2")
    if samples.size < HOP_SAMPLES:
        raise LevelsError(
            f"{info.path} decoded to {samples.size} samples, "
            f"fewer than one {HOP_SAMPLES}-sample level"
        )
    return Levels(
        rms=rms_per_hop(samples, HOP_SAMPLES),
        sample_rate=info.sample_rate,
        hop_samples=HOP_SAMPLES,
        sample_count=int(samples.size),
        source_path=info.path.resolve().as_posix(),
        frame_rate=24 if info.video is not None else None,
    )


def rms_per_hop(samples: np.ndarray, hop: int) -> np.ndarray:
    """RMS of each whole run of `hop` samples. A shorter tail is left out."""
    count = samples.size // hop
    scaled = samples[: count * hop].astype(np.float64) / 32768.0
    return np.sqrt(np.mean(scaled.reshape(count, hop) ** 2, axis=1))


def to_db(rms: np.ndarray) -> np.ndarray:
    """dBFS. Digital silence is minus infinity."""
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(rms)


def comparable(db: np.ndarray) -> np.ndarray:
    """The same levels with digital silence as a very low finite number."""
    return np.where(np.isfinite(db), db, _SILENCE_DB)


def pooled_db(rms: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RMS, lowest level, and highest level of each run of `group` levels, in dBFS.

    The last run is shorter when the count does not divide evenly.
    """
    starts = np.arange(0, rms.size, group)
    sums = np.add.reduceat(rms.astype(np.float64) ** 2, starts)
    sizes = np.diff(np.append(starts, rms.size))
    overall = np.sqrt(sums / sizes)
    low = np.minimum.reduceat(rms, starts)
    high = np.maximum.reduceat(rms, starts)
    return to_db(overall), to_db(low), to_db(high)


def quiet_spans(db: np.ndarray, below_db: float, min_hops: int) -> list[tuple[int, int]]:
    """Runs of at least `min_hops` levels that are all under `below_db`.

    Each run is (first hop, hop after the last).
    """
    quiet = np.concatenate(([False], db < below_db, [False]))
    edges = np.flatnonzero(quiet[1:] != quiet[:-1])
    spans = zip(edges[0::2].tolist(), edges[1::2].tolist())
    return [(start, end) for start, end in spans if end - start >= min_hops]


def find_dips(db: np.ndarray, min_depth_db: float, reach: int) -> list[tuple[int, float]]:
    """Local low points, with how far each sits below its surroundings.

    The depth of a low point is measured on each side, up to `reach` levels
    away or until a lower level is met. The smaller side is the depth. Low
    points shallower than `min_depth_db` are left out.
    """
    values = comparable(db)
    count = values.size
    dips: list[tuple[int, float]] = []
    index = 1
    while index < count - 1:
        if values[index] >= values[index - 1]:
            index += 1
            continue
        last = index
        while last + 1 < count and values[last + 1] == values[index]:
            last += 1
        if last + 1 < count and values[last + 1] > values[index]:
            middle = (index + last) // 2
            depth = min(
                _rise(values, middle, -1, reach),
                _rise(values, middle, 1, reach),
            )
            if depth >= min_depth_db:
                dips.append((middle, float(depth)))
        index = last + 1
    return dips


def _rise(values: np.ndarray, index: int, step: int, reach: int) -> float:
    base = values[index]
    highest = base
    position = index + step
    for _ in range(reach):
        if position < 0 or position >= values.size or values[position] < base:
            break
        highest = max(highest, values[position])
        position += step
    return float(highest - base)


def frame_starting_in(levels: Levels, hop: int) -> int | None:
    """The video frame whose first instant falls inside this hop, if any."""
    if levels.frame_rate is None:
        return None
    # Frame k starts at k * sample_rate / frame_rate samples, which is not a
    # whole sample at 24 fps. Compare without dividing.
    first = hop * levels.hop_samples * levels.frame_rate
    after = (hop + 1) * levels.hop_samples * levels.frame_rate
    frame = -(-first // levels.sample_rate)
    if frame * levels.sample_rate < after:
        return int(frame)
    return None
