"""One range of a recording, as the text an agent reads.

Every time that is drawn on the image is also printed here, so a time never
has to be read off the picture.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from video_transition import levels as lv
from video_transition.levels import Levels, LevelsError

# A quiet span is at least this many levels long (50 ms).
QUIET_MIN_HOPS = 5
# A dip is at least this far below the level on both sides, within 150 ms.
DIP_MIN_DEPTH_DB = 6.0
DIP_REACH_HOPS = 15

MAX_QUIET_LABELS = 26
MAX_DIP_LABELS = 20
MAX_WORDS_LISTED = 80
TABLE_MAX_ROWS = 300

# Digital silence counts as this level when the recording's own range is
# worked out. 16-bit audio cannot hold a quieter sound.
_STATS_FLOOR_DB = -100.0


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float

    @property
    def is_filler(self) -> bool:
        return self.text.startswith("[")


@dataclass(frozen=True)
class Transcript:
    words: list[Word]
    without_time: int
    source_path: str | None


@dataclass(frozen=True)
class Scale:
    """How loud this recording is, measured over all of it."""

    low_db: float
    high_db: float
    quiet_db: float
    quiet_was_given: bool
    axis_bottom_db: float
    axis_top_db: float


@dataclass(frozen=True)
class QuietSpan:
    label: str | None
    start_hop: int
    end_hop: int
    lowest_hop: int
    lowest_db: float


@dataclass(frozen=True)
class Dip:
    label: str
    hop: int
    db: float
    depth_db: float


@dataclass(frozen=True)
class View:
    levels: Levels
    scale: Scale
    start_hop: int
    end_hop: int
    db: np.ndarray
    transcript: Transcript | None
    words: list[Word]
    quiet: list[QuietSpan]
    dips: list[Dip] | None
    dips_left_out: int
    notes: list[str] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.levels.seconds(self.start_hop)

    @property
    def end(self) -> float:
        return self.levels.seconds(self.end_hop)

    @property
    def hops(self) -> int:
        return self.end_hop - self.start_hop

    @property
    def labelled_quiet(self) -> list[QuietSpan]:
        return [span for span in self.quiet if span.label is not None]


@dataclass(frozen=True)
class ImageNote:
    """What the image shows, for the text that goes with it."""

    path: Path
    width_px: int
    height_px: int
    plot_width_px: int
    hops_per_step: int
    words_labelled: int
    frames_drawn: bool


def load_transcript(path: Path) -> Transcript:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_words = data["words"]
        if not isinstance(raw_words, list):
            raise TypeError("words is not a list")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LevelsError(f"{path} is not a transcript this tool can read: {exc}") from exc
    words: list[Word] = []
    without_time = 0
    for raw in raw_words:
        start, end = raw.get("start"), raw.get("end")
        if not _is_time(start) or not _is_time(end) or end < start:
            without_time += 1
            continue
        words.append(Word(str(raw.get("word")), float(start), float(end)))
    source = data.get("source")
    source_path = source.get("path") if isinstance(source, dict) else None
    return Transcript(words, without_time, source_path)


def measure_scale(db: np.ndarray, quiet_db: float | None) -> Scale:
    finite = np.maximum(lv.comparable(db), _STATS_FLOOR_DB)
    low, high = np.percentile(finite, [10, 90])
    bottom = 5.0 * math.floor(float(np.percentile(finite, 1)) / 5.0)
    top = min(0.0, 5.0 * math.ceil(float(finite.max()) / 5.0))
    if top - bottom < 10.0:
        bottom = top - 10.0
    return Scale(
        low_db=float(low),
        high_db=float(high),
        quiet_db=float(quiet_db) if quiet_db is not None else float((low + high) / 2),
        quiet_was_given=quiet_db is not None,
        axis_bottom_db=bottom,
        axis_top_db=top,
    )


def resolve_range(
    levels: Levels, start: float | None, end: float | None
) -> tuple[int, int, list[str]]:
    """Turn a range in seconds into whole levels. The range grows to fit."""
    notes: list[str] = []
    measured_end = levels.seconds(levels.count)
    if start is None:
        start = 0.0
    if end is None:
        end = measured_end
    if not math.isfinite(start) or not math.isfinite(end):
        raise LevelsError("--start and --end must be numbers of seconds")
    if start < 0:
        raise LevelsError(f"--start is {start:g}; the recording starts at 0")
    if end <= start:
        raise LevelsError(f"--end ({end:g}) must be after --start ({start:g})")
    if start >= measured_end:
        raise LevelsError(
            f"--start is {start:g}, but the recording has levels only up to "
            f"{measured_end:.3f} s"
        )
    if end > measured_end:
        notes.append(
            f"--end was {end:g}. The recording has levels up to {measured_end:.3f} s, "
            "so the range stops there."
        )
        end = measured_end
    start_hop = round(start * levels.sample_rate) // levels.hop_samples
    end_hop = -(-round(end * levels.sample_rate) // levels.hop_samples)
    end_hop = min(max(end_hop, start_hop + 1), levels.count)
    return start_hop, end_hop, notes


def build(
    levels: Levels,
    transcript: Transcript | None,
    start: float | None,
    end: float | None,
    quiet_db: float | None,
    detail_hops: int,
) -> View:
    """Everything the text and the image need for one range.

    Dips are marked only when the range has `detail_hops` levels or fewer.
    """
    start_hop, end_hop, notes = resolve_range(levels, start, end)
    db_all = lv.to_db(levels.rms)
    scale = measure_scale(db_all, quiet_db)

    spans = [
        span
        for span in lv.quiet_spans(db_all, scale.quiet_db, QUIET_MIN_HOPS)
        if span[0] < end_hop and span[1] > start_hop
    ]
    quiet = _label_quiet(spans, db_all)

    dips: list[Dip] | None = None
    dips_left_out = 0
    if end_hop - start_hop <= detail_hops:
        dips, dips_left_out = _label_dips(db_all, start_hop, end_hop, spans)

    words: list[Word] = []
    if transcript is not None:
        t0, t1 = levels.seconds(start_hop), levels.seconds(end_hop)
        words = [w for w in transcript.words if _overlaps(w, t0, t1)]
        if transcript.without_time:
            notes.append(
                f"{transcript.without_time} words in the transcript have no usable "
                "time and are not shown."
            )
        if transcript.source_path and transcript.source_path != levels.source_path:
            notes.append(
                "The transcript was made from a different file "
                f"({transcript.source_path}). Its word times may not line up "
                "with these levels."
            )
    return View(
        levels=levels,
        scale=scale,
        start_hop=start_hop,
        end_hop=end_hop,
        db=db_all[start_hop:end_hop],
        transcript=transcript,
        words=words,
        quiet=quiet,
        dips=dips,
        dips_left_out=dips_left_out,
        notes=notes,
    )


def report(view: View, image: ImageNote | None, table: bool) -> str:
    levels = view.levels
    scale = view.scale
    hop_ms = levels.hop_seconds * 1000
    lines = [
        f"source: {levels.source_path}",
        f"range: {view.start:.3f} to {view.end:.3f} s ({view.end - view.start:.3f} s). "
        f"The recording has levels from 0.000 to {levels.seconds(levels.count):.3f} s.",
        f"levels: RMS of each {hop_ms:g} ms, in dBFS (0 is full scale, lower is quieter).",
        f"this recording: a tenth of its levels are below {scale.low_db:.1f} dBFS "
        f"and a tenth are above {scale.high_db:.1f} dBFS.",
    ]
    lines += [f"note: {note}" for note in view.notes]
    if image is not None:
        lines += [""] + _image_lines(view, image)
    lines += [""] + _word_lines(view)
    lines += [""] + _quiet_lines(view)
    lines += [""] + _dip_lines(view, image)
    if table:
        lines += [""] + _table_lines(view)
    return "\n".join(lines) + "\n"


def _image_lines(view: View, image: ImageNote) -> list[str]:
    scale = view.scale
    hop_ms = view.levels.hop_seconds * 1000
    lines = [
        f"image: {image.path.resolve().as_posix()} ({image.width_px} x {image.height_px} px)",
        f"  The level axis runs from {scale.axis_bottom_db:.0f} to {scale.axis_top_db:.0f} "
        "dBFS. It is the same at every zoom for this recording.",
    ]
    shown = ["quiet spans as green bands with letters"]
    if view.dips:
        shown.append("dips as numbered red triangles")
    if view.transcript is not None:
        shown.append("transcript words in the lane above the plot, fillers in orange")
    if image.frames_drawn:
        shown.append("video frame starts as dotted lines with frame numbers")
    lines.append("  It shows " + "; ".join(shown) + ".")
    if view.words and image.hops_per_step == 1 and image.words_labelled < len(view.words):
        lines.append(
            f"  {image.words_labelled} of {len(view.words)} words have a label. "
            "The rest did not fit. All of them are listed below."
        )
    if image.hops_per_step > 1:
        limit = image.plot_width_px * view.levels.hop_seconds
        step_ms = image.hops_per_step * hop_ms
        lines += [
            f"warning: this range is {view.end - view.start:.3f} s, too wide for the image "
            f"to draw every {hop_ms:g} ms level. Each step drawn covers {step_ms:g} ms "
            "and shows the highest level in it.",
            "  That is enough to find long quiet stretches and short noises in them. It "
            "does not show where a word starts or ends, and word labels and dips are "
            "left out.",
            f"  For every level, labels, and dips, use a range of {limit:.3f} s or less, "
            f"for example: --start {view.start:.3f} --end "
            f"{min(view.start + limit, view.levels.seconds(view.levels.count)):.3f}",
        ]
    return lines


def _word_lines(view: View) -> list[str]:
    if view.transcript is None:
        return ["words: no transcript was given (--transcript)."]
    if not view.words:
        return ["words: the transcript has no words in this range."]
    if len(view.words) > MAX_WORDS_LISTED:
        fillers = sum(1 for word in view.words if word.is_filler)
        return [
            f"words: {len(view.words)} in this range ({fillers} in brackets, such as "
            "[UM]). Too many to list here. They are in the transcript."
        ]
    lines = [
        "words (times from the transcript, which are approximate):",
        "     start       end  word",
    ]
    lines += [f"  {word.start:8.3f}  {word.end:8.3f}  {word.text}" for word in view.words]
    return lines


def _quiet_lines(view: View) -> list[str]:
    scale = view.scale
    if scale.quiet_was_given:
        basis = f"below {scale.quiet_db:.1f} dBFS, from --quiet-db"
    else:
        basis = (
            f"below {scale.quiet_db:.1f} dBFS, halfway between the two levels above; "
            "change it with --quiet-db"
        )
    min_ms = QUIET_MIN_HOPS * view.levels.hop_seconds * 1000
    head = f"quiet spans (every level {basis}; {min_ms:g} ms or longer)"
    labelled = view.labelled_quiet
    if not labelled:
        return [head + ": none in this range."]
    lines = [
        head + ":",
        "  label     start       end  length    lowest        at",
    ]
    for span in labelled:
        start = view.levels.seconds(span.start_hop)
        end = view.levels.seconds(span.end_hop)
        lines.append(
            f"  {span.label:<5}  {start:8.3f}  {end:8.3f}  {end - start:6.3f}  "
            f"{_db(span.lowest_db):>8}  {view.levels.seconds(span.lowest_hop):8.3f}"
        )
    left_out = len(view.quiet) - len(labelled)
    if left_out:
        lines.append(
            f"  {left_out} shorter quiet spans in this range are not listed or drawn. "
            f"These are the {len(labelled)} longest. "
            "Use a narrower range to get them all."
        )
    lines.append(
        "  A quiet span is a measurement, not proof that nothing is said there. "
        "Quiet consonants and the ends of words can fall inside one."
    )
    return lines


def _dip_lines(view: View, image: ImageNote | None) -> list[str]:
    reach_ms = DIP_REACH_HOPS * view.levels.hop_seconds * 1000
    head = (
        f"dips (lowest points outside quiet spans, at least {DIP_MIN_DEPTH_DB:g} dB "
        f"below the level within {reach_ms:g} ms on each side)"
    )
    if view.dips is None:
        return [head + ": not marked for a range this wide."]
    if not view.dips:
        return [head + ": none in this range."]
    lines = [head + ":", "  label      time     dBFS   depth"]
    for dip in view.dips:
        lines.append(
            f"  {dip.label:<5}  {view.levels.seconds(dip.hop):8.3f}  {_db(dip.db):>7}  "
            f"{dip.depth_db:6.1f}"
        )
    if view.dips_left_out:
        lines.append(
            f"  {view.dips_left_out} shallower dips are not listed. "
            "Use a narrower range to list them."
        )
    return lines


def _table_lines(view: View) -> list[str]:
    levels = view.levels
    hop_ms = levels.hop_seconds * 1000
    group = -(-view.hops // TABLE_MAX_ROWS)
    if group > 1:
        return _pooled_table_lines(view, group)

    marks = _marks_by_hop(view)
    words = _words_by_hop(view)
    width = max([len(text) for text in words.values()] + [4])
    lines = [
        f"levels (one row per {hop_ms:g} ms; the time is where the {hop_ms:g} ms starts):",
        f"      time     dBFS  mark  {'word':<{width}}  frame",
    ]
    for offset in range(view.hops):
        hop = view.start_hop + offset
        frame = lv.frame_starting_in(levels, hop)
        frame_text = ""
        if frame is not None:
            frame_text = f"frame {frame} starts at {frame / levels.frame_rate:.3f}"
        line = (
            f"  {levels.seconds(hop):8.3f}  {_db(float(view.db[offset])):>7}  "
            f"{marks.get(hop, ''):<4}  {words.get(hop, ''):<{width}}  {frame_text}"
        )
        lines.append(line.rstrip())
    return lines


def _pooled_table_lines(view: View, group: int) -> list[str]:
    levels = view.levels
    hop_ms = levels.hop_seconds * 1000
    limit = TABLE_MAX_ROWS * levels.hop_seconds
    rms = levels.rms[view.start_hop : view.end_hop]
    overall, low, high = lv.pooled_db(rms, group)
    lines = [
        f"warning: this range holds {view.hops} levels. To keep the table to "
        f"{TABLE_MAX_ROWS} rows, each row covers {group * hop_ms:g} ms.",
        f"  For one row per {hop_ms:g} ms, with words, marks, and frames, use a range of "
        f"{limit:.3f} s or less, for example: --start {view.start:.3f} --end "
        f"{min(view.start + limit, levels.seconds(levels.count)):.3f}",
        f"levels (one row per {group * hop_ms:g} ms; dBFS is the RMS over the row, low and "
        f"high are its lowest and highest {hop_ms:g} ms level):",
        "      time     dBFS      low     high",
    ]
    for row in range(overall.size):
        hop = view.start_hop + row * group
        lines.append(
            f"  {levels.seconds(hop):8.3f}  {_db(float(overall[row])):>7}  "
            f"{_db(float(low[row])):>7}  {_db(float(high[row])):>7}"
        )
    return lines


def _label_quiet(spans: list[tuple[int, int]], db_all: np.ndarray) -> list[QuietSpan]:
    kept = set(sorted(spans, key=lambda span: span[0] - span[1])[:MAX_QUIET_LABELS])
    quiet: list[QuietSpan] = []
    letter = 0
    for span in spans:
        start, end = span
        lowest = start + int(np.argmin(lv.comparable(db_all[start:end])))
        label = None
        if span in kept:
            label = chr(ord("A") + letter)
            letter += 1
        quiet.append(QuietSpan(label, start, end, lowest, float(db_all[lowest])))
    return quiet


def _label_dips(
    db_all: np.ndarray, start_hop: int, end_hop: int, spans: list[tuple[int, int]]
) -> tuple[list[Dip], int]:
    first = max(0, start_hop - DIP_REACH_HOPS)
    last = min(db_all.size, end_hop + DIP_REACH_HOPS)
    found = [
        (first + offset, depth)
        for offset, depth in lv.find_dips(db_all[first:last], DIP_MIN_DEPTH_DB, DIP_REACH_HOPS)
    ]
    found = [
        (hop, depth)
        for hop, depth in found
        if start_hop <= hop < end_hop and not any(s <= hop < e for s, e in spans)
    ]
    kept = sorted(sorted(found, key=lambda dip: -dip[1])[:MAX_DIP_LABELS])
    dips = [
        Dip(str(number), hop, float(db_all[hop]), depth)
        for number, (hop, depth) in enumerate(kept, start=1)
    ]
    return dips, len(found) - len(kept)


def _marks_by_hop(view: View) -> dict[int, str]:
    marks: dict[int, str] = {}
    for span in view.labelled_quiet:
        for hop in range(max(span.start_hop, view.start_hop), min(span.end_hop, view.end_hop)):
            marks[hop] = span.label or ""
    for dip in view.dips or []:
        marks[dip.hop] = dip.label
    return marks


def _words_by_hop(view: View) -> dict[int, str]:
    """The word being said when each level starts, by the transcript's times."""
    words: dict[int, str] = {}
    for word in view.words:
        for hop in range(view.start_hop, view.end_hop):
            time = view.levels.seconds(hop)
            if word.start <= time < word.end and hop not in words:
                words[hop] = word.text
    return words


def _overlaps(word: Word, start: float, end: float) -> bool:
    if word.start == word.end:
        return start <= word.start < end
    return word.start < end and word.end > start


def _is_time(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _db(value: float) -> str:
    return f"{value:.1f}" if math.isfinite(value) else "-inf"
