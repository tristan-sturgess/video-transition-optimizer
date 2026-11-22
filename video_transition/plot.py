"""Draw one range of a recording's audio level as an image."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from video_transition import levels as lv
from video_transition.view import ImageNote, View, Word

# Sizes in pixels. The image stays under 1568 px on its long side, which is
# where some vision models start to shrink an image before reading it.
WIDTH_PX = 1500
HEIGHT_PX = 700
PLOT_LEFT_PX = 70
PLOT_WIDTH_PX = 1410
PLOT_BOTTOM_PX = 58
PLOT_HEIGHT_PX = 500
LANE_GAP_PX = 6
LANE_HEIGHT_PX = 84
LANE_ROWS = 3
_DPI = 100

# One level per pixel column is the most the plot area can show.
DETAIL_HOPS = PLOT_WIDTH_PX

# Frame starts are drawn up to this range. Past it the lines crowd the plot.
FRAME_MAX_SECONDS = 3.0
# Word edges are carried down into the plot up to this many words.
WORD_LINES_MAX = 60

_CHAR_PX = 7.0
_LEVEL = "#4c78a8"
_LEVEL_DARK = "#1f3b5c"
_QUIET = "#2ca02c"
_QUIET_DARK = "#17691a"
_DIP = "#c0392b"
_WORD_FILL, _WORD_EDGE = "#ddd6ee", "#674ea7"
_FILLER_FILL, _FILLER_EDGE = "#fbd9b5", "#d9730d"

_TICK_STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600]
# As many labelled times as fit without the labels touching.
_MAX_TICKS = 30


def draw(view: View, path: Path) -> ImageNote:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = view.levels
    scale = view.scale
    t0, t1 = view.start, view.end
    bottom, top = scale.axis_bottom_db, scale.axis_top_db
    group = -(-view.hops // PLOT_WIDTH_PX)
    detailed = group == 1

    fig = plt.figure(figsize=(WIDTH_PX / _DPI, HEIGHT_PX / _DPI), dpi=_DPI)
    ax = fig.add_axes(_box(PLOT_BOTTOM_PX, PLOT_HEIGHT_PX))
    lane = fig.add_axes(_box(PLOT_BOTTOM_PX + PLOT_HEIGHT_PX + LANE_GAP_PX, LANE_HEIGHT_PX))

    if detailed:
        edges = t0 + np.arange(view.hops + 1) * levels.hop_seconds
        values = _clip(view.db, bottom, top)
        ax.stairs(values, edges, baseline=bottom, fill=True, color=_LEVEL, alpha=0.75)
        ax.stairs(values, edges, baseline=None, color=_LEVEL_DARK, linewidth=0.8)
    else:
        rms = levels.rms[view.start_hop : view.end_hop]
        # The highest level keeps a short noise visible. An average would hide it.
        _, _, high = lv.pooled_db(rms, group)
        steps = np.minimum(np.arange(high.size + 1) * group, view.hops)
        edges = t0 + steps * levels.hop_seconds
        ax.stairs(_clip(high, bottom, top), edges, baseline=bottom, fill=True,
                  color=_LEVEL, alpha=0.75)

    # Letters drop a line when the one before is too close to read apart.
    last_label_px = [-100.0, -100.0]
    for span in view.labelled_quiet:
        left = max(t0, levels.seconds(span.start_hop))
        right = min(t1, levels.seconds(span.end_hop))
        ax.axvspan(left, right, color=_QUIET, alpha=0.16, linewidth=0)
        x = (left + right) / 2
        x_px = (x - t0) / (t1 - t0) * PLOT_WIDTH_PX
        line = 0 if x_px - last_label_px[0] >= 16 else 1
        last_label_px[line] = x_px
        ax.text(x, top - (0.02 + 0.05 * line) * (top - bottom), span.label,
                ha="center", va="top", fontsize=11, fontweight="bold",
                color=_QUIET_DARK)
    ax.axhline(scale.quiet_db, color=_QUIET_DARK, linewidth=0.8, linestyle="--")
    ax.text(t0, scale.quiet_db, f" quiet below {scale.quiet_db:.1f} ", ha="left",
            va="bottom", fontsize=8, color=_QUIET_DARK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})

    for dip in view.dips or []:
        x = levels.seconds(dip.hop) + levels.hop_seconds / 2
        y = max(dip.db, bottom)
        ax.plot([x], [y - 0.03 * (top - bottom)], marker="^", markersize=6,
                color=_DIP, linestyle="none")
        ax.text(x, y - 0.055 * (top - bottom), dip.label, ha="center", va="top",
                fontsize=8, color=_DIP)

    frames_drawn = levels.frame_rate is not None and (t1 - t0) <= FRAME_MAX_SECONDS
    if frames_drawn:
        rate = levels.frame_rate
        for frame in range(math.ceil(t0 * rate - 1e-9), math.floor(t1 * rate + 1e-9) + 1):
            x = frame / rate
            ax.axvline(x, color="#777777", linewidth=0.6, linestyle=":")
            ax.text(x, bottom + 0.01 * (top - bottom), f"{frame} ", rotation=90,
                    ha="right", va="bottom", fontsize=7, color="#555555")

    words_labelled = _draw_words(lane, view.words, t0, t1, labels=detailed)
    if detailed and len(view.words) <= WORD_LINES_MAX:
        for word in view.words:
            color = _FILLER_EDGE if word.is_filler else _WORD_EDGE
            for x in (word.start, word.end):
                if t0 <= x <= t1:
                    ax.axvline(x, color=color, linewidth=0.6, alpha=0.55)

    step = _tick_step(t1 - t0)
    decimals = 0 if step >= 1 else (1 if step >= 0.1 else 2)
    ticks = np.arange(math.ceil(t0 / step - 1e-9), math.floor(t1 / step + 1e-9) + 1) * step
    ax.set_xticks(ticks, [f"{tick:.{decimals}f}" for tick in ticks])
    minor = step / (2 if str(step).rstrip("0").endswith("2") else 5)
    ax.set_xticks(
        np.arange(math.ceil(t0 / minor - 1e-9), math.floor(t1 / minor + 1e-9) + 1) * minor,
        minor=True,
    )
    ax.set_xlim(t0, t1)
    ax.set_ylim(bottom, top)
    ax.set_yticks(np.arange(bottom, top + 0.1, 10 if top - bottom > 40 else 5))
    ax.grid(True, color="#bbbbbb", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("time in the recording (seconds)")
    ax.set_ylabel("level (dBFS)")

    lane.set_xlim(t0, t1)
    lane.set_ylim(0, LANE_ROWS)
    lane.set_xticks([])
    lane.set_yticks([])
    lane.set_ylabel("words", rotation=0, ha="right", va="center", fontsize=9)

    hop_ms = levels.hop_seconds * 1000
    drawn = f"RMS of each {hop_ms:g} ms"
    if not detailed:
        drawn = f"highest {hop_ms:g} ms level in each {group * hop_ms:g} ms"
    fig.text(PLOT_LEFT_PX / WIDTH_PX, 1 - 12 / HEIGHT_PX,
             f"{Path(levels.source_path).name}    {t0:.3f} to {t1:.3f} s    {drawn}",
             ha="left", va="top", fontsize=10)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI)
    plt.close(fig)
    return ImageNote(
        path=path,
        width_px=WIDTH_PX,
        height_px=HEIGHT_PX,
        plot_width_px=PLOT_WIDTH_PX,
        hops_per_step=group,
        words_labelled=words_labelled,
        frames_drawn=frames_drawn,
    )


def _draw_words(lane, words: list[Word], t0: float, t1: float, labels: bool) -> int:
    """Word boxes in the lane above the plot. Returns how many got a label."""
    from matplotlib.patches import Rectangle

    def px(time: float) -> float:
        return (time - t0) / (t1 - t0) * PLOT_WIDTH_PX

    free = [0.0] * LANE_ROWS
    labelled = 0
    for word in words:
        left = max(word.start, t0)
        right = min(word.end, t1)
        fill, edge = (_FILLER_FILL, _FILLER_EDGE) if word.is_filler else (_WORD_FILL, _WORD_EDGE)
        row, with_label = 0, False
        if labels:
            # Top row first. A word drops a row when the label before it is in the way.
            open_rows = [r for r in range(LANE_ROWS) if free[r] <= px(left)]
            if open_rows:
                row, with_label = open_rows[0], True
            else:
                row = min(range(LANE_ROWS), key=lambda r: free[r])
        height = 1.0 if labels else float(LANE_ROWS)
        y = (LANE_ROWS - 1 - row) if labels else 0.0
        # Without labels the lane is one band: where the transcript has words.
        lane.add_patch(Rectangle((left, y + 0.08 * height), max(right - left, 0.0),
                                 0.84 * height, facecolor=fill if labels else edge,
                                 edgecolor=edge, linewidth=0.7 if labels else 0.0))
        text_end = px(left)
        if with_label:
            lane.text(left, y + 0.5, " " + word.text, ha="left", va="center",
                      fontsize=9, color="#111111", clip_on=True)
            text_end = px(left) + _CHAR_PX * (len(word.text) + 1)
            labelled += 1
        if labels:
            free[row] = max(free[row], px(right), text_end) + 3.0
    return labelled


def _box(bottom_px: int, height_px: int) -> list[float]:
    return [
        PLOT_LEFT_PX / WIDTH_PX,
        bottom_px / HEIGHT_PX,
        PLOT_WIDTH_PX / WIDTH_PX,
        height_px / HEIGHT_PX,
    ]


def _clip(db: np.ndarray, bottom: float, top: float) -> np.ndarray:
    return np.clip(np.where(np.isfinite(db), db, bottom), bottom, top)


def _tick_step(span: float) -> float:
    for step in _TICK_STEPS:
        if span / step <= _MAX_TICKS:
            return step
    return _TICK_STEPS[-1]
