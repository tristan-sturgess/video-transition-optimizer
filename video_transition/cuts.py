"""Score and search for a cut inside one recording.

Cuts fall on a shared frame boundary. `optimize` ranks those boundaries by
the audio level. A quieter edge ranks first. `match` ranks the same
boundaries by the picture and does not read the audio. Its order is a
provisional sum of the four face scores. `evaluate` scores one pair on both.

The score does not decide whether the cut should be used: a poor but feasible
cut is still returned. Motion is not measured. A measurement that could not
be made is listed instead of filled in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

import numpy as np

from video_transition.expression import (
    EXPRESSION,
    EXPRESSION_DESCRIPTION,
    GAZE,
    MOUTH,
    POSE_DESCRIPTION,
    ROTATION_REFERENCE_DEG,
    TRANSLATION_REFERENCE,
    compare_faces,
    score_faces,
)
from video_transition.frames import VISUAL_DESCRIPTION, compare_frames
from video_transition.levels import HOP_SAMPLES, rms_per_hop, to_db
from video_transition.view import measure_scale

FRAME_RATE = 24
SAMPLE_RATE = 44100
SCORING_VERSION = "audio-level-2"
# Cuts this close to the quietest louder edge are one plateau. The rank
# then takes the middle of that plateau instead of its earliest frame.
TIE_DB = 1.0
VISUAL_VERSION = "frame-1"
# Returned cuts are at least this many frames apart, so a flat quiet region
# does not come back as several copies of one cut.
DIVERSITY_FRAMES = 3
# The picture search orders by this rule. The sum is not a score.
ORDER_LABEL = "provisional"
ORDER_RULE = (
    "provisional sum of gaze, mouth, expression, and head; not a score; "
    "lower first; a pair missing any of the four sorts after every pair "
    "that has all four; then the earlier outgoing frame, then the earlier "
    "incoming frame. The whole-frame score is not part of this order."
)
PICTURE_VERSION = "picture-1"
_TIME_EPS = 1e-6
# Half a sample. A time this close to a frame boundary is that frame.
_FRAME_TOLERANCE = 0.5 / SAMPLE_RATE

_VISUAL = "visual_discontinuity"
_EXPRESSION = "expression"
_HEAD = "head_pose"
_MOTION = "motion_discontinuity"
_DETAIL = ("blendshapes", "landmarks")


class CutError(Exception):
    """The request is not usable. No score was invented for it."""


def face_sum(scores: dict) -> float | None:
    """Sum of gaze, mouth, expression, and head.

    Provisional order key for the picture search. Not a score, and not
    meaningful on its own. None when any of the four is missing.
    """
    total = 0.0
    for name in ("gaze", "mouth", "expression", "head"):
        value = scores.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        total += float(value)
    return total


@dataclass(frozen=True)
class Request:
    outgoing_window: tuple[float, float] | None
    incoming_window: tuple[float, float] | None
    required_removal: tuple[float, float] | None
    protected: tuple[tuple[float, float], ...]
    top_k: int
    outgoing_end: float | None = None
    incoming_start: float | None = None
    detail: tuple[str, ...] = ()
    outgoing_frames: tuple[int, ...] | None = None
    incoming_frames: tuple[int, ...] | None = None


@dataclass(frozen=True)
class _Edges:
    """10 ms level just before each frame, and just after it. NaN is unmeasured."""

    before: np.ndarray
    after: np.ndarray


def frame_sample(frame: int) -> int:
    """First audio sample of frame `frame`. Frame 0 is sample 0.

    24 fps does not divide 44.1 kHz. The sample is the nearest one, with a
    tie rounded up: frame 1 starts at sample 1838 (the boundary is 1837.5).
    """
    if frame < 0:
        raise CutError(f"frame {frame} is before the start of the file")
    return (frame * SAMPLE_RATE + FRAME_RATE // 2) // FRAME_RATE


def frame_seconds(frame: int) -> float:
    """Start time of a frame, in seconds. This is frame / 24 exactly."""
    return frame / FRAME_RATE


def nearest_frame(seconds: float) -> int:
    """The frame boundary closest to `seconds`."""
    if not _is_time(seconds) or seconds < 0:
        raise CutError(f"time {seconds} is not a position in the file")
    return int(round(seconds * FRAME_RATE))


def frame_at(seconds: float) -> int | None:
    """The frame that starts at `seconds`, or None if `seconds` is between frames."""
    if not _is_time(seconds) or seconds < -_FRAME_TOLERANCE:
        return None
    frame = int(round(seconds * FRAME_RATE))
    if frame < 0:
        return None
    if abs(seconds - frame_seconds(frame)) > _FRAME_TOLERANCE:
        return None
    return frame


def parse_request(data: object, *, need_cut: bool) -> Request:
    """Read a Milestone 1 request. Fields for later work are refused."""
    if not isinstance(data, dict):
        raise CutError("the request must be a JSON object")
    _reject_later_fields(data)
    constraints = data.get("constraints", {})
    if constraints is None:
        constraints = {}
    if not isinstance(constraints, dict):
        raise CutError("constraints must be an object")
    _reject_later_constraints(constraints)

    outgoing = _window(data.get("outgoing_window_s"), "outgoing_window_s")
    incoming = _window(data.get("incoming_window_s"), "incoming_window_s")
    if not need_cut and (outgoing is None or incoming is None):
        raise CutError("optimize needs outgoing_window_s and incoming_window_s")

    removal = _window(constraints.get("required_removal_s"), "required_removal_s")
    protected_raw = constraints.get("protected_speech_s", [])
    if protected_raw is None:
        protected_raw = []
    if not isinstance(protected_raw, list):
        raise CutError("protected_speech_s must be a list of time ranges")
    protected = tuple(
        _window(item, "protected_speech_s")  # type: ignore[misc]
        for item in protected_raw
    )
    if any(item is None for item in protected):
        raise CutError("protected_speech_s has a range that is missing")

    cut_out = _optional_time(data.get("outgoing_end_s"), "outgoing_end_s")
    cut_in = _optional_time(data.get("incoming_start_s"), "incoming_start_s")
    if need_cut and (cut_out is None or cut_in is None):
        raise CutError("evaluate needs outgoing_end_s and incoming_start_s")

    top_k = data.get("top_k", 5)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
        raise CutError("top_k must be a whole number from 1 to 50")

    return Request(
        outgoing_window=outgoing,
        incoming_window=incoming,
        required_removal=removal,
        protected=protected,  # type: ignore[arg-type]
        top_k=top_k,
        outgoing_end=cut_out,
        incoming_start=cut_in,
        detail=_detail(data.get("detail")),
        outgoing_frames=_frame_list(data.get("outgoing_frames"), "outgoing_frames"),
        incoming_frames=_frame_list(data.get("incoming_frames"), "incoming_frames"),
    )


def optimize(samples: np.ndarray, duration_s: float, request: Request, source: dict) -> dict:
    """Search the windows and return the quietest diverse cuts.

    Frame lists on the request are ignored. The picture search is what reads them.
    """
    edges, scale, limit, notes = _prepare(samples, duration_s)
    pairs, reason, counted = _feasible_pairs(request, limit, notes)
    if reason is not None:
        payload = _payload(source, request, scale, None, [], reason, counted, notes, "brute_force")
    else:
        ranked = _order_pairs(pairs, edges)
        chosen = _diverse(ranked, request.top_k)
        best, alternatives = _pack(chosen, edges, scale)
        payload = _payload(
            source, request, scale, best, alternatives, None, counted, notes, "brute_force"
        )
    payload["considered"] = _considered(pairs, edges)
    payload["parameters"]["considered_edge"] = (
        "10 ms RMS before each outgoing frame and after each incoming frame in considered"
    )
    return payload


def apply_visual(payload: dict, frames: np.ndarray, origin: int = 0) -> dict:
    """Add whole-frame measurements to each returned cut.

    `frames[i]` is file frame `origin + i`, uint8 RGB at 160x90. The audio
    order is left as it is. A cut whose frame is missing keeps a null visual
    score and says so.
    """
    candidates = [payload.get("best"), *payload.get("alternatives", [])]
    measured = False
    for candidate in candidates:
        if candidate is None:
            continue
        if _fill_visual(candidate, frames, origin):
            measured = True
    if measured:
        payload["scoring_version"] = f"{SCORING_VERSION}+{VISUAL_VERSION}"
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _VISUAL]
        payload["parameters"]["visual"] = VISUAL_DESCRIPTION
        payload["parameters"]["visual_rank"] = "not used; the audio order is unchanged"
    return payload


def apply_expression(
    payload: dict,
    frames: np.ndarray,
    origin: int = 0,
    detail: tuple[str, ...] = (),
    compare=None,
) -> dict:
    """Add blendshape scores and head pose. Does not reorder the audio ranking.

    `frames[i]` is file frame `origin + i`, uint8 RGB at 320x180. `detail`
    names the extra measurements to keep: `blendshapes` and `landmarks`.
    A cut with no face on either side keeps null scores and says which side.
    """
    measure = compare or compare_faces
    candidates = [payload.get("best"), *payload.get("alternatives", [])]
    expression_measured = False
    pose_measured = False
    for candidate in candidates:
        if candidate is None:
            continue
        expression_ok, pose_ok = _fill_expression(candidate, frames, origin, detail, measure)
        expression_measured = expression_measured or expression_ok
        pose_measured = pose_measured or pose_ok
    if expression_measured:
        _append_version(payload, "expression-1")
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _EXPRESSION]
        payload["parameters"]["expression"] = EXPRESSION_DESCRIPTION
        payload["parameters"]["expression_rank"] = "not used; the audio order is unchanged"
        payload["parameters"]["expression_weights"] = "1 for every coefficient"
        payload["parameters"]["gaze_coefficients"] = list(GAZE)
        payload["parameters"]["mouth_coefficients"] = list(MOUTH)
        payload["parameters"]["expression_coefficients"] = list(EXPRESSION)
    if pose_measured:
        _append_version(payload, "pose-1")
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _HEAD]
        payload["parameters"]["head"] = POSE_DESCRIPTION
        payload["parameters"]["head_rank"] = "not used; the audio order is unchanged"
        payload["parameters"]["rotation_reference_deg"] = ROTATION_REFERENCE_DEG
        payload["parameters"]["translation_reference"] = TRANSLATION_REFERENCE
    return payload


def evaluate(samples: np.ndarray, duration_s: float, request: Request, source: dict) -> dict:
    """Score one cut. A cut that breaks a hard constraint is not given a score."""
    edges, scale, limit, notes = _prepare(samples, duration_s)
    out_frame = _require_frame(request.outgoing_end, "outgoing_end_s")
    in_frame = _require_frame(request.incoming_start, "incoming_start_s")
    reason = _cut_violation(out_frame, in_frame, request, limit)
    if reason is not None:
        return _payload(source, request, scale, None, [], reason, 0, notes, "exact")
    best, _ = _pack([(out_frame, in_frame)], edges, scale)
    return _payload(source, request, scale, best, [], None, 1, notes, "exact")


def frame_limit(duration_s: float) -> int:
    """Last frame index the duration can contain.

    This is the time-based end `optimize` uses. The audio-sample end can be
    one frame earlier at the very end of a file. Windows in the middle of a
    recording are not affected.
    """
    if not _is_time(duration_s) or duration_s < 0:
        raise CutError(f"duration {duration_s} is not a length of the file")
    return math.floor((duration_s + 1e-3) * FRAME_RATE)


def frames_needed(request: Request, duration_s: float) -> int | None:
    """Highest picture frame the picture search has to read.

    None when the constraints and frame lists leave no pair. Frame `f` of
    the file is what a decoder returns for index `f`.
    """
    pairs, reason, _, _ = _search_pairs(request, frame_limit(duration_s))
    if reason is not None or not pairs:
        return None
    needed = [in_frame for _, in_frame in pairs]
    needed.extend(out_frame - 1 for out_frame, _ in pairs if out_frame > 0)
    return max(needed)


def match(
    request: Request,
    source: dict,
    duration_s: float,
    visual_frames: np.ndarray | None = None,
    face_frames: np.ndarray | None = None,
    *,
    compare_face=None,
    limit: int | None = None,
) -> dict:
    """Search the windows and return the closest-looking diverse cuts.

    Does not read the audio. `visual_frames[i]` is file frame `i` at 160x90.
    `face_frames[i]` is file frame `i` at 320x180. Each face frame is read
    once. The order is `face_sum`, which is provisional and is not stored
    as a score. A pair with no face keeps null scores and is still returned.
    """
    if limit is None:
        limit = frame_limit(duration_s)
    pairs, reason, counted, notes = _search_pairs(request, limit)
    if reason is not None:
        return _picture_payload(source, request, None, [], reason, counted, notes, 0)
    reader = None
    if face_frames is not None and compare_face is None:
        reader = _face_reader(face_frames)
    scored = [
        (
            pair,
            _score_picture(
                pair, visual_frames, face_frames, request.detail, compare_face, reader
            ),
        )
        for pair in pairs
    ]
    scored.sort(key=_picture_key)
    chosen = _diverse([pair for pair, _ in scored], request.top_k)
    by_pair = {pair: candidate for pair, candidate in scored}
    packed = [by_pair[pair] for pair in chosen]
    best, alternatives = (packed[0], packed[1:]) if packed else (None, [])
    picture_frames = _picture_frame_count(pairs)
    payload = _picture_payload(
        source, request, best, alternatives, None, counted, notes, picture_frames
    )
    _mark_picture_measurements(payload)
    if packed and not any(face_sum(item["scores"]) is not None for item in packed):
        payload["analysis"]["notes"].append(
            "no face score was measured, so this order is the earlier frame"
        )
    return payload


def _prepare(samples: np.ndarray, duration_s: float):
    if samples.ndim != 1 or samples.size < HOP_SAMPLES:
        raise CutError(
            f"the audio is {samples.size} samples, fewer than one {HOP_SAMPLES}-sample level"
        )
    if np.dtype(samples.dtype).itemsize != 2 or not np.issubdtype(samples.dtype, np.integer):
        raise CutError(f"audio samples must be 16-bit, got {samples.dtype}")
    rms = rms_per_hop(np.asarray(samples), HOP_SAMPLES)
    scale = measure_scale(to_db(rms), None)
    limit = _last_frame(int(samples.size), duration_s)
    edges = _measure_edges(np.asarray(samples, dtype=np.int16), limit)
    return edges, scale, limit, []


def _measure_edges(samples: np.ndarray, limit: int) -> _Edges:
    count = limit + 1
    before = np.full(count, np.nan)
    after = np.full(count, np.nan)
    hop = HOP_SAMPLES
    scaled = samples.astype(np.float64) / 32768.0
    energy = np.cumsum(scaled * scaled)
    total = int(samples.size)

    def rms_between(start: int, end: int) -> float:
        if start < 0 or end > total or end - start != hop:
            return math.nan
        previous = 0.0 if start == 0 else float(energy[start - 1])
        mean = (float(energy[end - 1]) - previous) / hop
        if mean <= 0.0:
            return -math.inf
        return 20.0 * math.log10(math.sqrt(mean))

    for frame in range(count):
        sample = frame_sample(frame)
        before[frame] = rms_between(sample - hop, sample)
        after[frame] = rms_between(sample, sample + hop)
    return _Edges(before, after)


def _last_frame(sample_count: int, duration_s: float) -> int:
    by_audio = (sample_count * FRAME_RATE - FRAME_RATE // 2) // SAMPLE_RATE
    by_time = math.floor((duration_s + 1e-3) * FRAME_RATE)
    return min(by_audio, max(by_time, 0))


def _feasible_pairs(
    request: Request, limit: int, notes: list[str]
) -> tuple[list[tuple[int, int]], str | None, int]:
    assert request.outgoing_window is not None and request.incoming_window is not None
    out_frames, out_note = _window_frames(request.outgoing_window, limit, "outgoing")
    in_frames, in_note = _window_frames(request.incoming_window, limit, "incoming")
    notes.extend(note for note in (out_note, in_note) if note)
    if not out_frames:
        return [], _outside("outgoing", request.outgoing_window, limit), 0
    if not in_frames:
        return [], _outside("incoming", request.incoming_window, limit), 0

    removal = request.required_removal
    if removal is not None:
        out_frames = [frame for frame in out_frames if frame_seconds(frame) <= removal[0] + _TIME_EPS]
        if not out_frames:
            return [], (
                "the outgoing window starts after the required removal, "
                "so every cut would keep part of it"
            ), 0
        in_frames = [frame for frame in in_frames if frame_seconds(frame) >= removal[1] - _TIME_EPS]
        if not in_frames:
            return [], (
                "the incoming window ends before the required removal, "
                "so every cut would keep part of it"
            ), 0

    pairs: list[tuple[int, int]] = []
    blocked = 0
    for out_frame in out_frames:
        out_s = frame_seconds(out_frame)
        for in_frame in in_frames:
            if in_frame <= out_frame:
                continue
            if _hits_protected(out_s, frame_seconds(in_frame), request.protected):
                blocked += 1
                continue
            pairs.append((out_frame, in_frame))
    if not pairs:
        if blocked:
            return [], "every candidate cuts into protected speech", 0
        return [], "no candidate removes time inside the windows", 0
    return pairs, None, len(pairs)


def _search_pairs(
    request: Request, limit: int
) -> tuple[list[tuple[int, int]], str | None, int, list[str]]:
    """Feasible pairs after the hard constraints and any frame lists.

    The lists can only remove frames. A listed frame the constraints reject
    stays rejected.
    """
    notes: list[str] = []
    pairs, reason, _counted = _feasible_pairs(request, limit, notes)
    if reason is not None:
        return [], reason, 0, notes
    kept, dropped_notes = _restrict_pairs(pairs, request)
    notes.extend(dropped_notes)
    if not kept:
        return [], "no candidate remains inside the given frame lists", 0, notes
    return kept, None, len(kept), notes


def _restrict_pairs(
    pairs: list[tuple[int, int]], request: Request
) -> tuple[list[tuple[int, int]], list[str]]:
    notes: list[str] = []
    if request.outgoing_frames is None and request.incoming_frames is None:
        return pairs, notes
    kept = pairs
    if request.outgoing_frames is not None:
        allowed = set(request.outgoing_frames)
        notes.extend(_outside_list(request.outgoing_frames, {pair[0] for pair in pairs}, "outgoing"))
        kept = [pair for pair in kept if pair[0] in allowed]
    if request.incoming_frames is not None:
        allowed = set(request.incoming_frames)
        notes.extend(_outside_list(request.incoming_frames, {pair[1] for pair in pairs}, "incoming"))
        kept = [pair for pair in kept if pair[1] in allowed]
    return kept, notes


def _outside_list(listed: tuple[int, ...], feasible: set[int], side: str) -> list[str]:
    count = sum(1 for frame in listed if frame not in feasible)
    if count == 0:
        return []
    if count == 1:
        return [f"1 {side} frame is not among the frames the constraints allow"]
    return [f"{count} {side} frames are not among the frames the constraints allow"]


def _cut_violation(out_frame: int, in_frame: int, request: Request, limit: int) -> str | None:
    if out_frame > limit or in_frame > limit:
        return "the cut is past the end of the file"
    if in_frame <= out_frame:
        return "the incoming cut is not after the outgoing cut, so nothing would be removed"
    out_s = frame_seconds(out_frame)
    in_s = frame_seconds(in_frame)
    if request.outgoing_window is not None and not _inside(out_s, request.outgoing_window):
        return "the outgoing cut is outside the outgoing window"
    if request.incoming_window is not None and not _inside(in_s, request.incoming_window):
        return "the incoming cut is outside the incoming window"
    removal = request.required_removal
    if removal is not None and (out_s > removal[0] + _TIME_EPS or in_s < removal[1] - _TIME_EPS):
        return "the cut leaves part of the required removal in"
    if _hits_protected(out_s, in_s, request.protected):
        return "the cut cuts into protected speech"
    return None


def _window_frames(window: tuple[float, float], limit: int, name: str) -> tuple[list[int], str | None]:
    first = math.ceil((window[0] - _TIME_EPS) * FRAME_RATE)
    last = math.floor((window[1] + _TIME_EPS) * FRAME_RATE)
    if first < 0:
        first = 0
    note = None
    if last > limit:
        note = f"the {name} window runs past the end of the file; those frames were left out"
        last = limit
    if last < first:
        return [], note
    return list(range(first, last + 1)), note


def _outside(name: str, window: tuple[float, float], limit: int) -> str:
    if window[1] < 0 or window[0] > frame_seconds(limit):
        return f"the {name} window is outside the file"
    return f"no frame boundary falls in the {name} window"


def _hits_protected(out_s: float, in_s: float, protected: tuple[tuple[float, float], ...]) -> bool:
    """True when the removed interval [out_s, in_s) overlaps a protected range.

    Touching at the boundary does not count: a cut exactly at the end of a
    protected word keeps that word.
    """
    for start, end in protected:
        if start < in_s - _TIME_EPS and end > out_s + _TIME_EPS:
            return True
    return False


def _inside(seconds: float, window: tuple[float, float]) -> bool:
    return window[0] - _TIME_EPS <= seconds <= window[1] + _TIME_EPS


def _edge_level(pair: tuple[int, int], edges: _Edges) -> tuple[float, float] | None:
    """Louder edge and the step between the two edges. None when either is missing."""
    out_db = float(edges.before[pair[0]])
    in_db = float(edges.after[pair[1]])
    if math.isnan(out_db) or math.isnan(in_db):
        return None
    louder = max(out_db, in_db)
    if math.isinf(out_db) and math.isinf(in_db):
        step = 0.0
    elif math.isinf(out_db) or math.isinf(in_db):
        step = math.inf
    else:
        step = abs(out_db - in_db)
    return louder, step


def _near_quiet(level: float, best: float) -> bool:
    """True when `level` is on the same plateau as the quietest louder edge."""
    if math.isinf(best) and best < 0:
        return math.isinf(level) and level < 0
    return level <= best + TIE_DB


def _order_pairs(pairs: list[tuple[int, int]], edges: _Edges) -> list[tuple[int, int]]:
    """Quietest louder edge first. A 1 dB plateau is ordered from its middle.

    The middle is the center of the outgoing frames on that plateau and the
    center of the incoming frames. The pair closest to those two centers wins.
    A smaller step, then the earlier frame, settles whatever is left. A cut
    more than 1 dB louder stays behind the whole plateau.
    """
    measured = []
    for pair in pairs:
        level = _edge_level(pair, edges)
        if level is not None:
            measured.append((pair, level[0]))
    if not measured:
        return list(pairs)
    best = min(level for _, level in measured)
    plateau = [pair for pair, level in measured if _near_quiet(level, best)]
    outs = sorted({pair[0] for pair in plateau})
    ins = sorted({pair[1] for pair in plateau})
    mid_out = (outs[0] + outs[-1]) / 2
    mid_in = (ins[0] + ins[-1]) / 2

    def key(pair: tuple[int, int]) -> tuple:
        level = _edge_level(pair, edges)
        if level is None:
            return (2, math.inf, 0.0, math.inf, pair[0], pair[1])
        louder, step = level
        if _near_quiet(louder, best):
            out_dist = abs(pair[0] - mid_out)
            in_dist = abs(pair[1] - mid_in)
            return (0, out_dist + in_dist, max(out_dist, in_dist), step, pair[0], pair[1])
        return (1, louder, 0.0, step, pair[0], pair[1])

    return sorted(pairs, key=key)


def _diverse(ranked: list[tuple[int, int]], top_k: int) -> list[tuple[int, int]]:
    chosen: list[tuple[int, int]] = []
    for pair in ranked:
        if all(_apart(pair, earlier) for earlier in chosen):
            chosen.append(pair)
        if len(chosen) == top_k:
            break
    return chosen


def _apart(one: tuple[int, int], other: tuple[int, int]) -> bool:
    return max(abs(one[0] - other[0]), abs(one[1] - other[1])) >= DIVERSITY_FRAMES


def _pack(pairs: list[tuple[int, int]], edges: _Edges, scale) -> tuple[dict | None, list[dict]]:
    packed = [_candidate(out_frame, in_frame, edges, scale) for out_frame, in_frame in pairs]
    if not packed:
        return None, []
    return packed[0], packed[1:]


def _candidate(out_frame: int, in_frame: int, edges: _Edges, scale) -> dict:
    out_db = float(edges.before[out_frame])
    in_db = float(edges.after[in_frame])
    notes: list[str] = []
    unmeasured: list[str] = []
    out_value = _db_value(out_db, "outgoing", notes, unmeasured)
    in_value = _db_value(in_db, "incoming", notes, unmeasured)
    if unmeasured:
        louder_value = None
        step_value = None
        score = None
    else:
        louder = max(out_db, in_db)
        louder_value = _finite_db(louder)
        step_value = None if not math.isfinite(out_db) or not math.isfinite(in_db) else round(abs(out_db - in_db), 2)
        score = _audio_score(louder, scale.low_db, scale.high_db)
        quiet = scale.quiet_db
        if louder_value is not None and louder > quiet:
            notes.append(
                f"louder edge is above the recording's quiet level ({quiet:.1f} dBFS)"
            )
    return {
        "outgoing_end_s": round(frame_seconds(out_frame), 6),
        "incoming_start_s": round(frame_seconds(in_frame), 6),
        "outgoing_frame": out_frame,
        "incoming_frame": in_frame,
        "outgoing_sample": frame_sample(out_frame),
        "incoming_sample": frame_sample(in_frame),
        "removed_duration_s": round(frame_seconds(in_frame - out_frame), 6),
        "scores": {"audio": score},
        "measurements": {
            "outgoing_edge_db": out_value,
            "incoming_edge_db": in_value,
            "louder_edge_db": louder_value if not unmeasured else None,
            "level_step_db": step_value,
        },
        "warnings": notes,
        "unmeasured": unmeasured,
    }


def _fill_visual(candidate: dict, frames: np.ndarray, origin: int) -> bool:
    """True when both frames were present and scored."""
    out_frame = candidate["outgoing_frame"]
    in_frame = candidate["incoming_frame"]
    picture_out = out_frame - 1
    candidate["outgoing_picture_frame"] = picture_out if picture_out >= 0 else None
    candidate["incoming_picture_frame"] = in_frame
    outgoing = _frame_at(frames, origin, picture_out)
    incoming = _frame_at(frames, origin, in_frame)
    if outgoing is None or incoming is None:
        candidate["scores"]["visual"] = None
        candidate["measurements"]["mean_abs_diff"] = None
        candidate["measurements"]["ssim"] = None
        candidate["unmeasured"].append("visual")
        return False
    stats = compare_frames(outgoing, incoming)
    candidate["scores"]["visual"] = stats["visual"]
    candidate["measurements"]["mean_abs_diff"] = stats["mean_abs_diff"]
    candidate["measurements"]["ssim"] = stats["ssim"]
    return True


def _append_version(payload: dict, token: str) -> None:
    parts = payload["scoring_version"].split("+")
    if token not in parts:
        payload["scoring_version"] = payload["scoring_version"] + "+" + token


def _fill_expression(
    candidate: dict, frames: np.ndarray, origin: int, detail: tuple[str, ...], compare
) -> tuple[bool, bool]:
    """Whether the blendshapes and the head pose could be scored."""
    out_frame = candidate["outgoing_frame"]
    in_frame = candidate["incoming_frame"]
    picture_out = out_frame - 1
    candidate["outgoing_picture_frame"] = picture_out if picture_out >= 0 else None
    candidate["incoming_picture_frame"] = in_frame
    outgoing = _frame_at(frames, origin, picture_out)
    incoming = _frame_at(frames, origin, in_frame)
    _blank_expression(candidate["scores"], candidate["measurements"])
    if outgoing is None or incoming is None:
        candidate["unmeasured"].append("expression")
        candidate["unmeasured"].append("head_pose")
        return False, False
    return _write_face(candidate, compare(outgoing, incoming, detail))


def _write_face(candidate: dict, stats: dict) -> tuple[bool, bool]:
    """Copy one face comparison onto a candidate. Same fields `evaluate` writes."""
    scores = candidate["scores"]
    measurements = candidate["measurements"]
    for key in ("gaze", "mouth", "expression", "head"):
        scores[key] = stats[key]
    measurements["rotation_delta_deg"] = stats["rotation_delta_deg"]
    measurements["translation_delta"] = stats["translation_delta"]
    measurements["outgoing_landmark_box"] = stats["outgoing_landmark_box"]
    measurements["incoming_landmark_box"] = stats["incoming_landmark_box"]
    if stats.get("blendshapes") is not None:
        measurements["blendshapes"] = stats["blendshapes"]
    if stats.get("landmarks") is not None:
        measurements["landmarks"] = stats["landmarks"]
    expression_ok = any(stats[key] is not None for key in ("gaze", "mouth", "expression"))
    pose_ok = stats["head"] is not None
    if stats["missing"]:
        sides = ",".join(stats["missing"])
        candidate["unmeasured"].append(f"expression:{sides}")
        candidate["unmeasured"].append(f"head_pose:{sides}")
    else:
        if stats["missing_coefficients"]:
            candidate["unmeasured"].append(
                "expression:" + ",".join(stats["missing_coefficients"])
            )
        if stats["missing_pose"]:
            candidate["unmeasured"].append("head_pose")
    return expression_ok, pose_ok


def _score_picture(
    pair: tuple[int, int],
    visual_frames: np.ndarray | None,
    face_frames: np.ndarray | None,
    detail: tuple[str, ...],
    compare_face,
    reader,
) -> dict:
    candidate = _picture_shell(pair[0], pair[1])
    if visual_frames is None:
        _blank_visual(candidate)
    else:
        _fill_visual(candidate, visual_frames, 0)
    _blank_expression(candidate["scores"], candidate["measurements"])
    _fill_picture_face(candidate, face_frames, detail, compare_face, reader)
    return candidate


def _picture_shell(out_frame: int, in_frame: int) -> dict:
    return {
        "outgoing_end_s": round(frame_seconds(out_frame), 6),
        "incoming_start_s": round(frame_seconds(in_frame), 6),
        "outgoing_frame": out_frame,
        "incoming_frame": in_frame,
        "outgoing_sample": frame_sample(out_frame),
        "incoming_sample": frame_sample(in_frame),
        "removed_duration_s": round(frame_seconds(in_frame - out_frame), 6),
        "scores": {},
        "measurements": {},
        "warnings": [],
        "unmeasured": [],
    }


def _blank_visual(candidate: dict) -> None:
    picture_out = candidate["outgoing_frame"] - 1
    candidate["outgoing_picture_frame"] = picture_out if picture_out >= 0 else None
    candidate["incoming_picture_frame"] = candidate["incoming_frame"]
    candidate["scores"]["visual"] = None
    candidate["measurements"]["mean_abs_diff"] = None
    candidate["measurements"]["ssim"] = None
    candidate["unmeasured"].append("visual")


def _fill_picture_face(candidate, face_frames, detail: tuple[str, ...], compare_face, reader) -> None:
    picture_out = candidate["outgoing_picture_frame"]
    incoming_frame = candidate["incoming_frame"]
    outgoing = None
    incoming = None
    if face_frames is not None:
        if picture_out is not None:
            outgoing = _frame_at(face_frames, 0, picture_out)
        incoming = _frame_at(face_frames, 0, incoming_frame)
    if outgoing is None or incoming is None:
        candidate["unmeasured"].append("expression")
        candidate["unmeasured"].append("head_pose")
        return
    if compare_face is not None:
        stats = compare_face(outgoing, incoming, detail)
    else:
        stats = score_faces(reader(picture_out), reader(incoming_frame), detail)
    _write_face(candidate, stats)


def _face_reader(face_frames: np.ndarray):
    """Read each face frame once. The closure does not outlive this search."""
    from video_transition.expression import _check_frame, _read_face

    stored: dict[int, dict | None] = {}

    def read(frame: int) -> dict | None:
        if frame not in stored:
            image = _frame_at(face_frames, 0, frame)
            if image is None:
                stored[frame] = None
            else:
                _check_frame(image)
                stored[frame] = _read_face(image)
        return stored[frame]

    return read


def _picture_key(item: tuple[tuple[int, int], dict]) -> tuple:
    pair, candidate = item
    total = face_sum(candidate["scores"])
    if total is None:
        return (1, 0.0, pair[0], pair[1])
    return (0, total, pair[0], pair[1])


def _picture_frame_count(pairs: list[tuple[int, int]]) -> int:
    needed = {in_frame for _, in_frame in pairs}
    needed.update(out_frame - 1 for out_frame, _ in pairs if out_frame > 0)
    return len(needed)


def _picture_payload(source, request, best, alternatives, reason, counted, notes, picture_frames) -> dict:
    unmeasured = ["audio", _VISUAL, _EXPRESSION, _HEAD, _MOTION]
    version = _tool_version(unmeasured)
    return {
        "tool": "video-transition",
        "tool_version": version,
        "scoring_version": PICTURE_VERSION,
        "timebase": "source_seconds",
        "score_scale": "provisional_0_to_1_lower_is_better",
        "confidence": "uncalibrated",
        "order": ORDER_LABEL,
        "source": source,
        "parameters": {
            "outgoing_window_s": _as_list(request.outgoing_window),
            "incoming_window_s": _as_list(request.incoming_window),
            "required_removal_s": _as_list(request.required_removal),
            "protected_speech_s": [list(item) for item in request.protected],
            "top_k": request.top_k,
            "detail": list(request.detail),
            "outgoing_frames": None if request.outgoing_frames is None else list(request.outgoing_frames),
            "incoming_frames": None if request.incoming_frames is None else list(request.incoming_frames),
            "audio": "not read",
            "rank": ORDER_RULE,
            "diversity_frames": DIVERSITY_FRAMES,
        },
        "best": best,
        "alternatives": alternatives,
        "infeasible": reason,
        "unmeasured": unmeasured,
        "analysis": {
            "mode": "brute_force",
            "feasible_pairs": counted,
            "returned": (0 if best is None else 1 + len(alternatives)),
            "picture_frames": picture_frames,
            "notes": notes,
        },
    }


def _mark_picture_measurements(payload: dict) -> None:
    """Record which picture measurements were actually made. Does not reorder."""
    candidates = [payload.get("best"), *payload.get("alternatives", [])]
    visual = False
    expression = False
    pose = False
    for candidate in candidates:
        if candidate is None:
            continue
        if candidate["scores"].get("visual") is not None:
            visual = True
        if any(candidate["scores"].get(name) is not None for name in ("gaze", "mouth", "expression")):
            expression = True
        if candidate["scores"].get("head") is not None:
            pose = True
    if visual:
        payload["scoring_version"] += "+frame-1"
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _VISUAL]
        payload["parameters"]["visual"] = _without_rank_note(VISUAL_DESCRIPTION)
    if expression:
        payload["scoring_version"] += "+expression-1"
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _EXPRESSION]
        payload["parameters"]["expression"] = _without_rank_note(EXPRESSION_DESCRIPTION)
        payload["parameters"]["expression_weights"] = "1 for every coefficient"
        payload["parameters"]["gaze_coefficients"] = list(GAZE)
        payload["parameters"]["mouth_coefficients"] = list(MOUTH)
        payload["parameters"]["expression_coefficients"] = list(EXPRESSION)
    if pose:
        payload["scoring_version"] += "+pose-1"
        payload["unmeasured"] = [item for item in payload["unmeasured"] if item != _HEAD]
        payload["parameters"]["head"] = _without_rank_note(POSE_DESCRIPTION)
        payload["parameters"]["rotation_reference_deg"] = ROTATION_REFERENCE_DEG
        payload["parameters"]["translation_reference"] = TRANSLATION_REFERENCE


def _without_rank_note(text: str) -> str:
    return text.replace("; not used for rank", "")


def _considered(pairs: list[tuple[int, int]], edges: _Edges) -> dict:
    """Every frame that appears in a feasible pair, with its edge level."""
    outgoing = sorted({out_frame for out_frame, _ in pairs})
    incoming = sorted({in_frame for _, in_frame in pairs})
    return {
        "outgoing": [_level_entry(frame, float(edges.before[frame])) for frame in outgoing],
        "incoming": [_level_entry(frame, float(edges.after[frame])) for frame in incoming],
    }


def _level_entry(frame: int, db: float) -> dict:
    entry: dict = {
        "frame": frame,
        "time_s": round(frame_seconds(frame), 6),
        "edge_db": None,
    }
    if math.isnan(db):
        entry["unmeasured"] = True
    elif math.isinf(db) and db < 0:
        entry["silence"] = True
    else:
        entry["edge_db"] = round(db, 2)
    return entry


def _blank_expression(scores: dict, measurements: dict) -> None:
    for key in ("gaze", "mouth", "expression", "head"):
        scores[key] = None
    measurements["rotation_delta_deg"] = None
    measurements["translation_delta"] = None
    measurements["outgoing_landmark_box"] = None
    measurements["incoming_landmark_box"] = None


def _frame_at(frames: np.ndarray, origin: int, frame: int) -> np.ndarray | None:
    if frame < origin:
        return None
    index = frame - origin
    if index >= len(frames):
        return None
    return frames[index]


def _db_value(db: float, side: str, notes: list[str], unmeasured: list[str]) -> float | None:
    if math.isnan(db):
        unmeasured.append(f"{side}_edge_db")
        return None
    if math.isinf(db):
        notes.append(f"{side} edge is digital silence")
        return None
    return round(db, 2)


def _finite_db(db: float) -> float | None:
    if math.isnan(db) or math.isinf(db):
        return None
    return round(db, 2)


def _audio_score(louder_db: float, low_db: float, high_db: float) -> float | None:
    """Map the louder edge onto 0..1. Quieter is lower. Not a probability."""
    if math.isinf(louder_db) and louder_db < 0:
        return 0.0
    span = high_db - low_db
    if span <= 0:
        return None
    scaled = (louder_db - low_db) / span
    return round(min(1.0, max(0.0, scaled)), 4)


def _payload(source, request, scale, best, alternatives, reason, counted, notes, mode) -> dict:
    unmeasured = [_VISUAL, _EXPRESSION, _HEAD, _MOTION]
    version = _tool_version(unmeasured)
    if scale.high_db <= scale.low_db:
        unmeasured.append("audio score could not be normalized")
    return {
        "tool": "video-transition",
        "tool_version": version,
        "scoring_version": SCORING_VERSION,
        "timebase": "source_seconds",
        "score_scale": "provisional_0_to_1_lower_is_better",
        "confidence": "uncalibrated",
        "source": source,
        "parameters": {
            "outgoing_window_s": _as_list(request.outgoing_window),
            "incoming_window_s": _as_list(request.incoming_window),
            "required_removal_s": _as_list(request.required_removal),
            "protected_speech_s": [list(item) for item in request.protected],
            "top_k": request.top_k,
            "detail": list(request.detail),
            "edge": "10 ms RMS immediately outside the cut",
            "rank": (
                "quieter louder-edge first; within 1 dB of the quietest, the middle "
                "of that near-quiet run; then smaller level step; then earlier frame"
            ),
            "tie_db": TIE_DB,
            "diversity_frames": DIVERSITY_FRAMES,
            "audio_score": (
                "louder edge scaled from the recording's 10th percentile level "
                "to its 90th; 0 is the quiet end"
            ),
        },
        "recording_levels": {
            "low_db": round(float(scale.low_db), 2),
            "high_db": round(float(scale.high_db), 2),
            "quiet_db": round(float(scale.quiet_db), 2),
        },
        "best": best,
        "alternatives": alternatives,
        "infeasible": reason,
        "unmeasured": unmeasured,
        "analysis": {
            "mode": mode,
            "feasible_pairs": counted,
            "returned": (0 if best is None else 1 + len(alternatives)),
            "notes": notes,
        },
    }


def _as_list(window: tuple[float, float] | None) -> list[float] | None:
    if window is None:
        return None
    return [window[0], window[1]]


def _tool_version(unmeasured: list[str]) -> str | None:
    try:
        return package_version("video-transition")
    except PackageNotFoundError:
        unmeasured.append("tool version could not be read")
        return None


def _require_frame(seconds: float | None, name: str) -> int:
    assert seconds is not None
    frame = frame_at(seconds)
    if frame is None:
        nearest = int(round(max(0.0, seconds) * FRAME_RATE))
        raise CutError(
            f"{name} {seconds} is not a frame boundary. "
            f"The nearest is frame {nearest} at {frame_seconds(nearest):.6f} s."
        )
    return frame


def _frame_list(value: object, name: str) -> tuple[int, ...] | None:
    """Frame numbers, or objects with a `frame` field. Other fields are ignored.

    `None` means no list. An empty list means no frame on that side is searched.
    Duplicates are kept once, in the order they appear.
    """
    if value is None:
        return None
    if not isinstance(value, list):
        raise CutError(f"{name} must be a list of frames")
    frames: list[int] = []
    seen: set[int] = set()
    for item in value:
        frame = _frame_number(item, name)
        if frame not in seen:
            seen.add(frame)
            frames.append(frame)
    return tuple(frames)


def _frame_number(item: object, name: str) -> int:
    raw = item
    if isinstance(item, dict):
        if "frame" not in item:
            raise CutError(f"{name} has an entry with no frame")
        raw = item["frame"]
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise CutError(f"{name} has a frame that is not a whole number starting at 0")
    return raw


def _detail(value: object) -> tuple[str, ...]:
    """`blendshapes` and `landmarks` are optional extras on the result."""
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CutError("detail must be a list of blendshapes and landmarks")
    unknown = [item for item in value if item not in _DETAIL]
    if unknown:
        raise CutError(f"detail has {unknown[0]!r}; use blendshapes or landmarks")
    seen: list[str] = []
    for item in value:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


def _reject_later_fields(data: dict) -> None:
    source_b = data.get("source_b")
    source = data.get("source")
    if source_b is not None and source is not None and str(source_b) != str(source):
        raise CutError(
            "Milestone 1 only removes a range inside one file. source and source_b differ."
        )
    quality = data.get("quality")
    if quality is not None and quality not in ("fast", "thorough"):
        raise CutError(f"quality {quality!r} is not supported")


def _reject_later_constraints(constraints: dict) -> None:
    if constraints.get("allow_split_audio_video"):
        raise CutError("split audio and video cuts are not in Milestone 1")
    if constraints.get("allow_short_audio_crossfade"):
        raise CutError("audio crossfades are not in Milestone 1")
    kind = constraints.get("transition_type", "continuity")
    if kind != "continuity":
        raise CutError(f"transition type {kind!r} is not in Milestone 1; only continuity is")


def _window(value: object, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CutError(f"{name} must be [start, end] in seconds")
    start = _number(value[0], name)
    end = _number(value[1], name)
    if end <= start:
        raise CutError(f"{name} ends at {end} s, which is not after its start {start} s")
    if start < 0:
        raise CutError(f"{name} starts at {start} s, before the start of the file")
    return (start, end)


def _optional_time(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _number(value, name)


def _number(value: object, name: str) -> float:
    if not _is_time(value):
        raise CutError(f"{name} must be a time in seconds")
    return float(value)  # type: ignore[arg-type]


def _is_time(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
