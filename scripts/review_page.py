"""Write an HTML review of one fixture clip under out/review/<id>/.

The page plays two seconds on either side of the best cut, once uncut and
once with that cut applied. The level chart covers that same stretch, and
the two frames at the selected join are shown under it with the head box
drawn on each. Pass a clip id to review that clip. The default is the first
flagged removal.
"""

from __future__ import annotations

import json
import math
import sys
import urllib.parse
from os.path import relpath
from pathlib import Path

import numpy as np

from video_transition.cuts import (
    CutError,
    apply_face,
    apply_visual,
    frame_sample,
    frame_seconds,
    optimize,
    parse_request,
)
from video_transition.faces import FACE_HEIGHT, FACE_WIDTH, HEAD_SMOOTH
from video_transition.frames import read_downscaled_video
from video_transition.media import MediaError, probe_file, read_pcm
from video_transition.plot import DETAIL_HOPS
from video_transition.preview import PREVIEW_PAD_FRAMES, render_preview
from video_transition.view import Transcript, Word, build, load_transcript, report

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLIP = "ai-agents-uh-after-mean"
# Half of 1920x1080, so the stills stay sharp and the 320x180 head box scales evenly.
STILL_WIDTH = 960
STILL_HEIGHT = 540

# Same window rules as scripts/run_fixture_eval.py. Copied so this page can be
# built without the finished edits in samples/.
PAD = 0.35
FRAME = 1 / 24


def main() -> None:
    clip_id = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CLIP
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    clips = {clip["id"]: clip for clip in manifest["clips"]}
    if clip_id not in clips:
        known = ", ".join(sorted(clips))
        raise SystemExit(f"unknown clip {clip_id}. Clips: {known}")
    clip = clips[clip_id]
    audio = next(item for item in manifest["audio"] if item["id"] == clip["recording"])
    page = build_page(clip, ROOT / "fixtures" / audio["transcript"])
    destination = ROOT / "out" / "review" / clip_id / "index.html"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page, encoding="utf-8")
    print(f"wrote {destination}")


def build_page(clip: dict, transcript_path: Path) -> str:
    path = ROOT / "fixtures" / clip["file"]
    origin = float(clip["raw_start_s"])
    info = probe_file(path)
    pcm = read_pcm(path)
    samples = np.frombuffer(pcm, dtype="<i2")
    source = {
        "path": info.path.resolve().as_posix(),
        "duration_seconds": round(info.duration_seconds, 3),
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "frame_rate": 24,
        "video": info.video is not None,
    }
    full = load_transcript(transcript_path)
    windows = build_windows(full.words, clip["event_start_s"], clip["event_end_s"])
    shifted = Transcript(
        [Word(word.text, word.start - origin, word.end - origin) for word in full.words],
        full.without_time,
        source["path"],
    )
    from video_transition import levels as level_mod

    request = clip_request(windows, origin, info.duration_seconds)
    optimized = optimize(samples, info.duration_seconds, parse_request(request, need_cut=False), source)
    through = _through_frame(optimized)
    pixels = read_downscaled_video(path, through)
    face_pixels = read_downscaled_video(
        path, through + HEAD_SMOOTH - 1, width=FACE_WIDTH, height=FACE_HEIGHT
    )
    if info.video is not None and optimized.get("best") is not None:
        apply_visual(optimized, pixels, 0)
        apply_face(optimized, face_pixels, 0)
    bounds = _excerpt_bounds(info.duration_seconds, optimized.get("best"))
    shown = build(
        level_mod.measure(info, pcm),
        shifted,
        None if bounds is None else frame_seconds(bounds[0]),
        None if bounds is None else frame_seconds(bounds[1]),
        None,
        DETAIL_HOPS,
    )
    out_dir = ROOT / "out" / "review" / clip["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = _payload(clip, info, shown, windows, request, optimized)
    payload["original"] = _render_original(path, out_dir, bounds)
    payload["face_frame"] = {"width": FACE_WIDTH, "height": FACE_HEIGHT}
    best_cuts = [cut for cut in payload["cuts"] if cut.get("index") == 0]
    _render_previews(path, out_dir, best_cuts)
    if info.video is not None:
        _render_stills(path, out_dir, payload["cuts"])
    original = payload["original"]["file"] if payload["original"] else ""
    first_cut = next((cut["preview"]["file"] for cut in best_cuts if cut.get("preview")), "")
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    page = PAGE.replace("__TITLE__", clip["id"])
    page = page.replace("__KIND__", str(clip["kind"]))
    page = page.replace("__NOTE__", str(clip["note"]))
    page = page.replace("__ORIGINAL__", original)
    page = page.replace("__CUT__", first_cut)
    return page.replace("__DATA__", data)


def clip_request(windows: dict, origin: float, duration: float) -> dict:
    outgoing = to_clip(windows["outgoing"], origin, duration)
    incoming = to_clip(windows["incoming"], origin, duration)
    required = to_clip(windows["required"], origin, duration)
    if outgoing is None or incoming is None or required is None:
        raise SystemExit("the search window does not fit in the clip")
    protected = []
    for start, end in windows["protected"]:
        clipped = to_clip((start, end), origin, duration)
        if clipped is not None and clipped[1] > clipped[0]:
            protected.append(clipped)
    return {
        "outgoing_window_s": outgoing,
        "incoming_window_s": incoming,
        "constraints": {"required_removal_s": required, "protected_speech_s": protected},
        "top_k": 5,
    }


def _through_frame(optimized: dict) -> int:
    frames = [0]
    for candidate in [optimized.get("best"), *optimized.get("alternatives", [])]:
        if candidate is not None:
            frames.append(candidate["incoming_frame"])
    return max(frames)


def _payload(clip, info, shown, windows, request, optimized) -> dict:
    scale = shown.scale
    best = optimized.get("best")
    cuts = []
    if best is not None:
        cuts.append(_pack_cut("ranked", 0, "Best", best))
        for index, candidate in enumerate(optimized.get("alternatives") or [], start=1):
            cuts.append(_pack_cut("ranked", index, str(index + 1), candidate))
    return {
        "id": clip["id"],
        "kind": clip["kind"],
        "note": clip["note"],
        "raw_start_s": clip["raw_start_s"],
        "raw_end_s": clip["raw_end_s"],
        "duration_s": round(info.duration_seconds, 3),
        "range_start_s": round(shown.start, 6),
        "range_end_s": round(shown.end, 6),
        "targets": windows["targets"],
        "window_note": windows["note"],
        "neighbors": [windows["prev"], windows["next"]],
        "hop_s": shown.levels.hop_seconds,
        "scale": {
            "axis_bottom_db": scale.axis_bottom_db,
            "axis_top_db": scale.axis_top_db,
            "quiet_db": round(scale.quiet_db, 2),
            "low_db": round(scale.low_db, 2),
            "high_db": round(scale.high_db, 2),
        },
        "levels": _level_list(shown.db),
        "words": [
            {
                "text": word.text,
                "start": round(word.start, 3),
                "end": round(word.end, 3),
                "filler": word.is_filler,
            }
            for word in shown.words
        ],
        "quiet": [
            {
                "label": span.label,
                "start": round(shown.levels.seconds(span.start_hop), 3),
                "end": round(shown.levels.seconds(span.end_hop), 3),
            }
            for span in shown.labelled_quiet
        ],
        "dips": [
            {
                "label": dip.label,
                "time": round(shown.levels.seconds(dip.hop) + shown.levels.hop_seconds / 2, 3),
                "db": _finite(dip.db, 2),
                "depth": round(dip.depth_db, 1),
            }
            for dip in shown.dips or []
        ],
        "regions": {
            "outgoing_window": request["outgoing_window_s"],
            "incoming_window": request["incoming_window_s"],
            "required_removal": request["constraints"]["required_removal_s"],
            "protected": request["constraints"]["protected_speech_s"],
        },
        "report": report(shown, None, False),
        "scoring_version": optimized.get("scoring_version"),
        "confidence": optimized.get("confidence"),
        "feasible_pairs": optimized.get("analysis", {}).get("feasible_pairs"),
        "infeasible": optimized.get("infeasible"),
        "original": None,
        "cuts": cuts,
        "frames_drawn": shown.end - shown.start <= 3.0,
    }


def _pack_cut(kind: str, index: int | None, label: str, candidate: dict) -> dict:
    return {
        "kind": kind,
        "index": index,
        "label": label,
        "infeasible": None,
        "outgoing_s": candidate["outgoing_end_s"],
        "incoming_s": candidate["incoming_start_s"],
        "outgoing_frame": candidate["outgoing_frame"],
        "incoming_frame": candidate["incoming_frame"],
        "removed_s": candidate["removed_duration_s"],
        "picture": [
            candidate.get("outgoing_picture_frame"),
            candidate.get("incoming_picture_frame"),
        ],
        "scores": _clean(candidate.get("scores", {})),
        "measurements": _clean(candidate.get("measurements", {})),
        "warnings": list(candidate.get("warnings") or []),
        "unmeasured": list(candidate.get("unmeasured") or []),
        "preview": None,
    }


def _excerpt_bounds(duration_s: float, best: dict | None) -> tuple[int, int] | None:
    """Frames for two seconds before the best cut through two seconds after it."""
    if not isinstance(best, dict) or "outgoing_frame" not in best:
        return None
    limit = max(0, int(math.floor((duration_s + 1e-3) * 24)))
    start = max(0, int(best["outgoing_frame"]) - PREVIEW_PAD_FRAMES)
    end = min(limit, int(best["incoming_frame"]) + PREVIEW_PAD_FRAMES)
    if end <= start:
        return None
    return start, end


def _render_original(source: Path, out_dir: Path, bounds: tuple[int, int] | None) -> dict | None:
    """Uncut stretch covering the same frames as the level chart."""
    if bounds is None:
        return None
    start, end = bounds
    destination = out_dir / "original.mp4"
    stamp = {"start_frame": start, "end_frame": end}
    cache = _read_cache(out_dir)
    cached = cache.get("original.mp4") == stamp and destination.is_file() and destination.stat().st_size > 50_000
    if not cached:
        try:
            _render_span(source, destination, start, end)
        except MediaError as exc:
            print(f"uncut preview failed: {exc}")
            return None
        cache["original.mp4"] = stamp
        _write_cache(out_dir, cache)
        print(f"wrote {destination.name}")
    else:
        print(f"kept {destination.name}")
    return {"file": destination.name, "start_s": round(frame_seconds(start), 6)}


def _render_span(source: Path, output: Path, start_frame: int, end_frame: int) -> None:
    """Write one continuous piece of the source, from start_frame up to end_frame."""
    from video_transition.media import _run

    audio = (frame_sample(start_frame), frame_sample(end_frame))
    graph = ";".join(
        [
            f"[0:v]trim=start_frame={start_frame}:end_frame={end_frame},setpts=PTS-STARTPTS[v]",
            f"[0:a]atrim=start_sample={audio[0]}:end_sample={audio[1]},asetpts=PTS-STARTPTS[a]",
        ]
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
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
        raise MediaError(f"ffmpeg could not write {output}: {detail}")


def _read_cache(out_dir: Path) -> dict:
    cache_path = out_dir / "previews.json"
    if not cache_path.is_file():
        return {}
    try:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_cache(out_dir: Path, cache: dict) -> None:
    (out_dir / "previews.json").write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")


def _render_previews(source: Path, out_dir: Path, cuts: list[dict]) -> None:
    cache = _read_cache(out_dir)
    for cut in cuts:
        if "outgoing_frame" not in cut:
            continue
        name = _preview_name(cut)
        destination = out_dir / name
        stamp = {
            "outgoing_frame": cut["outgoing_frame"],
            "incoming_frame": cut["incoming_frame"],
        }
        cached = cache.get(name) == stamp and destination.is_file() and destination.stat().st_size > 50_000
        if not cached:
            try:
                render_preview(source, destination, cut["outgoing_frame"], cut["incoming_frame"])
            except MediaError as exc:
                print(f"preview failed for {cut['label']}: {exc}")
                continue
            cache[name] = stamp
            print(f"wrote {destination.name}")
        else:
            print(f"kept {destination.name}")
        before = max(0, cut["outgoing_frame"] - PREVIEW_PAD_FRAMES)
        cut["preview"] = {
            "file": name,
            "join_at_s": round(frame_seconds(cut["outgoing_frame"] - before), 3),
            "before_start_s": round(frame_seconds(before), 6),
        }
    _write_cache(out_dir, cache)


def _preview_name(cut: dict) -> str:
    if cut["kind"] == "ranked":
        return f"cut-{cut['index']}.mp4"
    return f"cut-{cut['kind']}.mp4"


def _render_stills(source: Path, out_dir: Path, cuts: list[dict]) -> None:
    """JPEG of each picture frame the scores compared, shared across candidates."""
    frames = sorted({frame for cut in cuts for frame in _picture_frames(cut)})
    cache = _read_cache(out_dir)
    missing = [frame for frame in frames if not _still_cached(out_dir, cache, frame)]
    if missing:
        try:
            _extract_stills(source, out_dir, missing)
        except MediaError as exc:
            print(f"frame stills failed: {exc}")
            missing = []
        else:
            for frame in missing:
                cache[_still_file(frame)] = {
                    "frame": frame,
                    "width": STILL_WIDTH,
                    "height": STILL_HEIGHT,
                }
            _write_cache(out_dir, cache)
    for cut in cuts:
        picture = cut.get("picture") or [None, None]
        cut["stills"] = {
            "outgoing": _still_file(picture[0]) if _still_cached(out_dir, cache, picture[0]) else None,
            "incoming": _still_file(picture[1]) if _still_cached(out_dir, cache, picture[1]) else None,
        }


def _picture_frames(cut: dict) -> list[int]:
    frames = []
    for frame in cut.get("picture") or []:
        if isinstance(frame, int) and frame >= 0:
            frames.append(frame)
    return frames


def _still_file(frame: int) -> str:
    return f"frame-{frame}.jpg"


def _still_cached(out_dir: Path, cache: dict, frame: object) -> bool:
    if not isinstance(frame, int) or frame < 0:
        return False
    name = _still_file(frame)
    stamp = {"frame": frame, "width": STILL_WIDTH, "height": STILL_HEIGHT}
    path = out_dir / name
    return cache.get(name) == stamp and path.is_file() and path.stat().st_size > 1000


def _extract_stills(source: Path, out_dir: Path, frames: list[int]) -> None:
    """One decode, one JPEG per frame, in the same order as `frames`."""
    from video_transition.media import _run

    select = "+".join(f"eq(n\\,{frame})" for frame in frames)
    pattern = out_dir / "frame-tmp-%03d.jpg"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vf",
        f"select={select},scale={STILL_WIDTH}:{STILL_HEIGHT}:flags=bilinear",
        "-fps_mode",
        "vfr",
        "-q:v",
        "3",
        "-start_number",
        "0",
        str(pattern),
    ]
    proc = _run(cmd, "ffmpeg")
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"exit code {proc.returncode}"
        raise MediaError(f"ffmpeg could not write the frame stills: {detail}")
    for index, frame in enumerate(frames):
        temporary = out_dir / f"frame-tmp-{index:03d}.jpg"
        if not temporary.is_file():
            raise MediaError(f"ffmpeg did not write a still for frame {frame}")
        temporary.replace(out_dir / _still_file(frame))
        print(f"wrote {_still_file(frame)}")


def _href(page_dir: Path, target: Path) -> str:
    text = relpath(target.resolve(), page_dir.resolve())
    return "/".join(urllib.parse.quote(part) for part in Path(text).parts)


def _level_list(db: np.ndarray) -> list[float | None]:
    values: list[float | None] = []
    for value in np.asarray(db, dtype=np.float64):
        number = float(value)
        values.append(None if not math.isfinite(number) else round(number, 2))
    return values


def _finite(value: float, places: int) -> float | None:
    if not math.isfinite(value):
        return None
    return round(float(value), places)


def _clean(value):
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 4)
    return value


def _contains_frame(start: float, end: float) -> bool:
    first = math.ceil((start - 1e-6) * 24)
    last = math.floor((end + 1e-6) * 24)
    return last >= first


def build_windows(words, event_a: float, event_b: float) -> dict:
    """Search windows for one fixture event. Matches run_fixture_eval.build_windows."""
    targets = [word for word in words if event_a <= (word.start + word.end) / 2 <= event_b]
    target_ids = {id(word) for word in targets}
    note = None
    if targets:
        req = (targets[0].start, targets[-1].end)
        if req[1] <= req[0]:
            req = (req[0], req[0] + FRAME)
            note = "the target word has no duration; the required removal is one frame"
    else:
        req = (event_a, event_b)
        note = "no timestamped word has its midpoint inside the event; the event interval is the required removal"
    prev = None
    nxt = None
    for word in words:
        if id(word) in target_ids:
            continue
        if word.end <= req[0] + 0.02:
            prev = word
        if nxt is None and word.start >= req[1] - 0.02:
            nxt = word
    old_out = (prev.end - PAD) if prev is not None else req[0] - 0.40
    old_in = (nxt.start + PAD) if nxt is not None else req[1] + 0.40
    out_in_pause = False
    in_in_pause = False
    out_lo = prev.end if prev is not None else req[0] - PAD
    in_hi = nxt.start if nxt is not None else req[1] + PAD
    if out_lo >= req[0] or not _contains_frame(max(0.0, out_lo), req[0]):
        out_lo = old_out
        note = "the outgoing pause has no frame; the 0.35 s pad stays"
    else:
        out_in_pause = True
    if in_hi <= req[1] or not _contains_frame(req[1], in_hi):
        in_hi = old_in
        note = "the incoming pause has no frame; the 0.35 s pad stays"
    else:
        in_in_pause = True
    out_hi = req[0]
    in_lo = req[1]
    if out_lo >= out_hi:
        out_lo = out_hi - 0.40
        note = "the previous word overlaps the target; the outgoing window is 0.40 s wide"
    if in_hi <= in_lo:
        in_hi = in_lo + 0.40
        note = "the next word overlaps the target; the incoming window is 0.40 s wide"
    protected: list[tuple[float, float]] = []
    if out_in_pause and prev is not None:
        end = min(prev.end, req[0])
        if end - prev.start > 0.01:
            protected.append((prev.start, end))
    if in_in_pause and nxt is not None:
        start = max(nxt.start, req[1])
        if nxt.end - start > 0.01:
            protected.append((start, nxt.end))
    return {
        "required": req,
        "outgoing": (max(0.0, out_lo), out_hi),
        "incoming": (in_lo, in_hi),
        "protected": protected,
        "note": note,
        "targets": [word.text for word in targets],
        "prev": None if prev is None else prev.text,
        "next": None if nxt is None else nxt.text,
    }


def to_clip(window: tuple[float, float], origin: float, duration: float) -> list[float] | None:
    start = max(0.0, window[0] - origin)
    end = min(duration - 0.01, window[1] - origin)
    if end - start < FRAME:
        return None
    return [round(start, 6), round(end, 6)]


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root {
    --ink: #1c1c1c;
    --muted: #5e5a54;
    --line: #e2ddd4;
    --paper: #f6f4ef;
    --panel: #fffcf8;
    --level: #4c78a8;
    --quiet: #17691a;
    --dip: #c0392b;
    --word: #674ea7;
    --filler: #d9730d;
    --original: #1565c0;
    --cutplay: #e65100;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    color: var(--ink);
    background: var(--paper);
    font: 15px/1.45 "Segoe UI", sans-serif;
  }
  header, main { padding: 20px 24px; }
  header { padding-bottom: 0; }
  h1 { font-size: 22px; font-weight: 650; margin: 0 0 4px; }
  h2 { font-size: 16px; margin: 0 0 8px; }
  .kind { color: var(--muted); margin: 0 0 8px; }
  .note { margin: 0; max-width: 70rem; }
  .meta { color: var(--muted); margin: 8px 0 0; }
  .players {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 16px;
  }
  figure { margin: 0; background: var(--panel); border: 1px solid var(--line); }
  figcaption { padding: 8px 10px 0; font-weight: 650; }
  figure p { margin: 2px 10px 8px; color: var(--muted); min-height: 2.8em; }
  video {
    display: block;
    width: 100%;
    max-height: 42vh;
    background: #111;
    object-fit: contain;
  }
  .chart-wrap, .frames, .scores, details {
    margin-top: 16px;
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 12px;
  }
  .frame-pair {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  .frames figure { background: transparent; border: 0; }
  .frames figcaption { padding: 0 0 6px; }
  .still {
    position: relative;
    background: #111;
    aspect-ratio: 16 / 9;
  }
  .still img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .still svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .frames .muted { margin: 6px 0 0; }
  .readout {
    display: flex;
    gap: 18px;
    min-height: 1.4em;
    font-variant-numeric: tabular-nums;
  }
  .readout span { white-space: nowrap; }
  svg { width: 100%; height: auto; display: block; cursor: crosshair; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px 16px; margin-top: 8px; color: var(--muted); }
  .swatch { display: inline-block; width: 14px; height: 8px; margin-right: 5px; vertical-align: middle; }
  .hint { color: var(--muted); margin: 8px 0 0; }
  .scores { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(260px, 0.8fr); gap: 18px; }
  table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 13px; }
  tr { cursor: pointer; }
  tr.selected { background: #f3efe4; }
  td.unmeasured, .muted { color: var(--muted); }
  #detail h3 { font-size: 14px; margin: 12px 0 4px; }
  #detail h3:first-child { margin-top: 0; }
  #detail dl { display: grid; grid-template-columns: 11rem 1fr; gap: 2px 8px; margin: 0; }
  #detail dt { color: var(--muted); }
  #detail dd { margin: 0; font-variant-numeric: tabular-nums; }
  .warn { color: #8a4b08; margin: 0 0 6px; }
  details pre {
    white-space: pre-wrap;
    font: 13px/1.4 ui-monospace, Consolas, monospace;
    margin: 8px 0 0;
  }
  @media (max-width: 980px) {
    .players, .frame-pair, .scores { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <p class="kind">__KIND__</p>
  <p class="note">__NOTE__</p>
  <p class="meta" id="meta"></p>
</header>
<main>
  <div class="players">
    <figure>
      <figcaption>Before the cut</figcaption>
      <p id="original-caption">Two seconds before the best cut, the part it removes, and two seconds after. Nothing is removed in this video.</p>
      <video id="original" src="__ORIGINAL__" controls preload="metadata" playsinline></video>
    </figure>
    <figure>
      <figcaption>Best cut</figcaption>
      <p id="cut-caption"></p>
      <video id="cut" src="__CUT__" controls preload="metadata" playsinline></video>
    </figure>
  </div>
  <section class="chart-wrap">
    <div class="readout" id="readout"></div>
    <svg id="plot" viewBox="0 0 1000 500" role="img" aria-label="Audio level, words, and cut marks"></svg>
    <div class="legend" id="legend"></div>
    <p class="hint" id="hint"></p>
  </section>
  <section class="frames">
    <h2>Frames at the cut</h2>
    <p class="hint">The last frame kept before the cut, and the first frame kept after it. The faint box is the smoothed head on that side. Visual compares the whole frames. Face compares each head cropped on its own box. Head compares both frames inside the before box, and the jump is how far the two boxes moved.</p>
    <div class="frame-pair">
      <figure>
        <figcaption id="frame-out-caption">Before the cut</figcaption>
        <div class="still">
          <img id="frame-out" alt="Last frame before the cut">
          <svg id="frame-out-box" viewBox="0 0 320 180"></svg>
        </div>
        <p class="muted" id="frame-out-meta"></p>
      </figure>
      <figure>
        <figcaption id="frame-in-caption">After the cut</figcaption>
        <div class="still">
          <img id="frame-in" alt="First frame after the cut">
          <svg id="frame-in-box" viewBox="0 0 320 180"></svg>
        </div>
        <p class="muted" id="frame-in-meta"></p>
      </figure>
    </div>
  </section>
  <section class="scores">
    <div>
      <h2>Scores</h2>
      <p id="score-note"></p>
      <table>
        <thead>
          <tr>
            <th>Cut</th><th>Out</th><th>In</th><th>Removed</th>
            <th>Audio</th><th>Louder</th><th>Visual</th><th>Face</th><th>Head</th><th>Jump</th>
          </tr>
        </thead>
        <tbody id="score-body"></tbody>
      </table>
      <p class="hint">Click a row to read that candidate, mark it on the chart, and show the two frames at that join. The videos stay on the best cut.</p>
    </div>
    <aside id="detail"></aside>
  </section>
  <details>
    <summary>Level report, the text inspect prints</summary>
    <pre id="report"></pre>
  </details>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const SVG_NS = "http://www.w3.org/2000/svg";
const LEFT = 58, RIGHT = 16, WORD_TOP = 8, WORD_H = 70;
const BAR_TOP = 84, BAR_H = 22, PLOT_TOP = 116, PLOT_BOTTOM = 458;
const PLOT_W = 1000 - LEFT - RIGHT;
const PLOT_H = PLOT_BOTTOM - PLOT_TOP;
const RANK_COLORS = ["#1a1a1a", "#1565c0", "#00796b", "#ef6c00", "#5e35b1"];

const original = document.getElementById("original");
const cutVideo = document.getElementById("cut");
const svg = document.getElementById("plot");
let selected = DATA.cuts.findIndex((cut) => cut.kind === "ranked");
if (selected < 0) selected = 0;

function el(name, attrs, text) {
  const node = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, String(value));
  if (text != null) node.textContent = text;
  return node;
}
function xOf(time) {
  const span = DATA.range_end_s - DATA.range_start_s;
  return LEFT + ((time - DATA.range_start_s) / span) * PLOT_W;
}
function yOf(db) {
  const scale = DATA.scale;
  const value = db == null ? scale.axis_bottom_db : Math.max(scale.axis_bottom_db, Math.min(scale.axis_top_db, db));
  return PLOT_TOP + ((scale.axis_top_db - value) / (scale.axis_top_db - scale.axis_bottom_db)) * PLOT_H;
}
function colorOf(cut) {
  if (cut.kind === "hand") return "#ad1457";
  if (cut.kind === "naive") return "#6d4c41";
  return RANK_COLORS[(cut.index || 0) % RANK_COLORS.length];
}
function dashOf(cut) {
  if (cut.kind === "hand") return "6 4";
  if (cut.kind === "naive") return "2 3";
  return "";
}

function draw() {
  svg.replaceChildren();
  const scale = DATA.scale;
  svg.appendChild(el("rect", { x: LEFT, y: WORD_TOP, width: PLOT_W, height: WORD_H, fill: "#fbfaf7" }));
  svg.appendChild(el("rect", { x: LEFT, y: BAR_TOP, width: PLOT_W, height: BAR_H, fill: "#f3f0ea" }));
  svg.appendChild(el("rect", { x: LEFT, y: PLOT_TOP, width: PLOT_W, height: PLOT_H, fill: "#fff" }));
  drawWords();
  drawRegions();
  const step = scale.axis_top_db - scale.axis_bottom_db > 40 ? 10 : 5;
  for (let db = scale.axis_bottom_db; db <= scale.axis_top_db + 0.01; db += step) {
    svg.appendChild(el("line", { x1: LEFT, x2: LEFT + PLOT_W, y1: yOf(db), y2: yOf(db), stroke: "#ddd", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: LEFT - 6, y: yOf(db) + 4, "text-anchor": "end", "font-size": 11, fill: "#666" }, String(db)));
  }
  const tick = 0.5;
  const firstTick = Math.ceil((DATA.range_start_s - 1e-9) / tick) * tick;
  for (let second = firstTick; second <= DATA.range_end_s + 0.001; second += tick) {
    const major = Math.abs(second - Math.round(second)) < 0.01;
    svg.appendChild(el("line", {
      x1: xOf(second), x2: xOf(second), y1: PLOT_TOP, y2: PLOT_BOTTOM,
      stroke: major ? "#e4e4e4" : "#f2f2f2", "stroke-width": 1,
    }));
    if (major) {
      svg.appendChild(el("text", {
        x: xOf(second), y: PLOT_BOTTOM + 16, "text-anchor": "middle", "font-size": 11, fill: "#666",
      }, second.toFixed(0)));
    }
  }
  svg.appendChild(el("line", {
    x1: LEFT, x2: LEFT + PLOT_W, y1: yOf(scale.quiet_db), y2: yOf(scale.quiet_db),
    stroke: "#17691a", "stroke-width": 1, "stroke-dasharray": "4 3",
  }));
  svg.appendChild(el("text", {
    x: LEFT + 4, y: yOf(scale.quiet_db) - 4, "font-size": 11, fill: "#17691a",
  }, "quiet " + scale.quiet_db.toFixed(1)));
  for (const span of DATA.quiet) {
    const left = Math.max(span.start, DATA.range_start_s);
    const right = Math.min(span.end, DATA.range_end_s);
    if (right <= left) continue;
    svg.appendChild(el("rect", {
      x: xOf(left), y: PLOT_TOP, width: Math.max(1, xOf(right) - xOf(left)), height: PLOT_H,
      fill: "#2ca02c", opacity: 0.16,
    }));
    svg.appendChild(el("text", {
      x: (xOf(left) + xOf(right)) / 2, y: PLOT_BOTTOM - 6,
      "text-anchor": "middle", "font-size": 12, "font-weight": 700, fill: "#17691a",
    }, span.label));
  }
  const hop = DATA.hop_s;
  const origin = DATA.range_start_s;
  let stroke = "M" + xOf(origin).toFixed(2) + "," + yOf(DATA.levels[0]).toFixed(2);
  for (let i = 0; i < DATA.levels.length; i++) {
    stroke += "H" + xOf(origin + (i + 1) * hop).toFixed(2);
    if (i + 1 < DATA.levels.length) stroke += "V" + yOf(DATA.levels[i + 1]).toFixed(2);
  }
  svg.appendChild(el("path", { d: stroke + "V" + yOf(scale.axis_bottom_db) + "H" + xOf(origin) + "Z", fill: "#4c78a8", opacity: 0.75 }));
  svg.appendChild(el("path", { d: stroke, fill: "none", stroke: "#1f3b5c", "stroke-width": 1 }));
  if (DATA.words.length <= 60) drawWordEdges();
  for (const dip of DATA.dips) {
    const x = xOf(dip.time);
    const y = yOf(dip.db) + 8;
    svg.appendChild(el("path", { d: "M" + x + "," + (y - 7) + " l4,7 l-8,0 Z", fill: "#c0392b" }));
    svg.appendChild(el("text", { x, y: y + 12, "text-anchor": "middle", "font-size": 10, fill: "#c0392b" }, dip.label));
  }
  const marks = el("g", { id: "marks" });
  svg.appendChild(marks);
  const play = el("g", { id: "playheads" });
  play.appendChild(el("line", { id: "play-original", y1: WORD_TOP, y2: PLOT_BOTTOM, stroke: "#1565c0", "stroke-width": 2 }));
  play.appendChild(el("line", { id: "play-cut", y1: WORD_TOP, y2: PLOT_BOTTOM, stroke: "#e65100", "stroke-width": 2 }));
  svg.appendChild(play);
  const hover = el("g", { id: "hover", visibility: "hidden" });
  hover.appendChild(el("line", { id: "hover-line", y1: PLOT_TOP, y2: PLOT_BOTTOM, stroke: "#888", "stroke-width": 1 }));
  hover.appendChild(el("text", { id: "hover-label", y: PLOT_TOP - 4, "font-size": 11, fill: "#333" }));
  svg.appendChild(hover);
  drawMarks();
}

function drawWords() {
  const placed = [];
  for (const word of DATA.words) {
    const start = Math.max(DATA.range_start_s, word.start);
    const end = Math.min(DATA.range_end_s, word.end);
    if (end <= start) continue;
    const labelWidth = (word.text.length + 1) * 6.4;
    const box = Math.max(xOf(end) - xOf(start), 2);
    let row = 0;
    const left = xOf(start);
    while (row < 3 && placed.some((item) => item.row === row && left < item.right + 3)) row += 1;
    if (row > 2) row = 2;
    placed.push({ row, right: left + Math.max(box, labelWidth) });
    const y = WORD_TOP + 4 + row * 22;
    const fill = word.filler ? "#fbd9b5" : "#ddd6ee";
    const ink = word.filler ? "#d9730d" : "#674ea7";
    svg.appendChild(el("rect", { x: left, y, width: box, height: 18, fill, stroke: ink }));
    if (box > 14 || labelWidth < box + 8) {
      svg.appendChild(el("text", { x: left + 3, y: y + 13, "font-size": 11, fill: ink }, word.text));
    }
  }
}

function drawWordEdges() {
  for (const word of DATA.words) {
    const ink = word.filler ? "#d9730d" : "#674ea7";
    for (const time of [word.start, word.end]) {
      if (time < DATA.range_start_s || time > DATA.range_end_s) continue;
      svg.appendChild(el("line", {
        x1: xOf(time), x2: xOf(time), y1: WORD_TOP + WORD_H, y2: PLOT_BOTTOM,
        stroke: ink, "stroke-width": 1, opacity: 0.22,
      }));
    }
  }
}

function drawRegions() {
  const regions = DATA.regions;
  band(regions.outgoing_window, "#1565c0", 0.28, "search out");
  band(regions.incoming_window, "#1565c0", 0.28, "search in");
  band(regions.required_removal, "#c0392b", 0.35, "must remove");
  for (const range of regions.protected) band(range, "#674ea7", 0.45, "protected");
}

function band(range, fill, opacity, label) {
  if (!range) return;
  const left = Math.max(range[0], DATA.range_start_s);
  const right = Math.min(range[1], DATA.range_end_s);
  if (right <= left) return;
  const x = xOf(left);
  const width = Math.max(1, xOf(right) - x);
  svg.appendChild(el("rect", { x, y: BAR_TOP + 3, width, height: BAR_H - 6, fill, opacity }));
  if (width > 54) {
    svg.appendChild(el("text", {
      x: x + 4, y: BAR_TOP + 16, "font-size": 11, fill: "#1c1c1c",
    }, label));
  }
}

function drawMarks() {
  const marks = document.getElementById("marks");
  marks.replaceChildren();
  const focus = DATA.cuts[selected];
  if (focus && focus.outgoing_s != null) {
    marks.appendChild(el("rect", {
      x: xOf(focus.outgoing_s), y: PLOT_TOP,
      width: Math.max(1, xOf(focus.incoming_s) - xOf(focus.outgoing_s)), height: PLOT_H,
      fill: colorOf(focus), opacity: 0.08,
    }));
  }
  DATA.cuts.forEach((cut, index) => {
    if (cut.outgoing_s == null) return;
    const focused = index === selected;
    const stroke = colorOf(cut);
    const width = focused ? 2.6 : 1.15;
    lineAt(marks, cut.outgoing_s, stroke, width, dashOf(cut));
    lineAt(marks, cut.incoming_s, stroke, width, dashOf(cut));
  });
  if (focus && focus.outgoing_s != null) {
    const label = el("text", {
      x: xOf(focus.outgoing_s) + 4, y: PLOT_TOP + 16,
      "font-size": 13, "font-weight": 700, fill: colorOf(focus),
      stroke: "#fff", "stroke-width": 4, "paint-order": "stroke",
    }, focus.label);
    marks.appendChild(label);
  }
}

function lineAt(parent, time, stroke, width, dash) {
  const attrs = { x1: xOf(time), x2: xOf(time), y1: BAR_TOP, y2: PLOT_BOTTOM, stroke, "stroke-width": width };
  if (dash) attrs["stroke-dasharray"] = dash;
  parent.appendChild(el("line", attrs));
}

function levelAt(time) {
  const index = Math.floor((time - DATA.range_start_s) / DATA.hop_s);
  if (index < 0 || index >= DATA.levels.length) return null;
  return DATA.levels[index];
}
function fmtDb(value) {
  return value == null ? "silence" : value.toFixed(1) + " dBFS";
}
function scoreText(value) {
  return value == null ? "unmeasured" : Number(value).toFixed(3);
}
function edgeText(cut, key) {
  const value = cut.measurements ? cut.measurements[key] : null;
  if (value != null) return Number(value).toFixed(1);
  const notes = cut.warnings || [];
  const side = key.startsWith("outgoing") ? "outgoing" : key.startsWith("incoming") ? "incoming" : "";
  const silence = notes.some((note) => note.includes("silence") && (!side || note.includes(side)));
  return silence ? "silence" : "unmeasured";
}

function originalSourceTime() {
  const start = DATA.original ? DATA.original.start_s : 0;
  return start + (original.currentTime || 0);
}
function playedCut() {
  return DATA.cuts.find((cut) => cut.index === 0 && cut.preview) || null;
}
function placePlayheads() {
  setPlayhead("play-original", originalSourceTime());
  const cut = playedCut();
  const line = document.getElementById("play-cut");
  const cutTime = cut && cutVideo.duration ? cutSourceTime(cut, cutVideo.currentTime || 0) : null;
  if (cutTime == null) line.setAttribute("visibility", "hidden");
  else {
    line.setAttribute("visibility", "visible");
    setPlayhead("play-cut", cutTime);
  }
  const readout = document.getElementById("readout");
  readout.replaceChildren();
  readout.appendChild(readoutItem("#1565c0", "Uncut " + originalSourceTime().toFixed(3) + " s, " + fmtDb(levelAt(originalSourceTime()))));
  if (cutTime != null) {
    readout.appendChild(readoutItem("#e65100", "Best cut " + cutTime.toFixed(3) + " s, " + fmtDb(levelAt(cutTime))));
  }
}
function readoutItem(color, text) {
  const span = document.createElement("span");
  span.style.color = color;
  span.textContent = text;
  return span;
}
function setPlayhead(id, time) {
  const line = document.getElementById(id);
  const x = xOf(Math.max(DATA.range_start_s, Math.min(DATA.range_end_s, time)));
  line.setAttribute("x1", x);
  line.setAttribute("x2", x);
}
function cutSourceTime(cut, mediaTime) {
  if (mediaTime < cut.preview.join_at_s) return cut.preview.before_start_s + mediaTime;
  return cut.incoming_s + (mediaTime - cut.preview.join_at_s);
}

let ticking = false;
function poke() {
  if (ticking) return;
  ticking = true;
  requestAnimationFrame(function step() {
    placePlayheads();
    const playing = [original, cutVideo].some((video) => !video.paused && !video.ended);
    if (playing) requestAnimationFrame(step);
    else ticking = false;
  });
}
original.addEventListener("play", poke);
original.addEventListener("seeked", poke);
original.addEventListener("timeupdate", poke);
cutVideo.addEventListener("play", poke);
cutVideo.addEventListener("seeked", poke);
cutVideo.addEventListener("timeupdate", poke);

svg.addEventListener("mousemove", (event) => {
  const time = timeAt(event);
  const hover = document.getElementById("hover");
  hover.setAttribute("visibility", "visible");
  const x = xOf(time);
  document.getElementById("hover-line").setAttribute("x1", x);
  document.getElementById("hover-line").setAttribute("x2", x);
  const label = document.getElementById("hover-label");
  label.setAttribute("x", Math.min(x + 4, LEFT + PLOT_W - 90));
  label.textContent = time.toFixed(3) + " s  " + fmtDb(levelAt(time));
});
svg.addEventListener("mouseleave", () => document.getElementById("hover").setAttribute("visibility", "hidden"));
svg.addEventListener("click", (event) => {
  if (!DATA.original || !original.duration) return;
  const time = timeAt(event);
  const start = DATA.original.start_s;
  const end = start + original.duration;
  if (time < start || time > end) return;
  original.currentTime = Math.max(0, Math.min(original.duration, time - start));
  poke();
});
function timeAt(event) {
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const local = point.matrixTransform(svg.getScreenCTM().inverse());
  const span = DATA.range_end_s - DATA.range_start_s;
  const time = DATA.range_start_s + ((local.x - LEFT) / PLOT_W) * span;
  return Math.max(DATA.range_start_s, Math.min(DATA.range_end_s, time));
}

function renderTable() {
  const body = document.getElementById("score-body");
  body.replaceChildren();
  DATA.cuts.forEach((cut, index) => {
    const row = document.createElement("tr");
    if (index === selected) row.className = "selected";
    row.appendChild(cell(cut.label, colorOf(cut)));
    if (cut.infeasible && cut.outgoing_s == null) {
      const span = document.createElement("td");
      span.colSpan = 9;
      span.textContent = cut.infeasible;
      row.appendChild(span);
    } else {
      row.appendChild(cell(seconds(cut.outgoing_s)));
      row.appendChild(cell(seconds(cut.incoming_s)));
      row.appendChild(cell(seconds(cut.removed_s)));
      row.appendChild(cell(scoreText(cut.scores.audio)));
      row.appendChild(cell(edgeText(cut, "louder_edge_db")));
      row.appendChild(cell(scoreText(cut.scores.visual)));
      row.appendChild(cell(scoreText(cut.scores.face)));
      row.appendChild(cell(scoreText(cut.scores.head)));
      row.appendChild(cell(scoreText(cut.measurements.head_jump)));
    }
    row.addEventListener("click", () => choose(index));
    body.appendChild(row);
  });
}
function cell(text, color) {
  const node = document.createElement("td");
  node.textContent = text;
  if (text === "unmeasured") node.className = "unmeasured";
  if (color) node.style.boxShadow = "inset 3px 0 " + color;
  return node;
}
function seconds(value) {
  return value == null ? "" : Number(value).toFixed(3);
}

function choose(index) {
  selected = index;
  renderTable();
  drawMarks();
  renderFrames();
  renderDetail();
  poke();
}

function renderFrames() {
  const cut = DATA.cuts[selected];
  const space = DATA.face_frame || { width: 320, height: 180 };
  if (!cut) {
    paintStill("out", null, null, null, "Before the cut", space);
    paintStill("in", null, null, null, "After the cut", space);
    return;
  }
  const stills = cut.stills || {};
  const picture = cut.picture || [null, null];
  paintStill("out", stills.outgoing, picture[0], cut.measurements && cut.measurements.outgoing_head_box, "Before the cut", space);
  paintStill("in", stills.incoming, picture[1], cut.measurements && cut.measurements.incoming_head_box, "After the cut", space);
}
function paintStill(side, file, frame, box, label, space) {
  const img = document.getElementById("frame-" + side);
  const overlay = document.getElementById("frame-" + side + "-box");
  const caption = document.getElementById("frame-" + side + "-caption");
  const meta = document.getElementById("frame-" + side + "-meta");
  caption.textContent = frame == null ? label : label + ", frame " + frame;
  overlay.setAttribute("viewBox", "0 0 " + space.width + " " + space.height);
  overlay.replaceChildren();
  if (!file) {
    img.removeAttribute("src");
    img.alt = "No frame for this side";
    meta.textContent = "This side has no picture.";
    return;
  }
  img.src = file;
  img.alt = caption.textContent;
  if (!box) {
    meta.textContent = "No head box on this frame.";
    return;
  }
  overlay.appendChild(el("rect", {
    x: box[0], y: box[1], width: box[2], height: box[3],
    fill: "#000", "fill-opacity": 0.08,
    stroke: "#000", "stroke-opacity": 0.45, "stroke-width": 3,
  }));
  overlay.appendChild(el("rect", {
    x: box[0], y: box[1], width: box[2], height: box[3],
    fill: "none",
    stroke: "#fff", "stroke-opacity": 0.8, "stroke-width": 1.25,
  }));
  meta.textContent = "Head box " + box.join(", ") + " on the " + space.width + "×" + space.height + " detection frame.";
}

function renderDetail() {
  const cut = DATA.cuts[selected];
  const root = document.getElementById("detail");
  root.replaceChildren();
  const title = document.createElement("h2");
  title.textContent = cut.label;
  root.appendChild(title);
  if (cut.infeasible && cut.outgoing_s == null) {
    const p = document.createElement("p");
    p.textContent = cut.infeasible;
    root.appendChild(p);
    return;
  }
  for (const note of cut.warnings || []) {
    const p = document.createElement("p");
    p.className = "warn";
    p.textContent = note;
    root.appendChild(p);
  }
  if ((cut.unmeasured || []).length) {
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = "Unmeasured: " + cut.unmeasured.join(", ");
    root.appendChild(p);
  }
  group(root, "Audio", [
    ["Outgoing edge", edgeText(cut, "outgoing_edge_db")],
    ["Incoming edge", edgeText(cut, "incoming_edge_db")],
    ["Louder edge", edgeText(cut, "louder_edge_db")],
    ["Level step", measure(cut, "level_step_db", 2)],
    ["Audio score", scoreText(cut.scores.audio)],
  ]);
  group(root, "Whole frame", [
    ["Frames compared", framePair(cut)],
    ["Mean abs diff", measure(cut, "mean_abs_diff", 2)],
    ["SSIM", measure(cut, "ssim", 3)],
    ["Visual score", scoreText(cut.scores.visual)],
  ]);
  group(root, "Face", [
    ["Mean abs diff", measure(cut, "face_mean_abs_diff", 2)],
    ["SSIM", measure(cut, "face_ssim", 3)],
    ["Face score", scoreText(cut.scores.face)],
    ["Outgoing box", box(cut.measurements.outgoing_face_box)],
    ["Incoming box", box(cut.measurements.incoming_face_box)],
  ]);
  group(root, "Head", [
    ["dx, dy", pair(cut.measurements.head_dx, cut.measurements.head_dy)],
    ["Shift", measure(cut, "head_shift", 3)],
    ["Scale", measure(cut, "head_scale", 3)],
    ["Jump", measure(cut, "head_jump", 3)],
    ["Shared SSIM", measure(cut, "shared_ssim", 3)],
    ["Head score", scoreText(cut.scores.head)],
    ["Outgoing box", box(cut.measurements.outgoing_head_box)],
    ["Incoming box", box(cut.measurements.incoming_head_box)],
  ]);
  const where = document.createElement("p");
  where.className = "muted";
  where.textContent = "Frames " + cut.outgoing_frame + " to " + cut.incoming_frame
    + " (" + cut.outgoing_s.toFixed(3) + " s to " + cut.incoming_s.toFixed(3) + " s).";
  root.appendChild(where);
}
function group(root, name, rows) {
  const heading = document.createElement("h3");
  heading.textContent = name;
  root.appendChild(heading);
  const list = document.createElement("dl");
  for (const [label, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    if (value === "unmeasured") dd.className = "muted";
    list.appendChild(dt);
    list.appendChild(dd);
  }
  root.appendChild(list);
}
function measure(cut, key, places) {
  const value = cut.measurements ? cut.measurements[key] : null;
  if (value == null) return "unmeasured";
  return Number(value).toFixed(places);
}
function framePair(cut) {
  if (!cut.picture || cut.picture[0] == null) return "unmeasured";
  return cut.picture[0] + " and " + cut.picture[1];
}
function box(value) {
  if (!value) return "none";
  return value.join(", ");
}
function pair(a, b) {
  if (a == null || b == null) return "unmeasured";
  return Number(a).toFixed(3) + ", " + Number(b).toFixed(3);
}

function fillIntro() {
  const scale = DATA.scale;
  const bits = [
    "Clip time starts at 0. This stretch is " + DATA.raw_start_s + " to " + DATA.raw_end_s + " s in the raw recording.",
    "Word times are the transcript times minus " + DATA.raw_start_s + " s.",
  ];
  if (DATA.window_note) bits.push(DATA.window_note);
  document.getElementById("meta").textContent = bits.join(" ");
  const anchors = "The best cut is chosen from the audio level at the join: the louder of the 10 ms just before it and the 10 ms just after it. That level is scaled from 0 at "
    + scale.low_db.toFixed(1) + " dBFS to 1 at " + scale.high_db.toFixed(1)
    + " dBFS. Lower is quieter. Cuts within 1 dB of the quietest count as the same, and the best one is the middle of that stretch, so it is not always the lowest audio number. Visual, face, and head are measured beside it. Lower means the frames are more alike. They are not combined with the audio score, and they do not change which cut is best. Quiet, the dashed line, is "
    + scale.quiet_db.toFixed(1) + " dBFS. "
    + (DATA.feasible_pairs == null ? "" : DATA.feasible_pairs + " feasible cuts were scored. ")
    + "Scoring " + DATA.scoring_version + ", " + DATA.confidence + ".";
  document.getElementById("score-note").textContent = anchors
    + (DATA.infeasible ? " No cut was found: " + DATA.infeasible : "");
  if (DATA.original) {
    document.getElementById("original-caption").textContent = "Uncut, from "
      + DATA.original.start_s.toFixed(3)
      + " s in the clip. Two seconds before the best cut, the part it removes, and two seconds after.";
  }
  const best = playedCut();
  const cutCaption = document.getElementById("cut-caption");
  if (!best) cutCaption.textContent = DATA.infeasible || "No cut to play.";
  else cutCaption.textContent = "The same stretch with " + Number(best.removed_s).toFixed(3)
    + " s removed. The join is at " + best.preview.join_at_s.toFixed(3) + " s in this file.";
  document.getElementById("report").textContent = DATA.report;
  const frames = DATA.frames_drawn
    ? "Frame starts are drawn."
    : "Frame numbers are left off, as in inspect, because this range is longer than 3 s.";
  document.getElementById("hint").textContent = "The blue line follows the uncut video. The orange line follows the best cut and jumps across the join. "
    + frames + " Click the chart inside that stretch to move the uncut video.";
  const legend = document.getElementById("legend");
  const items = [
    ["#4c78a8", "level"],
    ["#2ca02c", "quiet span"],
    ["#c0392b", "dip"],
    ["#674ea7", "word"],
    ["#d9730d", "filler"],
    ["#1565c0", "search window"],
    ["#c0392b", "required removal"],
  ];
  for (const [color, label] of items) {
    const span = document.createElement("span");
    const mark = document.createElement("i");
    mark.className = "swatch";
    mark.style.background = color;
    span.appendChild(mark);
    span.appendChild(document.createTextNode(label));
    legend.appendChild(span);
  }
  for (const cut of DATA.cuts) {
    const span = document.createElement("span");
    const mark = document.createElement("i");
    mark.className = "swatch";
    mark.style.background = colorOf(cut);
    span.appendChild(mark);
    span.appendChild(document.createTextNode(cut.label));
    legend.appendChild(span);
  }
}
draw();
fillIntro();
choose(selected);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    try:
        main()
    except (MediaError, CutError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc
