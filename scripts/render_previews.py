"""Render the fixture previews Tristan asked to watch. Writes only under out/previews/."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from video_transition.cuts import evaluate, nearest_frame, parse_request
from video_transition.media import MediaError, probe_file, read_pcm
from video_transition.preview import render_preview

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "previews"

# Watched first, in this order, ahead of the size of the disagreement.
FLAGGED = [
    "ai-agents-uh-after-mean",
    "ai-agents-restart-really-all",
    "semantic-similarity-uh-before-example",
    "ai-agents-kept-uh-language-model",
]


def main() -> None:
    results = json.loads((ROOT / "out" / "fixture-results.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    clips = {clip["id"]: clip for clip in manifest["clips"]}
    ordered = sorted(results, key=_order)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(ordered, start=1):
        clip = clips[row["id"]]
        path = ROOT / "fixtures" / clip["file"]
        origin = clip["raw_start_s"]
        tool = row["optimize"]["best"]
        tool_out = tool["outgoing_frame"]
        tool_in = tool["incoming_frame"]
        his_out = nearest_frame(clip["event_start_s"] - origin)
        his_in = nearest_frame(clip["event_end_s"] - origin)
        delta = row["comparison"]["best_delta_frames"]
        expected = [tool_out - his_out, tool_in - his_in]
        if list(delta) != expected:
            raise SystemExit(f"{row['id']}: stored delta {delta} is not tool minus the snapped interval {expected}")
        kept = str(row["kind"]).startswith("kept")
        info = probe_file(path)
        samples = np.frombuffer(read_pcm(path), dtype="<i2")
        source = {"path": info.path.resolve().as_posix(), "duration_seconds": info.duration_seconds}
        his_level = _level(samples, info.duration_seconds, source, his_out, his_in)
        prefix = f"{index:02d}-{row['id']}"
        rendered = []
        failures = []
        jobs = [("tool", tool_out, tool_in)]
        if not kept:
            jobs.append(("his", his_out, his_in))
        for label, out_frame, in_frame in jobs:
            destination = OUT / f"{prefix}-{label}.mp4"
            try:
                if destination.is_file() and destination.stat().st_size > 100_000:
                    rendered.append(destination.name)
                    print(f"kept {destination.name}", flush=True)
                else:
                    render_preview(path, destination, out_frame, in_frame)
                    rendered.append(destination.name)
                    print(f"wrote {destination.name}", flush=True)
            except MediaError as exc:
                failures.append(f"{label}: {exc}")
                print(f"FAILED {destination.name}: {exc}", flush=True)
        rows.append(
            {
                "index": index,
                "id": row["id"],
                "kind": row["kind"],
                "kept": kept,
                "flagged": row["id"] in FLAGGED,
                "delta": delta,
                "tool_frames": [tool_out, tool_in],
                "his_frames": [his_out, his_in],
                "tool_db": row["comparison"]["tool_louder_db"],
                "his_db": his_level,
                "files": rendered,
                "failures": failures,
            }
        )
    (OUT / "index.md").write_text(_index(rows), encoding="utf-8")
    failed = sum(len(row["failures"]) for row in rows)
    print(f"previews {sum(len(row['files']) for row in rows)} failed {failed}", flush=True)


def _order(row: dict) -> tuple:
    clip_id = row["id"]
    if clip_id in FLAGGED:
        return (0, FLAGGED.index(clip_id), 0, clip_id)
    delta = row["comparison"]["best_delta_frames"] or [0, 0]
    worse = max(abs(delta[0]), abs(delta[1]))
    kept = 1 if str(row["kind"]).startswith("kept") else 0
    return (1, kept, -worse, -sum(abs(part) for part in delta), clip_id)


def _level(samples, duration: float, source: dict, out_frame: int, in_frame: int):
    body = {"outgoing_end_s": out_frame / 24, "incoming_start_s": in_frame / 24}
    result = evaluate(samples, duration, parse_request(body, need_cut=True), source)
    best = result["best"]
    if best is None:
        return None
    value = best["measurements"]["louder_edge_db"]
    if value is None and any("digital silence" in note for note in best["warnings"]):
        return "silence"
    return value


def _db(value) -> str:
    if value == "silence" or value is None:
        return "silence" if value == "silence" else "unmeasured"
    if value <= -200:
        return "silence"
    return f"{value:.1f}"


def _delta(delta) -> str:
    return ", ".join(f"{part:+d}" for part in delta)


def _index(rows: list[dict]) -> str:
    lines = [
        "# Cut previews",
        "",
        "Each file is the fixture clip with one hard cut applied: two seconds of the kept picture and sound on either side of the join, audio and video on the same frame.",
        "",
        "`tool` is the best cut from the latest fixture run. `his` is the manifest interval snapped to the nearest frames. The frame delta is the tool minus that interval (outgoing, incoming). The louder edge is the louder of the 10 ms just before the outgoing cut and the 10 ms just after the incoming cut, in dBFS. The tool's number is the one stored by that run. His number is the same measurement on the snapped interval.",
        "",
        "The four flagged clips are first. Then the other removals, largest frame disagreement first. Then the other kept fillers, which he left in: only the tool's cut is rendered, and the second level is the filler interval.",
        "",
        "| | Clip | Kind | Delta | Tool dB | His dB | Files |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        mark = "flagged" if row["flagged"] else ""
        files = ", ".join(f"`{name}`" for name in row["files"])
        if row["failures"]:
            files = (files + "; " if files else "") + "failed: " + "; ".join(row["failures"])
        lines.append(
            f"| {mark} | `{row['id']}` | {row['kind']} | {_delta(row['delta'])} | "
            f"{_db(row['tool_db'])} | {_db(row['his_db'])} | {files} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
