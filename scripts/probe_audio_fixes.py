"""Score the silence tie-break and the neighbor protection separately. Audio only."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from video_transition.cuts import (
    _diverse,
    _feasible_pairs,
    _prepare,
    nearest_frame,
    optimize,
    parse_request,
)
from video_transition.media import probe_file, read_pcm
from video_transition.view import load_transcript

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner", Path(__file__).with_name("run_fixture_eval.py"))
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def old_key(pair, edges):
    out_db = float(edges.before[pair[0]])
    in_db = float(edges.after[pair[1]])
    if math.isnan(out_db) or math.isnan(in_db):
        return (1, math.inf, math.inf, pair[0], pair[1])
    louder = max(out_db, in_db)
    if math.isinf(out_db) and math.isinf(in_db):
        step = 0.0
    elif math.isinf(out_db) or math.isinf(in_db):
        step = math.inf
    else:
        step = abs(out_db - in_db)
    return (0, louder, step, pair[0], pair[1])


def louder_of(candidate):
    if candidate is None:
        return None
    value = candidate["measurements"]["louder_edge_db"]
    if value is None and any("digital silence" in note for note in candidate["warnings"]):
        return -200.0
    return value


def pack(result, ref_out, ref_in, naive_level):
    if result["best"] is None:
        return {"infeasible": result["infeasible"]}
    chosen = [result["best"], *result["alternatives"]]

    def delta(candidate):
        return (
            candidate["outgoing_frame"] - ref_out,
            candidate["incoming_frame"] - ref_in,
        )

    deltas = [delta(candidate) for candidate in chosen]
    nearest = min(deltas, key=lambda item: (max(abs(item[0]), abs(item[1])), abs(item[0]) + abs(item[1])))
    level = louder_of(result["best"])
    gain = None if naive_level is None or level is None else round(naive_level - level, 2)
    return {
        "best": deltas[0],
        "alts": deltas,
        "nearest": nearest,
        "level": level,
        "gain": gain,
        "both2": max(abs(deltas[0][0]), abs(deltas[0][1])) <= 2,
        "any2": any(max(abs(item[0]), abs(item[1])) <= 2 for item in deltas),
        "near_in": abs(nearest[1]) <= 2,
        "near_out": abs(nearest[0]) <= 2,
    }


def main() -> None:
    manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
    transcripts = {
        audio["id"]: load_transcript(ROOT / "fixtures" / audio["transcript"])
        for audio in manifest["audio"]
    }
    rows = []
    for clip in manifest["clips"]:
        origin = clip["raw_start_s"]
        path = ROOT / "fixtures" / clip["file"]
        info = probe_file(path)
        samples = np.frombuffer(read_pcm(path), dtype="<i2")
        words = transcripts[clip["recording"]].words
        ref_out = nearest_frame(clip["event_start_s"] - origin)
        ref_in = nearest_frame(clip["event_end_s"] - origin)
        source = {
            "path": info.path.resolve().as_posix(),
            "duration_seconds": round(info.duration_seconds, 3),
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "frame_rate": 24,
            "video": info.video is not None,
        }
        row = {"id": clip["id"], "kind": clip["kind"]}
        for protect in (False, True):
            windows = runner.build_windows(
                words, clip["event_start_s"], clip["event_end_s"], protect=protect
            )
            out_w = runner.to_clip(windows["outgoing"], origin, info.duration_seconds)
            in_w = runner.to_clip(windows["incoming"], origin, info.duration_seconds)
            req = runner.to_clip(windows["required"], origin, info.duration_seconds)
            protected = []
            for start, end in windows["protected"]:
                clipped = runner.to_clip((start, end), origin, info.duration_seconds)
                if clipped is not None and clipped[1] > clipped[0]:
                    protected.append(clipped)
            if out_w is None or in_w is None or req is None:
                row[protect] = {"infeasible": "window"}
                continue
            naive_out = nearest_frame(windows["required"][0] - origin)
            naive_in = nearest_frame(windows["required"][1] - origin)
            if naive_out / 24 > windows["required"][0] - origin:
                naive_out -= 1
            if naive_in / 24 < windows["required"][1] - origin:
                naive_in += 1
            from video_transition.cuts import evaluate

            naive = evaluate(
                samples,
                info.duration_seconds,
                parse_request(
                    {
                        "outgoing_end_s": round(naive_out / 24, 6),
                        "incoming_start_s": round(naive_in / 24, 6),
                        "constraints": {"required_removal_s": req},
                    },
                    need_cut=True,
                ),
                source,
            )
            naive_level = louder_of(naive["best"]) if naive["best"] else None
            body = {
                "outgoing_window_s": out_w,
                "incoming_window_s": in_w,
                "constraints": {"required_removal_s": req, "protected_speech_s": protected},
                "top_k": 5,
            }
            request = parse_request(body, need_cut=False)
            # New rank, the middle of the plateau.
            middle = optimize(samples, info.duration_seconds, request, source)
            # Old rank, earliest frame, on the same candidates.
            edges, _scale, limit, notes = _prepare(samples, info.duration_seconds)
            pairs, reason, _count = _feasible_pairs(request, limit, notes)
            if reason is not None or not pairs:
                earliest_result = {"best": None, "infeasible": reason or "no pairs", "alternatives": []}
            else:
                chosen = _diverse(sorted(pairs, key=lambda pair: old_key(pair, edges)), 5)
                earliest_result = optimize(samples, info.duration_seconds, request, source)
                # Rebuild the old order by evaluating each chosen pair.
                from video_transition.cuts import _pack

                best, alternatives = _pack(chosen, edges, _scale)
                earliest_result = {
                    "best": best,
                    "alternatives": alternatives,
                    "infeasible": None,
                }
            row[protect] = {
                "earliest": pack(earliest_result, ref_out, ref_in, naive_level),
                "middle": pack(middle, ref_out, ref_in, naive_level),
                "note": windows["note"],
                "neighbors": (windows["prev"], windows["next"]),
            }
            # middle above was computed before I overwrote things; it is fine.
        rows.append(row)

    removed = [row for row in rows if str(row["kind"]).startswith("removed")]
    print("best-both any-both nearest-in nearest-out | improved worse | gains")
    for protect in (False, True):
        for policy in ("earliest", "middle"):
            summaries = []
            for row in removed:
                block = row[protect]
                if "earliest" not in block:
                    summaries.append(None)
                    continue
                summaries.append(block[policy])
            feasible = [item for item in summaries if item and "best" in item]

            def worse(delta):
                return max(abs(delta[0]), abs(delta[1]))

            base = {
                row["id"]: row[False]["earliest"]
                for row in removed
                if "earliest" in row[False] and "best" in row[False]["earliest"]
            }
            improved = worse_n = 0
            lost_gain = 0
            for row in removed:
                block = row[protect]
                if "earliest" not in block or "best" not in block.get(policy, {}):
                    continue
                summary = block[policy]
                if summary.get("gain") is not None and summary["gain"] < 1:
                    lost_gain += 1
                if row["id"] not in base:
                    continue
                before = worse(base[row["id"]]["best"])
                after = worse(summary["best"])
                if after < before:
                    improved += 1
                elif after > before:
                    worse_n += 1
            both = sum(bool(item and item.get("both2")) for item in summaries)
            any2 = sum(bool(item and item.get("any2")) for item in summaries)
            near_in = sum(bool(item and item.get("near_in")) for item in summaries)
            near_out = sum(bool(item and item.get("near_out")) for item in summaries)
            print(
                f"  {policy} protect={protect}: {both} {any2} {near_in} {near_out} "
                f"of {len(summaries)} improved {improved} worse {worse_n} gain<1dB {lost_gain}"
            )
    print()
    for row in rows:
        print(f"== {row['id']} ({row['kind']})")
        for protect in (False, True):
            block = row[protect]
            if "earliest" not in block:
                print(f"   protect={protect} {block}")
                continue
            print(f"   protect={protect} neighbors={block['neighbors']} note={block['note']}")
            for policy in ("earliest", "middle"):
                summary = block[policy]
                if "best" not in summary:
                    print(f"      {policy}: {summary}")
                    continue
                print(
                    f"      {policy}: best {summary['best']} nearest {summary['nearest']} "
                    f"level {None if summary['level'] is None else round(summary['level'], 2)} "
                    f"gain {summary['gain']}"
                )


if __name__ == "__main__":
    main()
