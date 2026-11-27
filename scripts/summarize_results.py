"""Print a compact view of out/fixture-results.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "out" / "fixture-results.json").read_text(encoding="utf-8"))


def fmt(value):
    if value is None:
        return "  --"
    if value <= -100:
        return " sil"
    return f"{value:5.1f}"


for row in rows:
    comp = row.get("comparison") or {}
    ref = row["reference"]
    opt = row["optimize"]
    best = opt.get("best") if opt else None
    cut = ref.get("cut")
    manifest = row["manifest"]
    print("=" * 88)
    print(f"{row['id']}  {row['kind']}")
    print(f"  targets: {row['targets']}")
    if row.get("window_note"):
        print(f"  window: {row['window_note']}")
    print(f"  request out {row['request']['outgoing_raw']} in {row['request']['incoming_raw']} req {row['request']['required_raw']}")
    print(f"  manifest {manifest}  recovered {cut}  decision {ref.get('decision')} flank {ref.get('flank_score')} scores {ref.get('before_score')}/{ref.get('after_score')} jump {ref.get('jump_s')}")
    if best:
        print(
            f"  best {best['outgoing_raw_s']:.3f}..{best['incoming_raw_s']:.3f}  "
            f"edges {fmt(best['outgoing_edge_db'])}/{fmt(best['incoming_edge_db'])}  "
            f"louder {fmt(comp.get('tool_louder_db'))}  audio {best['audio']}  "
            f"pairs {opt['feasible_pairs']} quiet {opt['quiet_db']}"
        )
        alts = opt["alternatives"]
        if alts:
            shown = ", ".join(f"{item['outgoing_raw_s']:.2f}..{item['incoming_raw_s']:.2f}" for item in alts)
            print(f"  alts {shown}")
    else:
        print(f"  NO CANDIDATE {opt.get('infeasible')}")
    naive = (row.get("naive") or {}).get("best")
    ref_score = (row.get("reference_score") or {}).get("best")
    if naive:
        print(f"  naive {naive['outgoing_raw_s']:.3f}..{naive['incoming_raw_s']:.3f} louder {fmt(comp.get('naive_louder_db'))}")
    if ref_score:
        print(f"  refsc {ref_score['outgoing_raw_s']:.3f}..{ref_score['incoming_raw_s']:.3f} louder {fmt(comp.get('reference_louder_db'))}")
    print(
        f"  best {comp.get('placement')} {comp.get('best_delta_frames')}  "
        f"closest {comp.get('closest_placement')} {comp.get('closest_delta_frames')}  "
        f"inside {comp.get('reference_inside_window')}  vs naive {comp.get('versus_naive')}"
    )
