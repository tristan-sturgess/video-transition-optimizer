"""Numbers for the fixture report."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = json.loads((ROOT / "out" / "fixture-results.json").read_text(encoding="utf-8"))


def delta(row):
    return row["comparison"]["closest_delta_frames"], row["comparison"]["best_delta_frames"]


def frames(delta):
    if delta is None:
        return None
    return max(abs(delta[0]), abs(delta[1]))


def db(value):
    if value is None:
        return None
    return value


removed = [row for row in rows if row["kind"].startswith("removed")]
kept = [row for row in rows if row["kind"].startswith("kept")]
print(f"clips {len(rows)} removed {len(removed)} kept {len(kept)}")
print(f"elapsed total {sum(row.get('elapsed_s', 0) for row in rows):.3f}s max {max(row.get('elapsed_s', 0) for row in rows):.3f}")

for label, group in ("removed", removed), ("kept", kept):
    print("---", label)
    for limit, name in (1, "<=1"), (2, "<=2"), (3, "<=3"), (6, "<=6"):
        best = sum(1 for row in group if frames(row["comparison"]["best_delta_frames"]) <= limit)
        close = sum(1 for row in group if frames(row["comparison"]["closest_delta_frames"]) <= limit)
        print(f"  {name}: best {best}/{len(group)}  closest {close}/{len(group)}")
    quieter = sum(1 for row in group if row["comparison"]["versus_naive"] == "quieter")
    print(f"  quieter than naive {quieter}/{len(group)}")
    inside = sum(1 for row in group if row["comparison"]["reference_inside_window"])
    print(f"  manifest inside window {inside}/{len(group)}")

print("--- dB improvement (naive louder minus tool louder; positive means tool is quieter)")
gains = []
for row in rows:
    tool = row["comparison"]["tool_louder_db"]
    naive = row["comparison"]["naive_louder_db"]
    if tool is None or naive is None:
        continue
    gain = naive - tool  # both negative; if tool is -70 and naive is -40, gain = 30
    # wait: naive -50, tool -70: (-50) - (-70) = 20. Tool is quieter (more negative), gain positive. Yes.
    gains.append((gain, row["id"], tool, naive, row["kind"]))
gains.sort()
for gain, name, tool, naive, kind in gains:
    print(f"  {gain:6.1f} dB  tool {tool:7.1f}  naive {naive:7.1f}  {kind:22} {name}")

print("--- best vs closest detail removed")
for row in removed:
    best = row["comparison"]["best_delta_frames"]
    close = row["comparison"]["closest_delta_frames"]
    print(f"  {row['id']:42} best {best} closest {close} inside {row['comparison']['reference_inside_window']} {row['kind']}")
