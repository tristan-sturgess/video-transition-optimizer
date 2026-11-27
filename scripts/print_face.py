import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / "out" / "face-summary.json").read_text(encoding="utf-8"))
print("headline", json.dumps(summary["headline"], indent=2))
for row in summary["removed"]:
    if row.get("missing"):
        print("MISSING", row["id"])
        continue
    print(
        f"{row['id']} his {row['manifest_expression']:.4f} "
        f"best {row['best_expression']:.4f} "
        f"gaze {row.get('manifest_gaze')} -> {row.get('best_gaze')} "
        f"mouth {row.get('manifest_mouth')} -> {row.get('best_mouth')} "
        f"d {row['best_delta_frames']} near {row['near_count']} "
        f"closer {row['smoothest_is_closer']}"
    )
print("KEPT")
for row in summary["kept"]:
    print(
        row["id"],
        "best",
        row.get("best_expression"),
        row.get("best_gaze"),
        row.get("best_mouth"),
        "manifest",
        row.get("manifest_expression"),
    )
