import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / "out" / "face-summary.json").read_text(encoding="utf-8"))
print("headline", json.dumps(summary["headline"], indent=2))
adj = []
one = []
for row in summary["removed"]:
    if row.get("missing"):
        print("MISSING", row["id"])
        continue
    gap = round(row["manifest_ssim"] - row["best_ssim"], 4)
    print(
        f"{row['id']} his {row['manifest_ssim']:.4f}/{row['manifest_mad']:.2f} "
        f"best {row['best_ssim']:.4f}/{row['best_mad']:.2f} frame {row['best_frame_ssim']} "
        f"gap {gap:+.4f} d {row['best_delta_frames']} near {row['near_count']} "
        f"closer {row['smoothest_is_closer']} sm {row['smoothest_delta']} "
        f"ss {None if row['smoothest_ssim'] is None else round(row['smoothest_ssim'], 4)}"
    )
    a = row.get("adjacent") or {}
    s = row.get("one_second") or {}
    print(f"  adj {a}  1s {s}")
    if a.get("median") is not None:
        adj.append(a["median"])
    if s.get("median") is not None:
        one.append(s["median"])
        one.append(s["min"])
    returned = row["returned"]
    vals = [item["face_ssim"] for item in returned if item["face_ssim"] is not None]
    print(f"  returned {min(vals):.4f}-{max(vals):.4f}")
print("KEPT")
for row in summary["kept"]:
    print(row["id"], row["best_face_ssim"], row["best_face_mad"], "span", row["manifest_ssim"], row["manifest_mad"])
    print(" ", row["adjacent"], row["one_second"])
print("adj medians", min(adj), max(adj))
print("1s mins", min(one), "max of those", max(one))
