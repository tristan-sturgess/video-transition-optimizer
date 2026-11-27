import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
summary = json.loads((ROOT / "out" / "video-summary.json").read_text(encoding="utf-8"))
print("REMOVED")
his_mads = []
best_mads = []
for row in summary["removed"]:
    if row.get("missing"):
        print("MISSING", row["id"])
        continue
    gap = round(row["manifest_ssim"] - row["best_ssim"], 4)
    mad_gap = round(row["manifest_mad"] - row["best_mad"], 3)
    print(
        f"{row['id']} his {row['manifest_ssim']:.4f}/{row['manifest_mad']:.2f} "
        f"best {row['best_ssim']:.4f}/{row['best_mad']:.2f} "
        f"gap {gap:+.4f} mad {mad_gap:+.2f} d {row['best_delta_frames']} "
        f"near {row['near_count']} closer {row['smoothest_is_closer']} "
        f"sm {row['smoothest_delta']} ss {row['smoothest_ssim']:.4f}"
    )
    his_mads.append(row["manifest_mad"])
    best_mads.append(row["best_mad"])
    print(f"  adj {row.get('adjacent')}  1s {row.get('one_second')}")
    returned = row["returned"]
    ssims = [item["ssim"] for item in returned if item["ssim"] is not None]
    mads = [item["mad"] for item in returned if item["mad"] is not None]
    print(
        f"  returned ssim {min(ssims):.4f}-{max(ssims):.4f} "
        f"mad {min(mads):.2f}-{max(mads):.2f} n {len(returned)}"
    )
print("KEPT")
for row in summary["kept"]:
    print(
        row["id"],
        "best",
        row["best_ssim"],
        row["best_mad"],
        "manifest",
        row["manifest_ssim"],
        row["manifest_mad"],
    )
print("mad his", min(his_mads), max(his_mads))
print("mad best", min(best_mads), max(best_mads))
