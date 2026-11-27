"""One-off look at fixture events versus transcript words. Not part of the tools."""

from __future__ import annotations

import json
from pathlib import Path

from video_transition.view import load_transcript

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "fixtures" / "manifest.json").read_text(encoding="utf-8"))
transcripts = {}
for audio in manifest["audio"]:
    transcripts[audio["id"]] = load_transcript(ROOT / "fixtures" / audio["transcript"])
    raw = json.loads((ROOT / "fixtures" / audio["transcript"]).read_text(encoding="utf-8"))
    transcripts[audio["id"] + ":unmeasured"] = raw.get("unmeasured")

for clip in manifest["clips"]:
    words = transcripts[clip["recording"]].words
    start = clip["event_start_s"] - 0.8
    end = clip["event_end_s"] + 0.8
    nearby = [w for w in words if w.end >= start and w.start <= end]
    print("=" * 78)
    print(f"{clip['id']}  {clip['kind']}")
    print(f"  event {clip['event_start_s']:.3f} .. {clip['event_end_s']:.3f}  ({clip['event_end_s'] - clip['event_start_s']:.3f}s)")
    print(f"  {clip['note']}")
    for word in nearby:
        mark = ""
        if word.start < clip["event_end_s"] and word.end > clip["event_start_s"]:
            mark = "  OVERLAP"
        print(f"  {word.start:8.3f}-{word.end:8.3f}  {word.text}{mark}")
