"""Build the committed fixtures from the local samples.

Audio is the raw WAV, stored as FLAC. Each clip is a short stretch of the
raw video with five seconds of recording on either side of one event.
The clip's audio is that same stretch of the WAV, not the video's AAC.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAD_S = 5.0

RECORDINGS = {
    "ai-agents": {
        "wav": "samples/ai agents/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0001.wav",
        "video": "samples/ai agents/original/riverside_tristan_sturgess_raw-video-cfr_tristan_sturgess's _0001.mp4",
    },
    "client-project-scoping": {
        "wav": "samples/client project scoping/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0041.wav",
        "video": "samples/client project scoping/original/riverside_tristan_sturgess_raw-video-cfr_tristan_sturgess's _0041.mp4",
    },
    "hiden-context": {
        "wav": "samples/hiden context/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0037.wav",
        "video": None,
    },
    "reranking": {
        "wav": "samples/reranking/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0004.wav",
        "video": "samples/reranking/original/riverside_tristan_sturgess_raw-video-cfr_tristan_sturgess's _0004.mp4",
    },
    "semantic-similarity": {
        "wav": "samples/semantic similarity/original/riverside_tristan_sturgess_raw-audio_tristan_sturgess's _0006.wav",
        "video": "samples/semantic similarity/original/riverside_tristan_sturgess_raw-video-cfr_tristan_sturgess's _0006.mp4",
    },
}

# event_end is the end of the removal, or the end of a filler that was left in.
# Times are seconds in the raw recording.
CLIPS = [
    ("ai-agents-uh-after-mean", "ai-agents", 12.11, 13.89, "removed-filler-gap",
     "Removed [UH] between \"What does that even mean\" and \"My name's Tristan.\""),
    ("ai-agents-uh-before-achieve", "ai-agents", 48.49, 50.25, "removed-filler-gap",
     "Removed [UH] between \"take\" and \"to achieve.\""),
    ("reranking-um-uh-before-employees", "reranking", 120.30, 123.57, "removed-filler-gap",
     "Removed [UM] [UH] between \"things like\" and \"employees should coordinate.\""),
    ("semantic-similarity-uh-before-example", "semantic-similarity", 94.27, 95.52, "removed-filler-gap",
     "Removed [UH] between \"math with\" and \"For example.\""),
    ("ai-agents-um-that-first", "ai-agents", 27.72, 28.94, "removed-filler-glued",
     "Removed \"that first [UM]\", then the kept line \"Some that I like.\""),
    ("ai-agents-um-anything", "ai-agents", 64.32, 66.84, "removed-filler-glued",
     "Removed \"anything [UM]\", then \"all the model can.\""),
    ("reranking-uh-before-machine-learning", "reranking", 102.23, 103.99, "removed-filler-glued",
     "Removed [UH] between \"using\" and \"machine learning.\" An earlier [UH] in the same sentence was left in."),
    ("client-project-scoping-to-find-again", "client-project-scoping", 203.92, 206.90, "removed-filler-glued",
     "Removed \"[UM] to find [UH]\". The line before already ends in \"to find.\""),
    ("ai-agents-restart-really-all", "ai-agents", 55.50, 58.57, "removed-false-start",
     "Removed \"and that's really all that's\", then \"really all this is.\""),
    ("ai-agents-cutoff-h", "ai-agents", 123.31, 126.04, "removed-false-start",
     "Removed a cut-off word, \"the h- we.\""),
    ("ai-agents-restart-we-could", "ai-agents", 146.55, 149.55, "removed-false-start",
     "Removed \"we could say if you want if\", then \"we could tell the model.\""),
    ("semantic-similarity-restart-trucker", "semantic-similarity", 129.16, 133.56, "removed-false-start",
     "Removed \"that a truck is [UM]\", then \"a trucker is more like a person.\""),
    ("semantic-similarity-opening-truck", "semantic-similarity", 7.38, 8.90, "removed-false-start",
     "Removed a false start of the opening, \"truck?\", then the introduction."),
    ("reranking-opening-it-twice", "reranking", 18.20, 19.84, "removed-false-start",
     "Removed a false start of the opening, \"it twice?\", then the introduction."),
    ("ai-agents-kept-um-query", "ai-agents", 201.64, 201.92, "kept-filler-gap",
     "Left in [UM] in \"has a query [UM] and then we've built,\" with quiet on both sides."),
    ("ai-agents-kept-uh-one", "ai-agents", 30.58, 30.75, "kept-filler-glued",
     "Left in [UH] glued into \"are [UH] one that acts.\""),
    ("ai-agents-kept-uh-language-model", "ai-agents", 60.16, 60.38, "kept-filler-glued",
     "Left in [UH] glued into \"is that [UH] a language model.\""),
    ("reranking-kept-um-twenty-days", "reranking", 267.18, 267.40, "kept-filler-gap",
     "Left in [UM] in \"a document that said [UM] employees get twenty days,\" with quiet on both sides."),
    ("reranking-kept-uh-doesnt", "reranking", 249.26, 249.46, "kept-filler-glued",
     "Left in [UH] inside a repeated word: \"doesn't [UH] doesn't semantic search.\""),
    ("client-project-scoping-kept-uh-simpler", "client-project-scoping", 187.90, 188.13, "kept-filler-glued",
     "Left in [UH] glued into \"over the top [UH] that's much simpler.\""),
    ("semantic-similarity-kept-um-process", "semantic-similarity", 45.68, 45.88, "kept-filler-glued",
     "Left in [UM] glued into \"using [UM] a process called embedding.\""),
    ("ai-agents-aside-cough", "ai-agents", 214.12, 227.52, "removed-aside",
     "Removed about 13 seconds. A cough is at the start, then an aside about what makes an agent."),
    ("semantic-similarity-aside-vectors", "semantic-similarity", 60.96, 74.30, "removed-aside",
     "Removed a restated paragraph about vectors, about 13 seconds."),
]


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(proc.stderr.strip() or f"command failed: {cmd[0]}")


def duration_of(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    return float(proc.stdout.strip())


def encode_flac(recording: str, src: Path, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"flac exists {dest.name}", flush=True)
        return
    print(f"flac {recording}", flush=True)
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src),
        "-c:a", "flac", "-compression_level", "8",
        str(dest),
    ])


def extract_clip(video: Path, wav: Path, dest: Path, start: float, end: float) -> None:
    run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video), "-i", str(wav),
        "-filter_complex",
        (
            f"[0:v]trim=start={start:.6f}:end={end:.6f},setpts=PTS-STARTPTS,fps=24[v];"
            f"[1:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a]"
        ),
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-pix_fmt", "yuv420p",
        "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "1",
        "-movflags", "+faststart",
        str(dest),
    ])


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    audio_dir = ROOT / "fixtures" / "audio"
    clip_dir = ROOT / "fixtures" / "clips"
    audio_dir.mkdir(parents=True, exist_ok=True)
    clip_dir.mkdir(parents=True, exist_ok=True)

    if phase in {"all", "flac"}:
        for recording, paths in RECORDINGS.items():
            encode_flac(recording, ROOT / paths["wav"], audio_dir / f"{recording}.flac")
        print("flacs done", flush=True)

    if phase not in {"all", "clips"}:
        return

    catalog = []
    for clip_id, recording, event_start, event_end, kind, note in CLIPS:
        paths = RECORDINGS[recording]
        video = ROOT / paths["video"]
        wav = ROOT / paths["wav"]
        raw_duration = duration_of(wav)
        start = max(0.0, round(event_start - PAD_S, 3))
        end = min(raw_duration, round(event_end + PAD_S, 3))
        dest = clip_dir / f"{clip_id}.mp4"
        print(f"clip {clip_id} {start:.3f}-{end:.3f}", flush=True)
        extract_clip(video, wav, dest, start, end)
        catalog.append({
            "id": clip_id,
            "file": f"clips/{clip_id}.mp4",
            "recording": recording,
            "source_video": paths["video"],
            "source_wav": paths["wav"],
            "raw_start_s": start,
            "raw_end_s": round(end, 3),
            "event_start_s": event_start,
            "event_end_s": event_end,
            "kind": kind,
            "note": note,
        })

    audio = []
    for recording, paths in RECORDINGS.items():
        audio.append({
            "id": recording,
            "file": f"audio/{recording}.flac",
            "transcript": f"audio/{recording}.json",
            "source_wav": paths["wav"],
        })
    manifest = {
        "pad_s": PAD_S,
        "audio": audio,
        "clips": catalog,
    }
    (ROOT / "fixtures" / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(catalog)} clips", flush=True)


if __name__ == "__main__":
    main()
