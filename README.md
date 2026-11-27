# Video Transition Optimizer

Tools that let a coding agent (such as Claude Code) do basic, transcript-driven video editing on talking-head recordings: remove filler words, pauses, and mistakes, and place each cut where it is least noticeable.

**Status:** Milestone 1 has started. `transcribe` writes a word-level verbatim transcript. `inspect` shows the audio level over any range of a recording. `evaluate` scores one frame-aligned cut on the audio and the picture. `optimize` searches the allowed windows for quieter cut points. `match` searches the same windows for the closest-looking joins, without reading the audio. `preview` renders two seconds of a cut on either side of the join.

**License:** [PolyForm Noncommercial 1.0.0](LICENSE). The project can be shared publicly. Commercial use of the software needs a separate license from the copyright holder.

## Setup

Setup below was run on Windows. macOS setup is still to do.

`uv`, `ffmpeg`, and `ffprobe` need to be on `PATH`. On this machine they already were. On a new Windows machine:

- Install uv: <https://docs.astral.sh/uv/getting-started/installation/>
- Install FFmpeg: `winget install Gyan.FFmpeg`, then open a new terminal. `ffmpeg -version` and `ffprobe -version` should both print a version.

From this directory:

```bash
uv sync
```

`uv sync` creates `.venv` and installs the Python dependencies, including PyTorch, CrisperWhisper, NumPy, Matplotlib, and MediaPipe. It is safe to run again. On Windows it installs the CUDA 12.8 build of PyTorch, so an NVIDIA GPU is used when the driver can see one. The same build runs on CPU when there is no GPU.

The first `evaluate`, `optimize`, or `match` on a video downloads the Face Landmarker model (about 4 MB) into the user cache at `~/.cache/video-transition/face_landmarker.task`. The file is not part of the repository. A later run reuses it.

The first transcription downloads CrisperWhisper 2.0 large from Hugging Face into the Hugging Face cache on this machine (usually under the user home directory, not in this repo). The weights are not part of the repository. They remain under the Nyra Health non-commercial research license, separate from the license on this code.

## Transcribe

```bash
uv run video-transition transcribe "path/to/recording.wav" --output out/transcript.json
```

`out/` is gitignored. The command accepts the sample `.wav` and `.mp4` files. It checks the file with ffprobe and exits with an error if the audio is not 44.1 kHz mono, if a video stream is not 1920×1080 at a constant 24 fps, or if either does not start at time 0.

The default model is CrisperWhisper 2.0 large. `--model` accepts `medium`, `small`, or `turbo`. The transcript is verbatim: filler words are kept (written `[UM]`, `[UH]`, and similar), repeated words are kept, and each word has a start and an end in seconds. A time the model does not return is listed under `unmeasured` and left empty.

## Inspect

```bash
uv run video-transition inspect "path/to/recording.mp4" --transcript out/transcript.json --start 9 --end 14.5 --image out/view.png
uv run video-transition inspect "path/to/recording.mp4" --transcript out/transcript.json --start 10.6 --end 11.6 --image out/zoom.png --table
```

`inspect` shows the audio level over a range of a recording, so an agent can see where a sound actually starts and ends. Times are seconds in the recording, the same as in the transcript. Leave out `--start` and `--end` to cover the whole recording.

It prints the words in the range, the quiet spans, and the dips (the lowest points between sounds), each with its time. `--image` also draws the range to a PNG. `--table` also prints the level as numbers, one row per 10 ms, with the video frame that starts in each row.

The image draws every 10 ms level for ranges up to 14.1 s, and the table has one row per 10 ms up to 3 s. A wider range still works. The output then says what was left out and which narrower range to ask for.

The level counted as quiet is taken from the recording itself and printed. `--quiet-db` sets it by hand. More detail is in [docs/architecture.md](docs/architecture.md#audio-levels).

## Evaluate, optimize, and match

```bash
uv run video-transition optimize --request out/request.json --output out/candidates.json
uv run video-transition match --request out/request.json --output out/picture.json
uv run video-transition evaluate --request out/evaluate.json --output out/scored.json
```

All three read a JSON request and write a JSON result outside `samples/`. The request names one source file. A second, different file is refused: Milestone 1 only removes a range inside one recording.

`optimize` and `match` search two windows for a cut that removes a required range and does not cut into protected speech. `evaluate` scores the one cut the request names. Audio and video use the same cut, and it has to fall on a frame boundary (1/24 s). A time between frames is an error; the message gives the nearest frame.

`optimize` ranks cuts by the RMS level of the 10 ms just before the outgoing cut and the 10 ms just after the incoming cut. The rank uses the louder of those two edges, which is the sound the join still touches. A cut through silence ranks first. When several cuts are within 1 dB of that quietest edge, the one nearest the middle of that stretch is used, not the earliest frame. Cuts at least three frames apart are returned, up to `top_k` (default 5), so a long silence does not come back as the same cut repeated. The audio score maps that louder edge between the file's 10th and 90th percentile levels, from 0 toward quiet to 1 toward loud. It is labeled uncalibrated.

The same result lists every frame the search considered, under `considered`. Each outgoing frame has the level of the 10 ms before it, and each incoming frame has the level of the 10 ms after it. Digital silence is `edge_db` null with `silence` true. An edge that is not in the file is `edge_db` null with `unmeasured` true. The recording's quiet level is in `recording_levels`. The list does not apply a threshold.

`match` uses the same windows and the same hard constraints, and it does not read the audio. It reads each needed frame once, scores every feasible pair, and returns pairs at least three frames apart. The order is a provisional sum of `scores.gaze`, `scores.mouth`, `scores.expression`, and `scores.head`. That sum is not written out as a score. `order` on the result is `provisional`. The whole-frame `scores.visual` is reported and is not part of the order. A pair whose face could not be read keeps those scores null, names the missing side, and is still returned. Optional `outgoing_frames` and `incoming_frames` on the request restrict the search. Each entry needs a `frame`; other fields are ignored, so a filtered `considered` list can be passed in as it is. The lists cannot bring back a frame the windows or the protected speech already rule out. `optimize` ignores the lists.

When the source has video, each cut from `optimize` or `evaluate` also reports the whole frame on either side of the join, scaled to 160×90: the mean absolute RGB difference, SSIM of the luma, and `scores.visual` as 1 minus that SSIM. The same two frames, scaled to 320×180, go through MediaPipe Face Landmarker. `scores.gaze`, `scores.mouth`, and `scores.expression` are blendshape differences, and `scores.head` is the rotation and translation of the face. Lower means more alike. If either frame has no face, those scores are left unmeasured. `"detail": ["blendshapes", "landmarks"]` on the request adds the per-coefficient deltas and the landmark points. `match` reports the same picture numbers. There is no combined score. A file with no video leaves the picture unmeasured on `optimize` and `evaluate`; `match` refuses it. Motion is still unmeasured. The detail is in [docs/cut-optimization.md](docs/cut-optimization.md#milestone-1-request-and-response).

A loud cut is still returned when it is the best one the windows allow. The tools do not accept or reject the edit. No feasible cut means the windows, the required removal, and the protected speech cannot be satisfied together, or the file does not cover them. It does not mean the cut would sound bad.

```json
{
  "source": "fixtures/clips/ai-agents-uh-after-mean.mp4",
  "outgoing_window_s": [4.7, 5.2],
  "incoming_window_s": [6.4, 6.9],
  "constraints": {
    "required_removal_s": [5.2, 6.4],
    "protected_speech_s": [[4.2, 4.55]]
  },
  "top_k": 5
}
```

`evaluate` uses the same fields and adds `outgoing_end_s` and `incoming_start_s`. Those times have to be frame boundaries. The result's `outgoing_frame` and `incoming_frame` are the exact positions; the seconds are those frames divided by 24.

`preview` plays one of those cuts. It writes a short mp4 of the recording with that range removed: a hard cut, audio and video on the same frame, with two seconds of what stays on either side (less at the ends of the file). Candidate 0 is the first cut in the result. There is no fade, and the original is not shown beside the edit. A `match` result plays the same way, because the frame fields match.

```bash
uv run video-transition preview --analysis out/candidates.json --candidate 0 --output out/preview.mp4
```

To watch a scored cut, with the uncut stretch beside the best cut, the level marks, the two frames at the join, and every score, pass the result of `optimize` or `evaluate`:

```bash
uv run python scripts/review_page.py --analysis out/candidates.json --transcript out/transcript.json
```

That writes `out/review/candidates/index.html`. The page does not search or score. It reads the result. Open the HTML file in a browser. How an agent should do this is in [.agents/skills/review-cut/SKILL.md](.agents/skills/review-cut/SKILL.md).

## Why

Riverside lets you delete a filler word by selecting it in the transcript, but the cut it makes is often slightly off: a bit of sound is left behind, or the join is distracting. Fixing these by hand takes no special skill:

1. Look at the audio level around the cut and move the cut to where the sound actually ends.
2. Watch the result and check that the join is not distracting: no sudden jump in the picture, no odd-sounding audio.
3. If no good cut exists, leave the material in.

This project gives an agent the tools to do the same steps.

## How it is meant to work

1. **Transcribe** the recording word by word, with timestamps, keeping filler words and other disfluencies.
2. **The agent chooses** what to remove, using the transcript.
3. **Tools refine each cut.** Transcript timestamps are only approximate, so the tools search the audio and the picture around each proposed cut separately and return both rankings.
4. **The agent decides** whether to apply the best cut, try another, or leave the material in.
5. **Render** the chosen cuts. Source files are never modified.

The first milestone has two searches. `optimize` ranks cuts from the audio and reports the picture beside that rank. `match` ranks cuts from the picture and leaves the audio unread. Motion comes after.

A later goal is splicing takes together: given several takes of the same video, the agent picks the best version of each section and the tools find the best points to cut from one take to the next.

## Approach

Keep it simple and get a proof of concept working quickly. Decisions are put off until they have to be made; the open ones are listed in [docs/architecture.md](docs/architecture.md#open-decisions).

## Docs

| Doc | Contents |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Working rules for coding agents |
| [docs/architecture.md](docs/architecture.md) | Roles, planned tools, workflows, fixed rules, implementation choices, open decisions |
| [docs/transcription.md](docs/transcription.md) | Which transcription measurements matter, and published results for the models that were compared |
| [docs/cut-optimization.md](docs/cut-optimization.md) | How a cut is refined and scored: constraints, audio and video analysis, split edits, search |
| [docs/roadmap.md](docs/roadmap.md) | Milestone 1, what comes later, tests and success criteria |

## Samples

`samples/` holds five real recordings, one folder each. They are the test material for the project.

```text
samples/<recording>/
  <final edit>.mp4          the finished video, after filler words and mistakes were cut by hand
  original/
    ...raw-video-cfr....mp4 the recording before any editing
    ...raw-audio....wav     the raw audio track
    <name>.txt              the transcript Riverside produced
```

| Folder | Raw length | Final length |
| --- | ---: | ---: |
| `ai agents/` | 4:12 | 2:58 |
| `client project scoping/` | 5:26 | 4:31 |
| `hiden context/` | 5:45 | no final edit |
| `reranking/` | 5:44 | 4:19 |
| `semantic similarity/` | 2:32 | 1:45 |

Format, the same for every file: 1920×1080 H.264 video at a constant 24 fps, 44.1 kHz mono audio (AAC in the videos, 16-bit PCM in the WAV files).

The Riverside transcripts have a timestamp per paragraph only, and the text is cleaned up: no "um"s, though some repeated words remain. They are useful for reading what was said, but not for placing cuts.

The media files total about 1 GB, so `samples/` is ignored by git.

## Fixtures

`fixtures/` is the subset kept in git. A fresh clone can run the tools on it without the full recordings.

`fixtures/audio/` has the five raw tracks as FLAC, and a word-level transcript of each file beside it. The FLAC decodes to the same samples as the WAV in `samples/`. The transcript times are times in that file.

`fixtures/clips/` has 23 short excerpts of the raw video. Each one is a cut the finished edit made, or a filler the edit left in, with five seconds of the recording on either side. The picture is re-encoded, so the frames are not the original pixels. The audio is the matching stretch of the WAV, so a level measured on the clip is the same measurement as on the full track. Time inside a clip starts at 0. `fixtures/manifest.json` records where that stretch sits in the raw recording, and what was removed or left in.

`hiden context` has a track and a transcript, and no clips. It has no finished edit, so there is no record of which cuts were made.

The scripts that built this set are indexed in [scripts/README.md](scripts/README.md). Adding a recording or a clip follows [.agents/skills/add-fixture/SKILL.md](.agents/skills/add-fixture/SKILL.md).
