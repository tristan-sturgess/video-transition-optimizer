# Roadmap

What to build first, what comes later, and how to tell whether it works.

Only Milestone 1 is planned in detail. Everything after it is a rough order, to be revisited once Milestone 1 has shown what actually matters.

## Milestone 1: audio-only proof of concept

**Goal:** take one real filler word in a sample recording from transcript to a reviewable cut. The agent gets a transcript, picks the filler, gets a better cut than the raw transcript timestamps would give, and a person can watch and listen to the result.

Transcription is part of this milestone because everything else is built on timestamps, and there are no timestamps without a transcript.

### What to build

1. **Transcribe.** Produce a word-level transcript with timestamps that keeps filler words and other disfluencies. Save it as a file the agent can read.
2. **Show the audio.** Give the agent the signal level around a timestamp, so it can see where a sound actually starts and ends. This replaces looking at the volume graph in an editor.
3. **Refine a cut.** Given the range to remove and how far each cut point may move, find quieter cut points and return a few candidates with their audio measurements (`optimize`), and separately find the closest-looking joins (`match`). Score one specific cut on the audio and the picture together (`evaluate`).
4. **Preview.** Render a short clip around the cut, with video and audio, so the result can be reviewed.
5. **Try it on real cuts.** Run a handful of filler words from the samples through the tools and compare the result with cutting at the raw transcript timestamps.

### Simplifications for now

- One recording, removal only. No joining of takes.
- Audio analysis based on signal level. Add other audio features only when a real cut shows the need.
- Audio and video are cut at the same points, on video frame boundaries.
- The sample format is assumed (constant 24 fps, 44.1 kHz mono) and verified per file.
- Brute-force search.

### Not in Milestone 1

- Motion trajectories. Whole-frame difference, blendshape scores (gaze, mouth, expression), and head pose are measured. `optimize` does not use them for its rank. `match` orders by a provisional sum of the four face scores. A contact sheet in `inspect` is not built yet.
- Split audio/video edits
- Rendering a whole edited video from a list of cuts
- Automatic editorial planning: the agent choosing what to cut across a whole video without being asked
- A graphical editor, video generation, model training
- Comparing CrisperWhisper 2.0 sizes, or running a smaller model on a long recording and a larger one on short sections

### First tasks

1. Run CrisperWhisper 2.0 on one sample. Check that fillers show up, and see how far the word timestamps are from the real sound boundaries. The model choice and the published numbers are in [architecture.md](architecture.md#transcription) and [transcription.md](transcription.md).
2. Decode a small window of audio precisely and compute the signal level over time.
3. Decide how to show that to the agent, by trying it.
4. `optimize`, `evaluate`, and `match` are built, with the hard constraints (required removal, protected speech, windows).
5. `preview` is built. It renders one hard cut: two seconds of the kept picture and sound on either side, audio and video on the same frame, H.264 and AAC. Candidate 0 is the best cut. The original is not shown beside the edit.
6. Collect a handful of real cuts from the samples and compare naive cuts with optimized ones, by score and by ear.
7. Before expanding the scope, report what was learned: measured speed, the cases where the ranking was wrong, and the next most valuable improvement.

Write down the request and response format once `evaluate` and `optimize` exist. Do not design it in detail beforehand.

### Done when

An agent can take a sample recording, get a transcript with timestamped fillers, ask for scored candidate cuts for one of them, inspect or preview the result, and decide what to do with it. The same input gives the same candidates every time. No tool makes the editorial choice for the agent.

## After Milestone 1

In rough order. Reorder freely based on what Milestone 1 shows. Each item is described in [cut-optimization.md](cut-optimization.md) or [architecture.md](architecture.md).

1. **Whole-video render.** Apply a list of chosen cuts to a full recording with FFmpeg trim and concat, keeping the source and the edit list so every edit can be undone and rendered again. Pull this forward as soon as single cuts are good enough to want a full edit.
2. **Basic video scoring.** Downscaled frame difference and SSIM are in `evaluate`, `optimize`, and `match`, along with gaze, mouth, expression, and head pose. `match` orders by a provisional sum of the four face scores. Still to do: a contact sheet of frames in `inspect`, and a picture order checked against the hand-made cuts.
3. **Perceptual improvements.** Motion-aware scoring, and tuning the blendshape weights and the pose references against human preferences. Voice activity detection, protected phoneme boundaries, and a limited set of audio fades.
4. **Split edits.** Jointly optimized separate audio and video cut points for removals within one source. Reports the agent can read that state the exact timeline mapping.
5. **Splicing takes together.** The agent picks the best version of each section from several takes of the same material, and the tools find the best points to cut between them. See [the workflow](architecture.md#splicing-takes-together-later). Testing this needs sample recordings with more than one take of the same video.
6. **Wider workflows.** Editorial planning by the agent across a whole video, and optional Remotion graphics.

One optimization, separate from that order: measure CrisperWhisper 2.0 large, medium, small, and turbo on the samples, for filler retention, timestamp error, and speed. A smaller model on a long recording, then a larger model on the short sections being edited, is a possible use of that measurement. Milestone 1 runs one size.

## Testing and evaluation

### Using the samples

The samples include the hand-made final edits, so they show which cuts were actually made and where. The scripts in [scripts/](../scripts/README.md) line a finished edit up against its raw recording, build the committed clips from the spans that were chosen, and compare the tools with those cuts. Adding a recording or a clip follows [the add-fixture skill](../.agents/skills/add-fixture/SKILL.md). `fixtures/` is the set used for Milestone 1.

Each finished edit is a re-encoded 1920×1080 24 fps file with a fixed crop of the raw frame, the same crop for the whole file: 1.20× on ai-agents and client-project-scoping, 1.30× on reranking, and 1.40× on semantic-similarity. A final frame does not match a raw frame until that crop is undone. After it is, frames inside a shot match at a correlation of about 0.98 to 0.99. Pinning a cut to a raw frame is where that match switches from the outgoing shot to the incoming one. Of the 117 removals measured across the four edits, 66 pinned to one frame and 51 to a short range, mostly where the speaker is still and neighbouring frames match equally well. See `measure_finished_cuts.py` in [scripts/README.md](../scripts/README.md).

### Cases to cover

Add each case when the feature it tests exists.

Milestone 1:

- A filler word with a silent gap around it: the audio candidate moves to a quieter join.
- A word timestamp that is 100 to 300 ms off: the search finds the real acoustic boundary.
- Contradictory windows or a broken source: a structured error comes back, never a made-up low score.
- A window where the quietest audio and the closest picture are different pairs: each command returns its own ranking.
- A frame with no detectable face: the pair is returned with that side named and the scores left empty.

Later:

- One candidate with a large change in head angle and one with a small change: face-aware mode ranks the smoother one higher.
- Similar backgrounds but an abrupt face rotation: face-aware metrics catch it.
- An intentional switch of camera angle: the `continuity` score may be high, but it must not block the agent's edit.
- A source with no detectable face: the tool degrades gracefully and reports the missing measurements.
- Different or variable frame rates, sample rates, mono and stereo, long keyframe intervals: timestamps and rendered cuts stay correct.
- A split edit within one source that removes equal durations at different positions: sync is verified before and after, and the temporary mismatch stays within its bound.

### What to measure

- **Usefulness.** On real cuts, do the top candidates include one the user prefers over the naive transcript-timestamp cut?
- **Ranking.** Agreement with a small blind human assessment of how jumpy pairs of cuts sound and look. Include clean cases, hard cases, and false positives.
- **Safety.** Protected speech survives. No unexpected lip-sync drift or shift in timing. Original files are untouched.
- **Speed.** Analysis time, broken down by window length, resolution, codec, and face-analysis mode. Separate the cost of extracting features from the cost of comparing candidates.
- **Reproducibility.** The same inputs and settings give the same recommendations, and rendering produces the cut that was specified.

Scores stay explicitly provisional until these measurements support a calibration.
