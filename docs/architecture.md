# Architecture

This doc covers who does what, which tools are planned, the rules that are fixed, how the tools are implemented, and the decisions that are still open. The detail of how a cut is refined and scored is in [cut-optimization.md](cut-optimization.md). The build order is in [roadmap.md](roadmap.md).

## Scope

The project automates parts of a Riverside-style, transcript-driven editing workflow for talking-head and educational videos. An agent uses a word-level transcript to propose removing filler words, pauses, false starts, and repetition. Later it may remove larger sections, splice together the best parts of several takes, or insert graphics.

The hard part, and the focus of this project, is **cut quality**:

- Transcript timestamps can be off by hundreds of milliseconds.
- A cut in the wrong place clicks, or clips the start or end of a sound.
- An abrupt change in the speaker's face or head position can make a technically correct cut worse than leaving the material in.

## Roles

Editorial judgment is kept separate from cut optimization. This is the main design decision.

| Role | Responsible for |
| --- | --- |
| **Agent or user** | Decides what to keep and what to remove, whether an edit is worth making, and which candidate cut to apply. |
| **Tools** | Transcribe. Analyze the media around a proposed cut, search the permitted range for good cut points, and return ranked candidates with scores that can be explained. |
| **Renderer** | Takes the cuts that were explicitly chosen and renders the output. FFmpeg is the engine. Remotion is a possible later addition for generated graphics. |

The tools never edit the project, reject an edit, or make the final call. Given a result, the agent can:

- apply the best candidate
- apply one of the alternatives
- widen or narrow the search windows and try again
- ask for a preview
- leave the original material in
- carry out an edit the user asked for, even though it scored badly

The last one matters: an explicit request from the user to cut something must stay possible even when every candidate has a poor score.

## Planned tools

Command names are illustrative.

| Tool | Purpose | When |
| --- | --- | --- |
| `transcribe` | Word-level transcript with timestamps, keeping filler words and other disfluencies | Milestone 1 |
| `evaluate` | Score one specific cut exactly. Reports the audio score and the whole-frame and face scores together. | Milestone 1. Built. |
| `optimize` | Search the permitted windows and return the quietest cuts. Picture numbers on those cuts do not change the order. The result also lists every frame the search considered, with the level at its edge. | Milestone 1. Built. The agent still chooses whether to cut. |
| `match` | Search the same windows and return the closest-looking joins. The order is a provisional sum of gaze, mouth, expression, and head. The whole-frame score is reported and is not part of that order. The search does not read the audio. | Milestone 1. Built. The agent still chooses whether to cut. |
| `inspect` | Show the agent the audio level over any range of a recording, as an image and as text with exact times. See [Audio levels](#audio-levels). A contact sheet of the frames before and after a join is still to do. The review page shows those two frames to a person; it is not `inspect`. | Milestone 1 for audio. |
| `preview` | Render a short clip around one cut for a person to review, using the actual proposed audio and video cut points. | Milestone 1. Built. Two seconds of the kept picture and sound on either side of a hard cut. H.264 (ultrafast, CRF 18) and AAC. Candidate 0 is the best cut. The original is not shown beside the edit. |
| `render` | Apply a list of chosen cuts to the whole recording | Later |

```bash
video-transition transcribe recording.mp4 --output transcript.json
video-transition evaluate --request evaluate.json --output scored.json
video-transition optimize --request request.json --output candidates.json
video-transition match --request request.json --output picture.json
video-transition inspect recording.mp4 --transcript transcript.json --start 10.6 --end 11.6 --image view.png --table
video-transition preview --analysis candidates.json --candidate 0 --output preview.mp4
```

Previews and renders happen on demand, or for cuts the agent is unsure about. The search itself must not need to encode video for every candidate.

## Workflows

### Removing a filler word, pause, or sentence

This is the first workflow and the only one in Milestone 1.

1. The transcript supplies the words and their approximate times.
2. The agent picks the material to remove. It states which speech must be protected and how far each cut point may move.
3. `optimize` ranks the possible joins by the audio. `match` ranks the same joins by the picture. The two results are separate.
4. The agent chooses whether to cut and which candidate to use.
5. The renderer applies the decision.

### Splicing takes together (later)

Given several takes of the same material, the agent picks the best version of each section and joins them: take 1 for the first section, take 2 for the second, back to take 1 for the third, and so on.

1. Every take is transcribed.
2. The agent compares the transcripts, matches up the sections across takes, and chooses which take to use for each section.
3. For each change of take, the agent gives approximate handoff points in the outgoing take and the incoming take. `optimize` searches around them for the quietest join, and `match` for the closest picture.
4. The agent decides which joins to use, and the renderer assembles the result.

Most of this is already covered by the design. The optimizer takes its outgoing and incoming media separately, so a join between two files is the same operation as a removal within one. Matching sections across takes is editorial work the agent does from the transcripts, and needs no new tool.

What is different from removal within one file:

- **There is no shared timeline.** "Required removal" has no meaning between two files. The agent gives a window in each take instead.
- **The picture will usually jump.** The speaker's position and framing differ between takes, so the visual score will often be poor even for the best join. Joins will usually sit at a sentence boundary or a pause. The scores still rank the options, and the agent still decides.
- **The sound may differ between takes**: level, tone, background noise. Matching levels across the join may be needed. Find out by trying it.
- **The edit list and the renderer must handle several source files.**
- **Going to another take and coming back is two joins that have to be planned together.** Both affect how much of the inserted take is used, what dialogue survives, and the overall timeline. They cannot always be optimized one at a time.

### Scheduling a graphic that is already needed (later)

When an explanatory diagram or screenshot has a range of times where it could sensibly appear, the agent may schedule it to cover a visual jump that cannot be avoided. It should not add irrelevant graphics just to hide bad cuts. When the camera is covered by a graphic, the audio and video scores for that cut can be read independently.

## Fixed rules

These are settled. Everything else is open until it needs deciding.

- **The tools do not make editorial choices.** No acceptance threshold in any API, and no automatic accept or reject. Scores rank the feasible candidates; they do not decide whether to cut.
- **A feasible cut is always returned, however bad.** "No feasible candidate" is for contradictory constraints, unusable input, or not enough media. It is never used because the cut would be distracting.
- **Source media is never modified.** Keep the source and the list of edit decisions, so every edit can be undone and rendered again.
- **Hard constraints are hard.** Search windows and protected speech are never violated to get a better score. A better-looking video join does not justify cutting more speech.
- **Scores are explained and labeled uncalibrated.** Report separate audio, visual, and motion components along with the raw measurements, never a single unexplained number. Until scores have been compared with human judgments, they are not probabilities and not a universal measure of distraction.
- **Missing data is reported, not invented.** If a face was not detected or a measurement failed, the output says so. Errors are structured; a failure never produces a made-up low score.
- **Results are reproducible.** Output includes the source identity, the parameters used, and the algorithm or scoring version.
- **Video cuts are hard cuts by default.** Video crossfades and frame interpolation on a talking head tend to create ghosting and artifacts.

## Time and precision

Decimal seconds are a convenience for the API. Internally, positions should be exact: audio sample indices and video frame indices (or the media's own timestamps and timebase), so that repeated edits do not accumulate rounding error.

The sample recordings are all constant 24 fps with 44.1 kHz audio, so the first version can work in frame and sample indices and assume that format. It must verify the assumption per file and fail clearly if it does not hold. Variable frame rate, unreliable container seeking, and other formats are dealt with when a real source needs them.

## Implementation

- **Python, managed with `uv`.** The code is a library of small functions with a thin command-line program on top.
- **The agent uses the tools through the CLI.** Each tool is a command.
- **FFmpeg does the decoding and rendering**, through plain `ffmpeg` and `ffprobe` calls.
- **The whole-video render uses FFmpeg trim and concat**, driven by the list of chosen cuts.
- **The tools keep no state between calls.** Each call reads what it needs from the source files.

## Transcription

`transcribe` uses CrisperWhisper 2.0, not the Pro models. It keeps filler words, repetitions, and false starts, and it returns word timestamps. The published numbers behind that choice are in [transcription.md](transcription.md).

The default size is `large` (`nyralabs/CrisperWhisper2.0_large`). `--model` also accepts `medium`, `small`, and `turbo`. Comparing those sizes on the samples, for filler retention, timestamp error, and speed, comes later. So does running a smaller size on a long recording and a larger size on the short sections being edited. Milestone 1 runs `large` unless another size is asked for. See the [roadmap](roadmap.md#after-milestone-1).

The weights download from Hugging Face the first time a size is used. They are not part of this repository, and they stay under Nyra's own license.

The tool runs the PyTorch backend, which works on Windows and macOS. CUDA is used when PyTorch can see a GPU; otherwise the run is on CPU. CTranslate2 inference is limited to Linux with an NVIDIA GPU, which is why the tool does not use it.

Each file is checked with ffprobe before transcription. Audio must be 44.1 kHz mono. When the file has a video stream, that stream must be 1920×1080 at a constant 24 fps. Audio and video must both start at time 0, so that the first decoded sample and the first frame are the same instant. A different file is an error. The transcript is JSON: the verbatim text, and each word with a start and end in seconds. A time the model did not return is reported as missing. Nothing is filled in.

On the sample clips, fillers came back as their own tokens, written `[UM]` and `[UH]`. A longer stretch of the same recording also produced `[cough]`. Repeated words were kept. Punctuation stays attached to the word. Words the aligner cannot place stay in the transcript text and are listed under `unmeasured`, without a made-up time.

If this project is later turned into a commercial product, the model choice gets revisited then.

## Audio levels

`inspect` shows the agent the audio level over a range of a recording. It stands in for the volume graph in an editor. The agent starts from a word time in the transcript, looks at a few seconds around it, then narrows the range until it can name a cut point.

```bash
video-transition inspect recording.mp4 --transcript transcript.json --start 9 --end 14.5 --image view.png
video-transition inspect recording.mp4 --transcript transcript.json --start 10.6 --end 11.6 --image zoom.png --table
```

### What is measured

The level is the RMS of each 10 ms of audio, in dBFS. At 44.1 kHz, 10 ms is 441 samples exactly, so level number n starts at sample n × 441. A video frame is 1,837.5 samples, so frame starts do not fall on a level boundary. They are reported by frame number.

Each call decodes the whole audio track and measures all of it. That takes 0.15 to 0.4 s for the 4 to 6 minute samples, and a whole call takes about 1 s. No levels file is saved, so there is nothing to go stale. Seeking straight to the range was not used: it returned slightly different sample values than a full decode on the samples, for a reason that was not found. Revisit saving the levels if a much longer recording makes the decode slow.

Recordings differ a lot in level. In one raw sample, the level during words is near −45 dBFS and the level between them is near −68. Its loudest tenth of levels is above −40 dBFS; in one finished edit that figure is −18.5. So two things are taken from the whole recording, and both are printed:

- **The quiet level.** Halfway between the recording's 10th and 90th percentile levels. `--quiet-db` overrides it.
- **The level axis of the image.** It is the same at every zoom for one recording, so a pause never looks as tall as speech.

### What the agent gets

The text always has the words in the range with their transcript times, and two kinds of marks:

- **Quiet spans**: runs of 50 ms or more where every level is below the quiet level. Each has a letter, a start, an end, and its lowest point.
- **Dips**: the lowest points outside quiet spans that sit at least 6 dB below the level within 150 ms on each side. These are the least loud places where a filler runs straight into the next word.

`--image` draws the same range: the level, the words in a lane above it, the quiet spans as lettered bands, the dips as numbered triangles, and frame starts when the range is 3 s or less. `--table` prints one row per 10 ms with the level, the word, the mark, and any frame that starts in that row.

Every time drawn on the image is also printed as text. The image shows which mark matters, and the text gives its time. This follows from published tests of models reading charts: a plot is better than a list of numbers for seeing a shape ([Plots unlock time-series understanding in multimodal models](https://arxiv.org/abs/2410.02637)), reading a position back off an axis is off by about 3% of the axis ([PlotExtract](https://arxiv.org/abs/2503.12326)), and labeled marks let a model refer to a place in an image ([Set-of-Mark](https://arxiv.org/abs/2310.11441)).

Marks are measurements. They do not say where to cut. A quiet span can hold a quiet consonant or the end of a word.

### Wide ranges

A range that is too wide for full detail is still drawn or printed, with a warning that says what was left out and gives a narrower range to ask for. It is never an error.

- **Image.** The plot area is 1,410 pixels wide, so it can draw every level for ranges up to 14.1 s. Past that, each step drawn covers several levels and shows the highest one, so a short noise in a pause stays visible. Word labels and dips are left out. A whole recording drawn this way shows the long pauses and where the transcript has no words.
- **Table.** One row per 10 ms up to 300 rows, which is 3 s. Past that, each row covers several levels and gives their RMS, lowest, and highest.
- **Marks.** At most 26 quiet spans and 20 dips are listed, the longest and the deepest. The text says how many were left out.

Whether an agent can pick good cut points from these views has not been tested yet. That is the next open decision below.

## Building blocks

Candidates, not requirements. Add each one when a task needs it. In use so far: NumPy for the audio levels, Matplotlib for the `inspect` image, and MediaPipe Face Landmarker for expression and head pose. The landmarker model is downloaded on first use. OpenCV comes in with MediaPipe. `scripts/probe_faces.py` still counts Haar hits. `evaluate`, `optimize`, and `match` do not.

| Need | Candidates |
| --- | --- |
| Audio features | NumPy, SciPy, Librosa |
| Voice activity | Silero VAD |
| Frame similarity | scikit-image, OpenCV |
| Face landmarks and head pose | MediaPipe Face Landmarker, in use |
| Generated graphics | Remotion |

Keep three things separate in the code: search windows, hard constraints that protect speech, and scoring weights or configuration.

## Open decisions

None of these needs an answer today. Each has a point at which it will, and a current leaning. When one is decided, move the outcome into the relevant doc and delete the row.

| Decision | Current leaning | Decide when |
| --- | --- | --- |
| Whether audio cut points can sit between video frames | No. Milestone 1 cuts audio and video on the same frame-aligned points. `evaluate` rejects a time that is not a frame boundary. | If steps of one frame (42 ms) prove too coarse for clean audio |
| Audio fades at the join | None. Milestone 1 returns a hard cut. | When clicks are audible in previews |
| Score weights and normalization | The audio score is fixed: the louder 10 ms edge, scaled between the file's 10th and 90th percentile levels, plus the raw dB. Within 1 dB of the quietest edge, the rank uses the middle of that run. Whole-frame difference and SSIM are reported raw (`scores.visual` is 1 − SSIM). Gaze, mouth, and expression are `1 - exp(-sum(weight × delta²))` with every blendshape weight at 1. Head pose uses a 15° rotation reference and a translation reference of 3.5, both taken from the largest one-second moves in the fixture clips. None of them are weighted into the `optimize` rank. | When there are enough real cuts to compare against |
| How gaze, mouth, expression, and head become one order | `match` orders by their plain sum, lowest first. The sum is not reported as a score. A pair missing any of the four sorts after every pair that has all four, and is still returned. | Revisit when the baseline of hand-made cuts is in |
| Variable frame rate and other formats | Assume the sample format, verify it, fail clearly | When a source that differs turns up |
| Frame size for the landmarker | 320×180. The landmark model samples a 256×256 crop from the image it is given, and at this size that crop is enlarged. A larger decode would keep more detail and cost more time and memory. The whole-frame score stays at 160×90. | When a real cut shows the expression scores missing a change that a larger frame would catch, and the extra decode cost is known |
