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
| `evaluate` | Score one specific cut exactly | Milestone 1, audio only |
| `optimize` | Search the permitted windows and return ranked candidate cuts | Milestone 1, audio only |
| `inspect` | Show the agent what a cut looks like: audio levels around the proposed cut points, numeric diagnostics, and later a contact sheet of the frames before and after the join | Milestone 1 for audio, frames later |
| `preview` | Render a short clip around one cut for a person to review, using the actual proposed audio and video cut points, including any fades. Ideally shows the original and the edited version for comparison. | Milestone 1 |
| `render` | Apply a list of chosen cuts to the whole recording | Later |

```bash
video-transition transcribe recording.mp4 --output transcript.json
video-transition evaluate --request evaluate.json --output scored.json
video-transition optimize --request request.json --output candidates.json
video-transition inspect --analysis candidates.json --candidate 0 --output contact.png
video-transition preview --analysis candidates.json --candidate 0 --output preview.mp4
```

Previews and renders happen on demand, or for cuts the agent is unsure about. The search itself must not need to encode video for every candidate.

## Workflows

### Removing a filler word, pause, or sentence

This is the first workflow and the only one in Milestone 1.

1. The transcript supplies the words and their approximate times.
2. The agent picks the material to remove. It states which speech must be protected and how far each cut point may move.
3. `optimize` ranks the possible joins between the material before the removal and the material after it.
4. The agent chooses whether to cut and which candidate to use.
5. The renderer applies the decision.

### Splicing takes together (later)

Given several takes of the same material, the agent picks the best version of each section and joins them: take 1 for the first section, take 2 for the second, back to take 1 for the third, and so on.

1. Every take is transcribed.
2. The agent compares the transcripts, matches up the sections across takes, and chooses which take to use for each section.
3. For each change of take, the agent gives approximate handoff points in the outgoing take and the incoming take. `optimize` searches around them for the best join.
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

Each file is checked with ffprobe before transcription. Audio must be 44.1 kHz mono. When the file has a video stream, that stream must be 1920×1080 at a constant 24 fps. A different file is an error. The transcript is JSON: the verbatim text, and each word with a start and end in seconds. A time the model did not return is reported as missing. Nothing is filled in.

On the sample clips, fillers came back as their own tokens, written `[UM]` and `[UH]`. A longer stretch of the same recording also produced `[cough]`. Repeated words were kept. Punctuation stays attached to the word. Words the aligner cannot place stay in the transcript text and are listed under `unmeasured`, without a made-up time.

If this project is later turned into a commercial product, the model choice gets revisited then.

## Building blocks

Candidates, not requirements. Add each one when a task needs it.

| Need | Candidates |
| --- | --- |
| Audio features | NumPy, SciPy, Librosa |
| Voice activity | Silero VAD |
| Frame similarity | scikit-image, OpenCV |
| Face landmarks and head pose | MediaPipe Face Landmarker |
| Generated graphics | Remotion |

Keep three things separate in the code: search windows, hard constraints that protect speech, and scoring weights or configuration.

## Open decisions

None of these needs an answer today. Each has a point at which it will, and a current leaning. When one is decided, move the outcome into the relevant doc and delete the row.

| Decision | Current leaning | Decide when |
| --- | --- | --- |
| Who picks the exact cut point: the agent reading audio levels, or a search in the tool | Build the audio-levels view first, since both need it. Add the search when picking by hand proves slow or unreliable. | During Milestone 1, once the levels output exists |
| How audio levels are shown to the agent: numbers, compact text, or a waveform image | Unknown. Try the cheapest and see what the agent can use. | During Milestone 1 |
| Request and response schema | The sketch in [cut-optimization.md](cut-optimization.md#request-and-response-sketch) | When `evaluate` and `optimize` are written. Version it once something depends on it. |
| Whether audio cut points can sit between video frames | No. In Milestone 1, audio and video cut at the same frame-aligned points. | If steps of one frame (42 ms) prove too coarse for clean audio |
| Audio fades at the join | None, or one short fixed fade | When clicks are audible in previews |
| Score weights and normalization | Report raw measurements first; simple conservative weights | When there are enough real cuts to compare against |
| Variable frame rate and other formats | Assume the sample format, verify it, fail clearly | When a source that differs turns up |
| Video metrics | Downscaled frame difference and SSIM first, then face landmarks | After Milestone 1 |
