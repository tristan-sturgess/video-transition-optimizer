# AI Video Editing: Transition Optimizer — Coding Agent Handoff

**Status:** Design handoff / proposed implementation, not an existing implementation  
**Primary reader:** Coding agent (e.g., Claude Code)  
**Goal:** Build and validate a reusable tool that finds and scores the least distracting audiovisual join between two user-specified sections of media.

## 1. Context and desired outcome

The project aims to automate parts of a Riverside-style, transcript-driven editing workflow for talking-head and educational videos. A future AI agent will use word-level transcription to propose removing filler words, pauses, false starts, repetition, or larger sections; it may also combine takes and insert generated graphics. The main problem to solve first is **cut quality**: transcript timestamps can be off by hundreds of milliseconds, audio can click or clip phonemes, and abrupt changes in a speaker's face or head position can make a technically correct cut worse than leaving the material intact.

**Fundamental design decision:** Separate **editorial judgment** from **transition optimization**.

- **Agent / user** decides what material should be retained or removed, whether any candidate edit is worth making, and whether to apply a particular cut. Explicit user requests to cut something must remain possible even when every candidate has a poor score.
- **Optimizer** receives outgoing/incoming media and permitted boundary windows, searches for good joins, assigns explainable scores, and returns ranked candidates. It never edits the project, rejects an edit, or makes the final editorial decision.
- **Timeline renderer** takes explicitly selected edits and renders the output. FFmpeg is the intended low-level media engine; Remotion is a potential later addition for generated graphics.

The immediate deliverable is the optimizer library/CLI with a small evaluation harness—not an autonomous editor.

## 2. Core abstraction

```python
optimize_transition(
    outgoing_source: MediaSource,
    incoming_source: MediaSource,
    outgoing_window: TimeWindow,
    incoming_window: TimeWindow,
    constraints: TransitionConstraints,
    quality: Literal["fast", "thorough"] = "fast",
) -> TransitionAnalysis
```

The outgoing and incoming sources may be the **same video file** (remove a portion), different files (switch takes), or eventually derived streams on a more complex timeline. Windows independently define where the outgoing clip *may end* and where the incoming clip *may begin*. A nominal timestamp plus search radius is a convenience wrapper, not the only interface. Windows are hard constraints; the algorithm must not move cuts outside them for a better score.

Two operations should be exposed:

1. **`evaluate_transition`**: score a specified outgoing/incoming timestamp pair exactly; optionally evaluate a specified split audio/video cut configuration.
2. **`optimize_transition`**: search permitted windows and return a ranked set of candidates, scores, diagnostics, and confidence indicators.

For same-file removal, the higher-level agent may define a forbidden region (e.g., a filler word) and/or explicitly protected speech ranges. Candidate intervals must contain the removal region and must not cross protected intervals. **Do not assume that a lower visual score justifies cutting more speech.**

## 3. Proposed request/response shape

Example: remove a filler word from one recording. Timestamps below are illustrative.

```json
{
  "source_a": "recording.mp4",
  "source_b": "recording.mp4",
  "outgoing_window_s": [12.70, 12.90],
  "incoming_window_s": [13.20, 13.40],
  "constraints": {
    "transition_type": "continuity",
    "required_removal_s": [12.94, 13.15],
    "protected_speech_s": [[12.40, 12.68], [13.42, 13.90]],
    "allow_split_audio_video": true,
    "max_temporary_av_offset_ms": 150,
    "allow_short_audio_crossfade": true
  },
  "quality": "fast",
  "top_k": 5
}
```

**Note:** `required_removal_s` applies only when A and B reference the same source/timebase. For independent takes, the agent instead provides per-source ranges and optional alignment constraints.

Illustrative response schema—not benchmarked scores:

```json
{
  "timebase": "source_seconds",
  "scoring_version": "prototype-1",
  "best": {
    "video": {"outgoing_end_s": 12.84, "incoming_start_s": 13.27},
    "audio": {"outgoing_end_s": 12.82, "incoming_start_s": 13.25,
              "crossfade_ms": 8},
    "removed_duration_s": 0.43,
    "scores": {
      "audio_discontinuity": 0.04,
      "visual_discontinuity": 0.12,
      "motion_discontinuity": 0.08,
      "overall_distraction": 0.09
    },
    "warnings": [],
    "diagnostics": {"head_pose_delta_deg": 5.5, "face_ssim": 0.91}
  },
  "alternatives": [],
  "score_scale": "provisional_0_to_1_lower_is_better",
  "confidence": "uncalibrated",
  "analysis": {"frame_candidates": 81, "mode": "fast"}
}
```

- Return **at least the best feasible candidate** if the constraints admit one, even if the score is poor. `no_feasible_candidate` is appropriate only when hard constraints are contradictory, inputs are unusable, or insufficient media exists—not because the edit would be distracting.
- Include separate audio, visual, and motion components; never provide only one unexplained scalar.
- Clearly label scores as **uncalibrated** until tested against human judgments. An arbitrary 0–1 value is not initially a probability or a universal perceptual metric.
- Represent time precisely internally (media PTS / rational time base or sample/frame indices). Decimal seconds are API convenience values. Avoid float-drift across repeated edits.
- Include source identity, chosen parameters, algorithm/scoring version, and relevant diagnostics so results are reproducible.

## 4. Audio analysis

Whisper/WhisperX word-level timestamps are *hints*, not reliable acoustic cut boundaries. Sometimes transcription omits fillers. Optimize around the proposed word interval using original audio.

Candidate audio features:

1. Local RMS / short-time energy near each endpoint; seek low-energy transitions but do not equate low amplitude with safe-to-cut speech.
2. Voice activity probability (e.g., Silero VAD), and optional transcript/forced-alignment protected intervals.
3. Waveform discontinuity at the join and zero-crossing proximity to reduce clicks.
4. Spectral changes and phoneme-edge risk; reject candidate boundaries violating hard protected-speech constraints.
5. Auditory naturalness of the joined phrase, such as preserving pauses and not unnaturally welding two voiced sounds together. Treat this initially as heuristics plus optional review, not a solved classifier.

Support very short audio fades/crossfades (initially a small tested set, not arbitrary durations). Crossfades can prevent clicks, but overlong fades may overlap unrelated phonemes. A low-amplitude seam does not guarantee that the sentence sounds natural.

Relevant tooling: FFmpeg for decoding/rendering, NumPy/SciPy/Librosa for features, optional Silero VAD. Preserve source audio sample rate/time mapping explicitly.

## 5. Video analysis

Use increasingly expensive metrics rather than a single full-frame pixel difference:

1. **Fast baseline:** downscaled frame mean absolute difference and SSIM around proposed join; also measure a face region of interest when detected.
2. **Face-aware features:** use MediaPipe Face Landmarker (or equivalent) to compare head pose, face position/scale, mouth openness, and facial landmarks. These are pose/expression measurements, **not identity recognition**.
3. **Motion continuity (thorough mode):** compare short trajectories before/after the seam. A naturally continuing head turn may be less distracting than an abrupt reversal even if the instantaneous frame difference is similar. Facial landmark trajectories or OpenCV optical flow are candidates.

Important caveats:

- High pixel difference does **not** always mean a bad cut (e.g., intentionally changing camera angles); minimal pixel difference does **not** guarantee facial continuity.
- Handle no-face, multiple-face, occlusion, camera motion, and scene changes explicitly; produce diagnostics/uncertainty rather than silently trusting missing face metrics.
- For continuity cuts, weight face/motion changes meaningfully. For deliberate camera-angle or scene-change cuts, use a different scoring profile rather than claiming one universal score.
- Video transitions should default to hard cuts. Do not assume video crossfades or frame interpolation improve a talking-head jump; they can create ghosting/artifacts.

## 6. Independently positioned audio and video edits

Support **split edits** as an optional search capability, not a requirement for every cut.

For a removal within one synchronized recording, audio and video may remove *different intervals* while removing the **same duration**. Example:

| Track | Remove start | Remove end | Duration removed |
| --- | ---: | ---: | ---: |
| Audio | 10.30 s | 11.00 s | 0.70 s |
| Video | 10.40 s | 11.10 s | 0.70 s |

The resulting source-time mappings temporarily differ between the two joins, but return to alignment after both cuts. Limit that mismatch to a configurable window and only allow it where visible lip synchronization is not important (e.g., during silence, no visible speaking, or a cutaway). **Equal durations are necessary for returning to sync in this simple model but not sufficient to guarantee the brief offset is perceptually safe.**

When independently selecting endpoints, constrain them jointly by equal removed duration, permitted windows, protected speech, and temporary mismatch bound; do not independently pick the best audio and video pairs and hope they align. Treat short crossfade duration and overlap as part of the final output time mapping so that applying the fade does not unintentionally change the total video length. In more complex timelines, explicit remapping/padding or retiming may be needed.

For **different source files**, there may be no shared original timebase. Support ordinary audio/video joins first. Split edits for multi-take transitions require a known alignment relationship and a timeline planner that defines how the tracks relate; do not blindly apply the same-file equal-duration rule.

## 7. Scoring and search

Optimize over admissible outgoing/incoming boundary pairs; optionally optimize over a few fade lengths and synchronized vs split-edit choices. Maintain explicit hard constraints, including valid media ranges and no destruction of protected material. Scores rank feasible candidates; they do not decide whether to cut.

Proposed prototype objective:

```text
distraction_score = weighted(
    audio_join_artifacts,
    visual_frame_discontinuity,
    face_pose_and_expression_delta,
    motion_trajectory_discontinuity,
    speech_rhythm_penalty,
    temporary_lip_sync_risk
)
```

Use robust normalization by metric and an explicit scoring profile. Start with conservative heuristic weights; log the raw measurements. Avoid falsely interpreting weighted sums as meaningful 0–100 human-distraction predictions until calibrated. Expose `continuity` as the first supported transition type; add `camera_angle` or `scene_change` profiles later.

Search strategy:

1. Decode and feature-extract only the two requested windows plus short temporal context on each side.
2. Enumerate candidate boundaries at video frame boundaries for video and fine-grained audio sample/hop positions for audio. Respect media timestamp realities (variable frame rate, audio sample rates, codecs).
3. Apply cheap audio constraints and downscaled image metrics to shortlist candidates.
4. Run facial analysis (and in thorough mode motion analysis) on promising frames; cache per-frame features.
5. Jointly refine split edits subject to time-mapping constraints, if enabled.
6. Return top-K **diverse** candidates and component scores, not just near-identical timestamps around one local optimum.

As a rough illustration, at 30 fps, two 300 ms windows each offer about 9 video boundaries, or ~81 pairwise video joins. Image scoring over cached, downscaled frames is cheap; decoding and repeated random seeks can dominate. Do not use one FFmpeg subprocess per candidate; use a persistent decoder/library (e.g., PyAV) and cache source-frame/audio features. **Benchmark wall-clock performance on actual source formats and hardware** instead of asserting a fixed per-cut latency.

Potential cache key: canonical source fingerprint + stream index + source PTS + feature-extraction model/settings + resolution. Avoid recomputing face landmarks when multiple filler words or joins overlap in source time.

## 8. Agent-facing tools and diagnostic outputs

Suggested CLI (exact name is not important):

```bash
video-transition evaluate --request evaluate.json --output scored.json
video-transition optimize --request request.json --output candidates.json
video-transition inspect --analysis candidates.json --candidate 0 --output contact.png
video-transition preview --analysis candidates.json --candidate 0 --output preview.mp4
```

`inspect` should generate a contact sheet of frames before/after the join, waveform snippets with proposed audio endpoints, and numerical diagnostics. `preview` should render a short original/edited comparison using the actual proposed audio and video mapping (including fades) for subjective review. Only preview/render on demand or for low-confidence examples; the optimization loop should not need to encode video for every candidate.

The agent is responsible for interpreting output and deciding among: apply best candidate, use an alternative, enlarge/narrow windows, request a preview, preserve the original, or carry out a user-mandated edit despite a high score. The optimizer must not embed an acceptance threshold in its API.

## 9. Higher-level workflows built on the primitive

### Filler word, pause, or sentence removal

1. WhisperX (optional downstream integration) supplies transcript and approximate word times.
2. Agent identifies material to remove and defines hard protected regions/windows.
3. Optimizer ranks joins from the pre-removal region to the post-removal region, with optional split audio/video.
4. Agent chooses whether/which edit to use. The timeline renderer applies the decision.

### Joining two takes

The agent chooses approximate semantic handoff points between video A and B. The optimizer searches their windows. If inserting a B interval inside A, the planner must coordinate **both** A→B and B→A transitions to preserve valid B duration, desired dialogue, and overall timeline. Those two transitions are not always independently optimizable.

### Scheduling an already-needed graphic

Later, when an explanatory diagram or screenshot has an editorially valid appearance window, the agent may schedule it to overlap an unavoidable visual discontinuity. It should not add irrelevant graphics merely to hide poor cuts. Audio and video cut scoring can be interpreted independently when the camera is covered by a visual.

## 10. MVP scope and phased build

**Milestone 1 — deterministic single-transition prototype (build this first)**

- Python library and CLI with `evaluate` and `optimize` for **same-file continuity hard cuts**; support different files for straightforward ordinary joins if low-cost.
- Decode small windows, compute basic audio energy/seam features + downscaled full-frame SSIM or pixel differences.
- Enumerate candidate pair windows with hard constraints; return top-K with separate scores, raw features, warnings, and timing measurements.
- Create on-demand contact sheet and short A/B preview; never modify original media.
- Establish a small hand-curated dataset of proposed cuts and a reproducible benchmark/evaluation harness.

**Milestone 2 — perceptual improvements**

- Face localization/landmarks/head pose, face-region similarity, motion-aware scoring.
- Optional speech activity / protected phoneme boundaries and limited audio fades.
- Evaluate ranking agreement with human preferences; tune weights and failure flags.

**Milestone 3 — split edits and reusable sessions**

- Jointly optimize separate audio/video cut locations under equal-duration and lip-sync constraints for same-source removals.
- Add per-source feature caching and optional persistent session/server for rapid repeated queries.
- Support agent-readable reports with exact timeline/remap semantics.

**Milestone 4 — integration (separate project layer)**

- WhisperX transcription, agent editorial planner, deterministic multi-cut timeline renderer using FFmpeg, multi-take insertions, and optional Remotion graphics.
- Preserve source and edit decision list so every edit is reversible and renderable again.

## 11. Tests and success criteria

Functional fixtures:

- Silent gap around a filler; candidate shifts to a quieter, visually continuous join.
- Word timestamp is 100–300 ms off; score/search finds an actual acoustic boundary.
- Large head-angle change on one candidate, small change on another; face-aware mode ranks the more continuous option higher.
- Similar pixel backgrounds but abrupt face rotation; face-aware metrics detect the issue.
- Intentional camera-angle switch; a `continuity` score may be high, but must not block the agent's edit.
- Source with no detectable face; tool degrades gracefully and reports missing measurements.
- Different input frame rates / variable frame rate, sample rates, mono/stereo, longer GOP/keyframe intervals; timestamps and rendered cuts remain correct.
- Same-source split edit removes equal duration but uses different positions; sync is verified before/after and temporary mismatch bounded.
- Impossible constrained windows or broken source; return structured error, never a fabricated low score.

Measure:

- **Utility:** On a set of real candidate cuts, does the optimizer's top-K contain a cut the user prefers over the naive transcript-timestamp cut?
- **Perceptual ranking:** Pairwise agreement with a small blinded human assessment of audio/video jumpiness; include clean hard cases and false positives.
- **Safety:** Protected spoken content survives; no unexpected lip-sync drift or timebase shifts; original files are untouched.
- **Performance:** Cold/warm analysis latency by window duration, resolution, codec, face analysis mode, and cache hit rate; feature-extraction vs candidate-comparison cost.
- **Reproducibility:** Same inputs/settings produce stable recommendations and render the specified transition.

Scores should stay explicitly provisional until these tests produce a defensible calibration. A simple metrics baseline that demonstrably beats naive word-timestamp cuts is more valuable than an opaque unvalidated distraction score.

## 12. Engineering guidance and boundaries

- Implement a small, testable media-analysis library under the CLI. Prefer pure functions for feature calculation and ranking.
- Use FFmpeg/PyAV as appropriate for decoding and FFmpeg for preview rendering; NumPy/SciPy/Librosa, scikit-image/OpenCV, and MediaPipe are candidate building blocks, not all mandatory MVP dependencies.
- Record exact source PTS/timebase and audio sample indices in all decisions; avoid assuming constant FPS or always-accurate container seeking.
- Keep search windows, hard semantic preservation constraints, and scoring weights/configuration separate.
- Version the JSON schema and scoring profile; include an analysis provenance trail.
- Do not implement speech transcription, full autonomous editorial planning, graphical editor, video generation, MCP server, or model training in Milestone 1.
- Do not add automatic `accept`/`reject` behavior. Even very poor joins should be returned if technically feasible.
- Surface missing data/uncertainty rather than inventing measurements. A proof-of-concept may start audio-only + SSIM, then add face-aware metrics based on measured value.

## 13. Suggested first tasks for the coding agent

1. Inspect the development machine for Python, FFmpeg, available GPU/CPU, and sample media; pick minimal dependencies.
2. Write a short proposed module design and a versioned request/response schema; confirm same-source timebase semantics.
3. Implement precise window decoding, audio feature extraction, frame feature extraction, and deterministic candidate enumeration.
4. Implement `evaluate` and `optimize` with preliminary component scores and hard constraints.
5. Implement `inspect` and optional `preview` as separate commands.
6. Create several controlled fixtures plus a small script for comparing naive vs optimized edits by score and visually/audibly.
7. Report measured performance, ranking failure cases, and the next most valuable improvement before expanding the scope.

**Definition of done for the first iteration:** A coding agent can pass two source/window specifications, receive a reproducible list of scored transition candidates, inspect or preview the result, and choose to apply any candidate later. No part of the optimizer makes the editorial choice on the agent's behalf.
