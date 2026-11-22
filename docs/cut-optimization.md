# Cut optimization

How the tools find and score the least distracting join between two pieces of media. This is the design for the `evaluate` and `optimize` tools described in [architecture.md](architecture.md).

**Most of this doc describes later work.** It is written down so the ideas are not lost, not so they are all built. Milestone 1 uses only:

- removal within a single recording
- audio analysis based on signal level
- hard cuts, with audio and video cut at the same frame-aligned points

Each section says whether it applies now or later. Names, fields, and numbers are a starting sketch and can change when the code is written.

## The core idea

Every cut is a join between an **outgoing** piece of media and an **incoming** piece. The caller gives two windows:

- the outgoing window: where the outgoing clip may end
- the incoming window: where the incoming clip may begin

The optimizer searches those windows for the best pair of cut points.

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

The two sources can be the same file (remove a portion), different files (switch takes), or eventually derived streams on a more complex timeline. Milestone 1 handles only the same-file case.

The windows are independent, and they are hard limits: the search never moves a cut outside them to get a better score. A nominal timestamp plus a search radius is a convenient way to produce windows, but it is not the only interface.

### Two operations

1. **`evaluate`** scores one given pair of cut points exactly. Later it can also score a given split audio/video configuration.
2. **`optimize`** searches the windows and returns ranked candidates with scores, diagnostics, and an indication of confidence.

### Constraints for removal within one file

The agent can give:

- a **required removal** range: the filler word or mistake that must go. Every candidate must remove all of it.
- **protected speech** ranges: words that must survive. No candidate may cut into them.

A lower visual score never justifies cutting more speech.

## Request and response sketch

An example request to remove a filler word from one recording. The timestamps are illustrative.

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

`required_removal_s` only makes sense when A and B are the same source, sharing one timebase. For independent takes, the agent would instead give ranges per source and optional alignment constraints.

An example response. The scores are illustrative, not measured.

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

A Milestone 1 response would carry only the audio parts of this: the cut points, the audio score, and the raw audio measurements.

What a response must do, whatever its final shape:

- Return at least the best feasible candidate when the constraints allow one, even if its score is poor.
- Give separate audio, visual, and motion components, with the raw measurements behind them.
- Label scores as uncalibrated until they have been tested against human judgments.
- Include the source identity, the parameters chosen, and the algorithm or scoring version, so a result can be reproduced.
- Report times precisely. See [Time and precision](architecture.md#time-and-precision).

## Audio analysis

*Milestone 1 uses the first feature. The rest are added when a real cut shows the need.*

Word timestamps from a transcription model are hints, not reliable places to cut. The model also sometimes leaves a filler word out entirely. So the tools look at the original audio around the proposed word interval.

Candidate features:

1. **Local signal level** (RMS, or short-time energy) near each cut point. This is the "look at the volume graph" step. Prefer quiet places to cut, but do not treat quiet as proof that speech is safe to cut: quiet consonants and the tails of words are speech too.
2. **Voice activity probability**, for example from Silero VAD, plus protected intervals from the transcript or from forced alignment.
3. **Waveform discontinuity at the join**, and how close each cut point is to a zero crossing, to reduce clicks.
4. **Spectral change and the risk of cutting at the edge of a phoneme.** Candidates that violate protected speech are rejected outright.
5. **How natural the joined phrase sounds**, for example keeping a normal pause and not welding two voiced sounds together. Treat this as heuristics plus optional human review. It is not a solved classification problem.

### Fades

*Later.*

Very short audio fades or crossfades can prevent clicks. Support a small tested set of durations, not arbitrary ones. A fade that is too long overlaps neighboring phonemes. A quiet seam also does not guarantee the sentence sounds natural.

Keep the source audio sample rate and its mapping to time explicit throughout.

## Video analysis

*Later. None of this is in Milestone 1.*

Use metrics of increasing cost, not a single full-frame pixel difference:

1. **Fast baseline.** Mean absolute difference and SSIM on downscaled frames either side of the join. Also measure the face region on its own when a face is detected.
2. **Face-aware features.** Use MediaPipe Face Landmarker, or an equivalent, to compare head pose, face position and scale, mouth openness, and facial landmarks. These measure pose and expression. They are not identity recognition.
3. **Motion continuity** (thorough mode). Compare short trajectories before and after the join. A head turn that continues naturally can be less distracting than an abrupt reversal, even when the single-frame difference is the same. Landmark trajectories or OpenCV optical flow are candidates.

Caveats:

- A large pixel difference does not always mean a bad cut (an intentional change of camera angle), and a small one does not guarantee the face is continuous.
- Handle no face, several faces, occlusion, camera motion, and scene changes explicitly. Report diagnostics and uncertainty; do not quietly trust face metrics that are missing.
- For continuity cuts, give face and motion changes real weight. For a deliberate change of camera angle or scene, use a different scoring profile. One universal score cannot cover both.
- Default to hard cuts for video. Do not assume crossfades or frame interpolation improve a talking-head jump; they can cause ghosting and artifacts.

## Split edits: cutting audio and video at different points

*Later, and optional even then. A possible search capability, not something every cut needs.*

Within one synchronized recording, audio and video can remove **different intervals** as long as they remove the **same duration**:

| Track | Remove from | Remove to | Duration removed |
| --- | ---: | ---: | ---: |
| Audio | 10.30 s | 11.00 s | 0.70 s |
| Video | 10.40 s | 11.10 s | 0.70 s |

Between the two joins, audio and video are briefly out of step. After both cuts they are aligned again.

- Limit the mismatch to a configurable bound, and allow it only where lip sync does not matter: silence, no visible speaking, or a cutaway.
- Equal durations are necessary for returning to sync in this simple model. They are not enough to guarantee the brief offset is unnoticeable.
- Choose the audio and video cut points **jointly**, constrained by equal removed duration, the windows, protected speech, and the mismatch bound. Do not pick the best audio pair and the best video pair separately and hope they line up.
- Treat the duration and overlap of a crossfade as part of the output time mapping, so applying the fade does not change the total length by accident.
- More complex timelines may need explicit remapping, padding, or retiming.

For **different source files** there may be no shared timebase. Support ordinary joins first. Split edits between takes need a known alignment between the takes and a timeline planner that defines how the tracks relate. Do not blindly apply the equal-duration rule from the same-file case.

This is also the answer if frame-aligned cuts turn out too coarse for the audio. Video can only be cut on frame boundaries, 42 ms apart at 24 fps, while audio can be cut at any sample. A split edit lets the audio cut land between frames.

## Scoring

*Milestone 1 reports raw audio measurements and a simple audio score. The combined score comes later.*

Scores rank feasible candidates. They do not decide whether to cut. Hard constraints (valid media ranges, protected material) are enforced separately from scoring.

A proposed objective for the prototype:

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

- Normalize each metric robustly and use an explicit scoring profile.
- Start with conservative heuristic weights and log the raw measurements.
- Do not read a weighted sum as a prediction of human distraction until it has been calibrated.
- `continuity` is the first transition type. `camera_angle` and `scene_change` profiles can be added later.

A simple baseline that demonstrably beats naive word-timestamp cuts is worth more than an opaque, unvalidated score.

## Search

*Milestone 1 needs steps 1 to 3 at most, for audio only. For a single filler word that is a few dozen candidates, so brute force is fine.*

The search runs over the admissible pairs of outgoing and incoming cut points. Later it can also try a few fade lengths and the choice between synchronized and split edits.

1. Decode and extract features for only the two windows, plus a little context either side.
2. Enumerate candidate cut points: on frame boundaries for video, and at fine-grained sample or hop positions for audio. Respect the realities of media timestamps (variable frame rate, sample rates, codecs).
3. Apply cheap audio constraints and downscaled image metrics to shortlist candidates.
4. Run face analysis on the promising frames, and motion analysis in thorough mode. Compute each frame's features once and reuse them for every candidate.
5. If split edits are enabled, refine them jointly under the time-mapping constraints.
6. Return the top K **diverse** candidates with component scores, not K near-identical timestamps around one local optimum.

For scale: at 24 fps, two 300 ms windows each contain about 7 frame boundaries, so about 50 possible video joins.

### Performance

- Scoring decoded, downscaled frames is cheap. Decoding and repeated random seeks are what cost time.
- Decode each window once with a single FFmpeg call, then score every candidate from that decoded data. Do not launch one FFmpeg process per candidate.
- Benchmark wall-clock time on the real source formats and hardware. Do not assume a fixed time per cut.
