# Cut optimization

How the tools find and score the least distracting join between two pieces of media. This is the design for the `evaluate`, `optimize`, and `match` tools described in [architecture.md](architecture.md).

**Most of this doc describes later work.** It is written down so the ideas are not lost, not so they are all built. Milestone 1 uses only:

- removal within a single recording
- an audio search (`optimize`) that ranks by signal level
- a picture search (`match`) that orders by a provisional sum of the four face scores, and does not read the audio
- `evaluate`, which scores one pair on the audio and the picture together
- a whole-frame picture measurement, reported on both searches and not used to order either of them
- face blendshapes and head pose
- hard cuts, with audio and video cut at the same frame-aligned points
- a preview of one hard cut: two seconds of the kept picture and sound on either side of the join. The original is not shown beside the edit.

Each section says whether it applies now or later. The request sketch further down includes fields for later work. The shape Milestone 1 actually writes is in [Milestone 1 request and response](#milestone-1-request-and-response).

## Milestone 1 request and response

`evaluate`, `optimize`, and `match` cut on video frame boundaries. The caller passes windows and constraints. The tool does not choose them.

`optimize` ranks the boundaries by signal level. When the file has video, each returned cut also says how different the two frames at the join are. That picture number does not change the audio order. The result also lists every outgoing and incoming frame the search considered, with the level at the edge of that frame, so the caller can see the whole range and not only the few cuts that were returned.

`match` searches the same windows, reads each needed frame once, and ranks every feasible pair by the picture. It does not read the audio. The order is a provisional sum of gaze, mouth, expression, and head. The whole-frame score is on each pair and is not part of that order. How those four scores should become one order is still open. See [open decisions](architecture.md#open-decisions).

`evaluate` scores one pair on the audio and the picture together. A pair from either search can be handed to it: the frame and time fields are the same.

```json
{
  "source": "recording.mp4",
  "outgoing_window_s": [12.50, 12.90],
  "incoming_window_s": [13.20, 13.60],
  "constraints": {
    "required_removal_s": [12.90, 13.20],
    "protected_speech_s": [[12.10, 12.40], [13.70, 14.10]]
  },
  "top_k": 5
}
```

`evaluate` adds `outgoing_end_s` and `incoming_start_s`, and those times have to be exact frame boundaries (`frame / 24`). `optimize` and `match` do not take a cut; they search.

`match` also accepts two optional lists, `outgoing_frames` and `incoming_frames`. Each entry is a frame number, or an object with a `frame` field. Other fields are ignored, so a filtered `considered` list from `optimize` can be passed in as it stands. The lists only remove frames. A frame outside the windows, inside the required removal, or inside protected speech is left out, and the result says how many. `optimize` and `evaluate` ignore the lists. An empty list leaves no candidate.

What was decided while writing the tools:

- **One file.** `source_b` may repeat `source`. A different file is an error. Split edits and audio crossfades are errors, not silent no-ops.
- **Frame grid.** Frame `f` starts at `f / 24` seconds and at sample `(f * 44100 + 12) // 24` (the nearest sample, with a half-sample rounded up). A file with no video still uses this 24 fps grid, and the result says so.
- **Edge level.** The level of a cut is the RMS of the 10 ms of audio immediately before the outgoing frame and immediately after the incoming frame. This is the same hop `inspect` uses. A missing edge, because the cut is at the very start or end of the file, is left unmeasured. Digital silence is reported as silence.
- **Rank.** Quieter louder-edge first. Cuts within 1 dB of that quietest edge are one plateau (digital silence ties only with digital silence). On the plateau the cut closest to its middle wins: the center of the outgoing frames on the plateau, and the center of the incoming frames. A smaller step between the two edges breaks a remaining tie, then the earlier frame. The picture is not a tie-break. The best feasible cut is always included. Further cuts are kept only when they are at least 3 frames away from one already returned, so one quiet stretch does not fill the list. The middle of the plateau is what the fixture clips support. The other candidate was the transcript boundary of the removal. That boundary is the far end of a long pause on these recordings, and moving there increased the distance to the cuts Tristan made. That distance was measured against the manifest event times in `run_fixture_eval.py` and `stats.py`, not against the pinned cuts in `measure_finished_cuts.py`, and it has not been rechecked against those pins.
- **Frames considered.** `considered.outgoing` and `considered.incoming` list every frame that appears in a feasible pair, in frame order. Each entry has `frame`, `time_s`, and `edge_db`. The outgoing edge is the 10 ms before the frame. The incoming edge is the 10 ms after it. Digital silence has `edge_db` null and `silence` true. An edge with no 10 ms in the file, at the start for an outgoing frame and at the end for an incoming frame, has `edge_db` null and `unmeasured` true. The recording's quiet level is already in `recording_levels`. The list does not apply a threshold.
- **Score.** `scores.audio` maps the louder edge from 0 at the file's 10th percentile level to 1 at its 90th. Lower is quieter. `recording_levels` repeats those anchors. The score is uncalibrated. There is no combined score.
- **Picture.** The outgoing picture is the last frame that stays, frame `outgoing_frame - 1`. The incoming picture is the first frame that stays, `incoming_frame`. A cut at frame 0 has no outgoing picture and the picture numbers are left unmeasured. Both frames are scaled to 160×90, one twelfth of 1920×1080, with bilinear filtering, in one ffmpeg decode from the start of the file through the later frame. `measurements.mean_abs_diff` is the mean absolute RGB difference on a 0–255 scale. `measurements.ssim` is SSIM of the Rec. 709 luma, with the standard 11×11 Gaussian window (σ = 1.5). `scores.visual` is `1 - ssim`. Lower is more alike, and it is uncalibrated. It is not a tie-break for the audio, and it is not part of the picture order.
- **Expression.** The same two frames, scaled to 320×180. The landmarker samples its 256×256 face crop from that image. On these clips the face at 320×180 is small enough that the crop is enlarged to fill 256×256, so decoding the frames larger would keep more detail, at more time and memory. That is left for later. See [open decisions](architecture.md#open-decisions). MediaPipe Face Landmarker reads each frame on its own, so the gap between them is not tracked. It returns 52 blendshapes. `_neutral` is left out. A delta is the incoming value minus the outgoing value. `scores.gaze` covers the 8 `eyeLook` coefficients. `scores.mouth` covers the 23 `mouth` coefficients plus `jawForward`, `jawLeft`, `jawOpen`, and `jawRight`. `scores.expression` covers the other 16: brows, blink, squint, eye wide, cheeks, and nose sneer. Each score is `1 - exp(-sum(weight × delta²))` with every weight at 1. A quiet coefficient adds almost nothing, so one large change still raises the score. Lower means the expression agrees. The weights and the three groups are stored on the result. A request may set `"detail": ["blendshapes", "landmarks"]` to add the 51 signed deltas, both raw values, and the 478 landmarks. The default result leaves those out and keeps a landmark bounding box on each frame. If either frame has no face, the three scores are null and that side is listed under `unmeasured`.
- **Head pose.** The same detection returns a 4×4 face transformation matrix. `rotation_delta_deg` is the angle between the two rotations. `translation_delta` is the distance between the two translations, in the matrix's own units. `scores.head` is `1 - exp(-(rotation / 15)² - (translation / 3.5)²)`. Both references are uncalibrated and stored on the result. 15° sits next to the largest one-second turn in the fixture clips, 16.6° on `semantic-similarity-uh-before-example`. 3.5 is the largest one-second translation in those clips, 3.4 on `semantic-similarity-aside-vectors`. The noisiest adjacent step is a translation of 1.2. A missing face leaves the head score null. None of the picture scores change the audio rank.
- **Picture order.** `match` orders feasible pairs by the plain sum of gaze, mouth, expression, and head, lowest first. The sum is not stored and is not a score. `order` on the result is `provisional`. A pair missing any of the four sorts after every pair that has all four. The earlier outgoing frame, then the earlier incoming frame, breaks a tie. The same 3-frame diversity rule as the audio search decides which of those pairs are returned. `scoring_version` starts at `picture-1` and gains `+frame-1`, `+expression-1`, and `+pose-1` for each measurement that was made. The audio is listed under `unmeasured` because it was not read. A file with no video is an error.
- **Warning.** On `optimize`, a candidate whose louder edge is above the file's quiet level (halfway between the 10th and 90th percentiles, the same level `inspect` uses) carries a warning. The candidate is still returned. `match` does not read the level, so it has no such warning.
- **No feasible cut.** The result has `best: null` and an `infeasible` reason. That happens when the windows, the required removal, and the protected ranges have no cut in common, or the range is outside the file. It does not happen because the cut is loud.

`scoring_version` is `audio-level-2` when no frames were read, then `+frame-1`, `+expression-1`, and `+pose-1` for each picture measurement that was made. `audio-level-1` was the same level with the earliest frame of a tie. The seconds in the result are rounded; `outgoing_frame`, `incoming_frame`, `outgoing_sample`, and `incoming_sample` are the exact positions. `outgoing_picture_frame` and `incoming_picture_frame` are the two frames that were compared.

## The core idea

Every cut is a join between an **outgoing** piece of media and an **incoming** piece. The caller gives two windows:

- the outgoing window: where the outgoing clip may end
- the incoming window: where the incoming clip may begin

The searches look through those windows for a pair of cut points.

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

### Three operations

1. **`evaluate`** scores one given pair of cut points exactly, on the audio and the picture. Later it can also score a given split audio/video configuration.
2. **`optimize`** searches the windows by the audio and returns ranked candidates, plus every frame it considered and that frame's edge level.
3. **`match`** searches the same windows by the picture. It does not read the audio.

### Constraints for removal within one file

The agent can give:

- a **required removal** range: the filler word or mistake that must go. Every candidate must remove all of it.
- **protected speech** ranges: words that must survive. No candidate may cut into them. The fixture run passes the word on either side of the removal when the pause up to that word contains a frame, and it keeps the 0.35 s search pad inside that pause. A pause shorter than a frame keeps the old pad and is not protected, because the word and the removal then leave no legal frame.

A lower visual score never justifies cutting more speech.

## Request and response sketch

The fields below are the later shape. Milestone 1 reads and writes the smaller request in the section above. An example of the later request, for a filler word in one recording. The timestamps are illustrative.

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

*The whole frame, the blendshape scores, and the head pose are what the tools measure now. Motion trajectories are later.*

Use metrics of increasing cost, not a single full-frame pixel difference:

1. **Fast baseline.** Mean absolute difference and SSIM on downscaled frames either side of the join. This is built, as described in [Milestone 1 request and response](#milestone-1-request-and-response). It does not change the audio rank. It is there for a change that is not the face, such as a lighting change.
2. **Face-aware features.** MediaPipe Face Landmarker compares gaze, mouth shape, the rest of the expression, and head pose. These are built. They measure expression and pose. They are not identity recognition. `match` orders by the plain sum of the four, and that sum is provisional. Landmark trajectories are still later.
3. **Motion continuity** (thorough mode). Compare short trajectories before and after the join. A head turn that continues naturally can be less distracting than an abrupt reversal, even when the single-frame difference is the same. Landmark trajectories or OpenCV optical flow are candidates.

Caveats:

- A large pixel difference does not always mean a bad cut (an intentional change of camera angle), and a small one does not guarantee the face is continuous.
- Handle no face, several faces, occlusion, camera motion, and scene changes explicitly. Report diagnostics and uncertainty; do not quietly trust face metrics that are missing.
- For continuity cuts, give face and motion changes real weight. For a deliberate change of camera angle or scene, use a different scoring profile. One universal score cannot cover both.
- Default to hard cuts for video. Do not assume crossfades or frame interpolation improve a talking-head jump; they can cause ghosting and artifacts.

## Split edits: cutting audio and video at different points

*Later, and optional even then. A possible search capability, not something every cut needs. Milestone 1 keeps audio and video on the same frame. `optimize` and `match` return separate rankings of those shared pairs.*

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

*Milestone 1 reports the audio and the picture as separate searches. `optimize` ranks by the audio score. `match` orders by a provisional sum of the four face scores and does not report that sum as a score. The whole-frame number is reported on both and orders neither. A combined score comes later.*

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

*Milestone 1 searches every admissible pair. `optimize` does that for the audio. `match` does it for the picture: each needed frame is read once, and every pair is scored from those frames. There is no shortlist. For a single filler word that is a few dozen frames on a side, so brute force is fine.*

The search runs over the admissible pairs of outgoing and incoming cut points. Later it can also try a few fade lengths and the choice between synchronized and split edits.

1. Decode and extract features for the frames the pairs need. The current decoder starts at frame 0 and runs through the last needed frame. That is fine on the fixture clips.
2. Enumerate candidate cut points on frame boundaries. Respect the realities of media timestamps (variable frame rate, sample rates, codecs) when a source needs it.
3. Apply the hard constraints: windows, required removal, protected speech. A frame list on `match` can only remove pairs.
4. Score every remaining pair. `optimize` uses the edge level. `match` uses the cached whole frame and the cached face. Motion analysis in thorough mode is later.
5. If split edits are enabled, refine them jointly under the time-mapping constraints. Later.
6. Return the top K **diverse** candidates with component scores, not K near-identical timestamps around one local optimum. Both searches keep a cut only when it is at least 3 frames away from one already returned.

For scale: at 24 fps, two 300 ms windows each contain about 7 frame boundaries, so about 50 possible video joins.

### Performance

- Scoring decoded, downscaled frames is cheap. Decoding and repeated random seeks are what cost time.
- Decode the picture once at each size, then score every candidate from that decoded data. Do not launch one FFmpeg process per candidate. `match` makes two decodes, 160×90 for the whole frame and 320×180 for the face, because those are the sizes `evaluate` measures. Both start at frame 0.
- Benchmark wall-clock time on the real source formats and hardware. Do not assume a fixed time per cut.
