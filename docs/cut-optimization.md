# Cut optimization

How the tools find and score the least distracting join between two pieces of media. This is the design for the `evaluate` and `optimize` tools described in [architecture.md](architecture.md).

**Most of this doc describes later work.** It is written down so the ideas are not lost, not so they are all built. Milestone 1 uses only:

- removal within a single recording
- audio analysis based on signal level, which is what ranks a cut
- a whole-frame picture measurement reported beside that rank
- hard cuts, with audio and video cut at the same frame-aligned points
- a preview of one hard cut: two seconds of the kept picture and sound on either side of the join. The original is not shown beside the edit.

Each section says whether it applies now or later. The request sketch further down includes fields for later work. The shape Milestone 1 actually writes is in [Milestone 1 request and response](#milestone-1-request-and-response).

## Milestone 1 request and response

`evaluate` and `optimize` cut on video frame boundaries and rank those boundaries by signal level. When the file has video, they also report how different the two frames at the join are. That picture number does not change the order. The caller passes windows and constraints. The tool does not choose them.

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

`evaluate` adds `outgoing_end_s` and `incoming_start_s`, and those times have to be exact frame boundaries (`frame / 24`). `optimize` does not take a cut; it searches.

What was decided while writing the tools:

- **One file.** `source_b` may repeat `source`. A different file is an error. Split edits and audio crossfades are errors, not silent no-ops.
- **Frame grid.** Frame `f` starts at `f / 24` seconds and at sample `(f * 44100 + 12) // 24` (the nearest sample, with a half-sample rounded up). A file with no video still uses this 24 fps grid, and the result says so.
- **Edge level.** The level of a cut is the RMS of the 10 ms of audio immediately before the outgoing frame and immediately after the incoming frame. This is the same hop `inspect` uses. A missing edge, because the cut is at the very start or end of the file, is left unmeasured. Digital silence is reported as silence.
- **Rank.** Quieter louder-edge first. Cuts within 1 dB of that quietest edge are one plateau (digital silence ties only with digital silence). On the plateau the cut closest to its middle wins: the center of the outgoing frames on the plateau, and the center of the incoming frames. A smaller step between the two edges breaks a remaining tie, then the earlier frame. The picture is not a tie-break. The best feasible cut is always included. Further cuts are kept only when they are at least 3 frames away from one already returned, so one quiet stretch does not fill the list. The middle of the plateau is what the fixture clips support. The other candidate was the transcript boundary of the removal. That boundary is the far end of a long pause on these recordings, and moving there increased the distance to the cuts Tristan made.
- **Score.** `scores.audio` maps the louder edge from 0 at the file's 10th percentile level to 1 at its 90th. Lower is quieter. `recording_levels` repeats those anchors. The score is uncalibrated. There is no combined score.
- **Picture.** The outgoing picture is the last frame that stays, frame `outgoing_frame - 1`. The incoming picture is the first frame that stays, `incoming_frame`. A cut at frame 0 has no outgoing picture and the picture numbers are left unmeasured. Both frames are scaled to 160×90, one twelfth of 1920×1080, with bilinear filtering, in one ffmpeg decode from the start of the file through the later frame. `measurements.mean_abs_diff` is the mean absolute RGB difference on a 0–255 scale. `measurements.ssim` is SSIM of the Rec. 709 luma, with the standard 11×11 Gaussian window (σ = 1.5). `scores.visual` is `1 - ssim`. Lower is more alike, and it is uncalibrated. It is not a tie-break.
- **Face region.** The same two frames, scaled to 320×180 instead. OpenCV 4's bundled Haar cascade `haarcascade_frontalface_default` looks for a frontal face (`scaleFactor` 1.1, `minNeighbors` 5, minimum box 30×30). That cascade is the lightest detector that finds the face on these talking-head recordings without a separate model file. OpenCV 5 no longer ships the cascade, so the dependency is `opencv-python-headless` 4.x. If several boxes are found, the largest is kept. Each box is padded by 25% of its width and height, clamped to the frame, and the crop is resized to 64×64. The two frames are cropped independently and then resized to the same square, so a face that only shifted is still compared as a face. `measurements.face_mean_abs_diff` and `measurements.face_ssim` are the same RGB difference and luma SSIM as the whole frame. `scores.face` is `1 - face_ssim`. The raw boxes are `outgoing_face_box` and `incoming_face_box` (`x, y, width, height` on the 320×180 frame, before padding), so a disagreement between the two detections is visible. If either frame has no face, the face scores are null and that side is listed under `unmeasured`. The face numbers are not a tie-break and are not combined with the audio score. That crop recenters each face, so a head that only moved does not show up in it.
- **Head position.** The same Haar detector, but the box is the median of up to 5 frames on the kept side of the join: backward from the last outgoing frame, and forward from the first incoming frame. Five frames is about 0.2 s. Frames with no face are left out of the median. A short side uses however many detections it has. `head_dx` and `head_dy` are the incoming center minus the outgoing center, divided by the mean face size (the square root of the box area). `head_shift` is the length of that move. `head_scale` is the absolute change in face size, divided the same way, so a head that got closer to the camera is not invisible. `head_jump` is the hypotenuse of the shift and the scale. One means about one face-width of movement. The shared crop applies the smoothed outgoing box, padded the same 25%, to both frames and resizes both to 64×64. `shared_ssim` and `shared_mean_abs_diff` are the whole-frame measures on that crop, and `scores.head` is `1 - shared_ssim`. A missing box on either side leaves the jump unmeasured. The noise floor is the same jump on two adjacent frames and on frames 24 apart, with the two smoothing windows kept off that pair. It is how a join is compared with ordinary motion in the shot, and it is not a rank. None of these change the rank. Landmarks and pose are still not measured.
- **Warning.** A candidate whose louder edge is above the file's quiet level (halfway between the 10th and 90th percentiles, the same level `inspect` uses) carries a warning. The candidate is still returned.
- **No feasible cut.** The result has `best: null` and an `infeasible` reason. That happens when the windows, the required removal, and the protected ranges have no cut in common, or the range is outside the file. It does not happen because the cut is loud.

`scoring_version` is `audio-level-2` when no frames were read, then `+frame-1`, `+face-1`, and `+head-1` for each picture measurement that was made. `audio-level-1` was the same level with the earliest frame of a tie. The seconds in the result are rounded; `outgoing_frame`, `incoming_frame`, `outgoing_sample`, and `incoming_sample` are the exact positions. `outgoing_picture_frame` and `incoming_picture_frame` are the two frames that were compared.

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

*The whole-frame part of the fast baseline is what the tools measure now. The rest is later.*

Use metrics of increasing cost, not a single full-frame pixel difference:

1. **Fast baseline.** Mean absolute difference and SSIM on downscaled frames either side of the join, and the same two measures on the face region. Both are built, as described in [Milestone 1 request and response](#milestone-1-request-and-response). Neither changes the audio rank. The whole-frame numbers on the fixture clips were too weak to tell joins apart, which is why the face crop was added. Landmarks and pose are still the next item, not this one.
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

*Milestone 1 reports raw audio measurements and a simple audio score, and raw whole-frame measurements when the file has video. The picture does not change the rank. The combined score comes later.*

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
