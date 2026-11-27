# Fixture scripts

Scripts that built `fixtures/` and that check the tools against the finished edits. Run one from the repository root:

```bash
uv run python scripts/<name>.py
```

`ffmpeg` and `ffprobe` need to be on `PATH`. A script that reads a raw recording or a finished edit needs `samples/` on this machine. Generated files go under `out/`, which git ignores. The scripts do not modify `samples/`.

Adding a recording or a clip follows [.agents/skills/add-fixture/SKILL.md](../.agents/skills/add-fixture/SKILL.md). Reviewing one scored cut follows [.agents/skills/review-cut/SKILL.md](../.agents/skills/review-cut/SKILL.md).

## Build the set

- `build_fixtures.py` encodes the FLACs and the clips, and writes `fixtures/manifest.json` from the `CLIPS` list in the script. The argument is `flac`, `clips`, or `all` (the default). `flac` writes a missing `fixtures/audio/<id>.flac` and leaves an existing one in place. `clips` re-encodes every clip and rewrites the manifest.
- `transcribe_fixtures.py` writes the committed transcript beside each fixture FLAC. Times match that file, which matches the WAV. It rewrites every transcript named in its `RECORDINGS` list.
- `transcribe_rest.py` transcribes the raw WAVs listed in its `SOURCES` into `out/transcripts/<id>.json`.

## Find the cuts

- `align_edits.py` treats each finished edit as a continuous piece of its raw audio. A jump forward in the raw is a removal. It writes `out/alignments/<id>.json`. The ends are coarse, within about 0.25 s.
- `measure_finished_cuts.py` pins those joins to frames and scores them. The constant crop of each finished edit is described in [Using the samples](../docs/roadmap.md#using-the-samples). It writes `out/baseline/finished-cuts.json` and `out/baseline/summary.md`: one row per cut, with the audio and picture scores, plus the same picture scores on uncut pairs of frames. The hand-made cuts are a reference for reading the numbers, not a target. Pass a recording id to run one, or no argument for all four. Needs `out/alignments/<id>.json` from `align_edits.py`.
- `explore_splice.py` scores, for every clip, the audio joined as if the span were removed, the span left uncut, and the middle of the span. The higher score is the version the finished edit contains.
- `explore_local.py` locates the audio just before each event and the audio just after it. `final_gap` near zero means those two pieces meet in the final.
- `explore_align.py` recovers cuts from each finished edit and prints how far each removed clip's manifest interval is from the nearest recovered cut.
- `explore_events.py` prints the transcript words around each event, and marks the ones that overlap it.
- `explore_levels.py` prints the audio level at the manifest cut and at the transcript boundary of the same span.
- `explore_corr.py` checks that one known stretch of the ai-agents raw audio is found in the final. The times are written in the file.
- `explore_odd.py` does the same check for four hardcoded ai-agents spans.
- `explore_sweep.py` steps through those same spans, 0.4 s at a time, and prints which slices match the final.

## Compare the tools

- `run_fixture_eval.py` runs `optimize` on every clip and compares the result with the manifest interval. It reads the raw WAV and the finished edit from `samples/`, and writes `out/fixture-results.json`, `out/video-summary.json`, `out/face-summary.json`, and `out/head-summary.json`. The interval is not the edit boundary. In `fixtures/manifest.json`, `event_start_s` and `event_end_s` label the removed passage. For the 16 removed-clip fixtures the event overlaps what was actually removed (a median of 0.92 of the event lies inside it), but the measured cut starts a median of 0.26 s later than `event_start_s`, about six frames at 24 fps, and only one event sits fully inside the measured removal. A comparison against the manifest is therefore against times that are about a quarter of a second early.
- `summarize_results.py` prints one block per clip from `out/fixture-results.json`.
- `stats.py` counts how close the tool's cuts are to the manifest intervals, in frames, and whether the tool is quieter than a cut at the transcript boundary. It uses the same manifest interval as `run_fixture_eval.py`; see the note there on what those times mean.
- `print_visual.py` prints the whole-frame comparison from `out/video-summary.json`.
- `print_face.py` prints the face comparison from `out/face-summary.json`.
- `render_previews.py` renders review clips under `out/previews/` from the latest results file. A removal gets the tool's cut and the manifest interval. A kept filler gets the tool's cut only. An existing preview larger than 100 KB is left in place.
- `review_page.py` writes `out/review/<name>/index.html` from an `optimize` or `evaluate` result. It does not search or score. The page plays two seconds on either side of the best cut, once uncut and once with that cut applied, draws the level marks `inspect` would draw for that same stretch, shows the two frames at the selected join with the face box on each, and lists every returned candidate. An existing preview or still whose frames still match is left in place. Pass `--transcript` for the words. `--origin` subtracts a start time when that transcript belongs to a longer recording.
- `probe_faces.py` counts Haar face hits on every clip, one frame a second, at 320×180.
- `probe_audio_fixes.py` rescores two ranking ideas on the current clips: the silence tie-break, and protection of the neighboring words. Audio only.
