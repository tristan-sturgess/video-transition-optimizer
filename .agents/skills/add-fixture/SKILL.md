---
name: add-fixture
description: >-
  Add a recording or a clip to the committed fixture test set under fixtures/.
  Use when creating a test fixture, adding a sample clip, extending the test
  set, recording a cut from a finished edit, or changing fixtures/manifest.json,
  fixtures/clips, or the CLIPS list in scripts/build_fixtures.py.
---

# Add a fixture

A fixture clip is one row in `CLIPS` in `scripts/build_fixtures.py`. The row names a span of a raw recording. The build stores that span plus five seconds on either side. The span is something the finished edit removed, or a filler the edit left in.

What each script prints is in [scripts/README.md](../../../scripts/README.md). Run scripts from the repository root with `uv run python scripts/<name>.py`.

Leave `samples/` and `out/` uncommitted. Commit the changed files under `fixtures/`. The scripts do not modify `samples/`.

`CLIPS` is the list a build writes into `fixtures/manifest.json`. A clip added only to the manifest is dropped the next time the clips are built.

## New recording

1. Put the files in `samples/`, in the same layout as the others. The raw WAV and the raw video go in `original/`. The finished edit is the `.mp4` directly in the sample folder. The checks that search for a final take the only `.mp4` in that folder, so leave a single one there.

2. Add the recording to `RECORDINGS` in `scripts/build_fixtures.py`. Set `video` to `None` when there is no raw video. A recording with no video can have a FLAC and a transcript, as `hiden-context` does, and no clips.

3. Encode the track. This writes `fixtures/audio/<id>.flac` when that file is missing, and does not write the manifest.

   ```bash
   uv run python scripts/build_fixtures.py flac
   ```

4. Add the same id to `RECORDINGS` in `scripts/transcribe_fixtures.py` and run it. This rewrites `fixtures/audio/<id>.json` for every id in that list. Times match the FLAC, which matches the WAV. The first run downloads CrisperWhisper large when it is not cached.

   ```bash
   uv run python scripts/transcribe_fixtures.py
   ```

   To read words before the FLAC exists:

   ```bash
   uv run video-transition transcribe "samples/<folder>/original/<file>.wav" --output out/transcript.json
   ```

   `scripts/transcribe_rest.py` does the same for the paths in its `SOURCES`, writing `out/transcripts/<id>.json`. The committed transcript is the one `transcribe_fixtures.py` writes.

5. When the recording has a finished edit, add the raw WAV and that edit to `PAIRS` in `scripts/align_edits.py` and run it. Read `out/alignments/<id>.json`. A `jump` is a removal. Its ends are coarse, within about 0.25 s. `head` and `tail` are the raw audio before the first match and after the last.

   ```bash
   uv run python scripts/align_edits.py
   ```

6. A recording that has clips also has to be named where the checks load the finished edit: `FINALS` in `scripts/run_fixture_eval.py`, and the `finals` dict in `scripts/explore_align.py`, `scripts/explore_local.py`, and `scripts/explore_splice.py`. A clip whose recording is missing there makes those scripts fail when they reach it.

## New clip

1. Pick the span in seconds of the raw recording. For a removal, the span is what the edit took out. For a kept filler, the span is the filler the edit left in.

2. Add a row to `CLIPS`:

   ```python
   ("<recording>-<short-name>", "<recording>", 12.11, 13.89, "removed-filler-gap",
    "Removed [UH] between \"mean\" and \"My name's Tristan.\""),
   ```

   The id becomes `fixtures/clips/<id>.mp4`. The two times are the start and end of the removed or kept passage in the raw recording, not the frame where the edit cuts. See the note on manifest intervals in [scripts/README.md](../../../scripts/README.md). The recording needs a video path.

   A kind that starts with `kept` is material the edit left in. Any other kind is a removal. Use one of these:

   | Kind | What it marks |
   | --- | --- |
   | `removed-filler-gap` | A filler with quiet on both sides, taken out |
   | `removed-filler-glued` | A filler attached to a word, taken out |
   | `removed-false-start` | A restart, taken out |
   | `removed-aside` | A longer stretch, taken out |
   | `kept-filler-gap` | A filler with quiet on both sides, left in |
   | `kept-filler-glued` | A filler attached to a word, left in |

3. Build the clips. This re-encodes every clip, and rewrites `fixtures/manifest.json` from `CLIPS`. Each clip is the event plus five seconds on either side, clamped to the file. The picture is re-encoded, so the frames are not the original pixels. The audio is that stretch of the WAV.

   ```bash
   uv run python scripts/build_fixtures.py clips
   ```

   `uv run python scripts/build_fixtures.py` runs the FLAC step and then the clips. Dropping a row from `CLIPS` removes it from the manifest on the next clips build. Delete the mp4 yourself. The script leaves the file in place.

4. Check the new clip against the finished edit before committing it.

   ```bash
   uv run python scripts/explore_splice.py
   uv run python scripts/explore_local.py
   uv run python scripts/explore_align.py
   uv run python scripts/explore_events.py
   uv run python scripts/explore_levels.py
   ```

   `explore_splice.py` prints three scores. `splice` is the audio just before the span joined to the audio just after it. `uncut` is the span left in. `mid` is the middle of the span. A removal has a high splice score and a low mid score. A kept filler has a high mid score.

   `explore_local.py` prints `final_gap`. Near zero means the audio before the span and the audio after it meet in the final, which is a removal. A gap about as long as the span means the span is still there.

   `explore_align.py` prints, for each removed clip, the delta from the manifest interval to the nearest recovered cut. A kept clip is skipped.

   `explore_events.py` shows which transcript words overlap the event. `explore_levels.py` shows the level at the manifest cut and at the transcript boundary. A large level at the manifest cut, with quiet at the boundary, means the interval is cutting a sound the transcript placed elsewhere.

5. To compare the tools with the set, including the new clip:

   ```bash
   uv run python scripts/run_fixture_eval.py
   uv run python scripts/summarize_results.py
   uv run python scripts/render_previews.py
   ```

   The eval reads `samples/` and writes the four JSON files under `out/`. The previews go to `out/previews/`.
