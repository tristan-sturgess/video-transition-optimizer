---
name: review-cut
description: >-
  Write the HTML review of one scored cut: the uncut stretch beside the cut,
  the level chart, the two frames at the join with the face box, and the
  scores. Use when reviewing a cut, visualizing scores, comparing the frames
  at a join, or generating the review page. The page reads an optimize or
  evaluate result. It does not search or score.
---

# Review a cut

`scripts/review_page.py` only draws. Search, scoring, and the cut-preview encoder already exist. Do not add them to the page, and do not copy `build_windows` into it.

Run commands from the repository root. Write under `out/`. Do not modify `samples/`.

## What you need

1. The source file named by the analysis.
2. A transcript of that same file, when the chart should show words. Its times are seconds in that file. If the transcript is of a longer recording and the source is a clip cut from it, pass `--origin` as the clip's start in that recording. For a fixture clip that start is `raw_start_s` in `fixtures/manifest.json`, and the transcript is `fixtures/audio/<recording>.json`.
3. An `optimize` or `evaluate` result. The picture scores have to already be in it. The page does not measure them.

## Produce the result

Use an existing result when you have one. Otherwise write a request and run the tool. The request shape is in [README.md](../../../README.md) and [docs/cut-optimization.md](../../../docs/cut-optimization.md).

```bash
uv run video-transition optimize --request out/request.json --output out/candidates.json
```

Use `evaluate` instead when the cut points are already chosen. Add `outgoing_end_s` and `incoming_start_s` to the request. Both times have to be frame boundaries.

For a fixture event, the windows are what `build_windows` in `scripts/run_fixture_eval.py` would pass to `optimize`, in seconds from the start of the clip. Read that function. Do not copy it.

## Write the page

```bash
uv run python scripts/review_page.py --analysis out/candidates.json --transcript out/transcript.json
```

That writes `out/review/candidates/index.html`. `--output` changes the directory. `--title` and `--note` are the heading. Open the HTML file in a browser.

The page plays two seconds on either side of the best cut, uncut and with the cut applied. The level chart is that same stretch. Clicking a score row marks that candidate and shows its two frames. The videos stay on the best cut. The page does not accept or reject the edit.

What the page does itself, because nothing else writes these:

- The uncut excerpt. `preview` only renders the cut applied.
- JPEG stills of the frames the scores compared. The browser draws the face box.
- The interactive chart. It uses the same level measurement as `inspect`. `inspect` does not save that measurement, so the page measures it again.

Leave `out/` uncommitted.
