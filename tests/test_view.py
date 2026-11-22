import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from video_transition import plot, view
from video_transition.levels import Levels, LevelsError
from video_transition.view import Transcript, Word


def make_levels(db, frame_rate=24):
    rms = 10.0 ** (np.asarray(db, dtype=np.float64) / 20.0)
    return Levels(
        rms=rms,
        sample_rate=44100,
        hop_samples=441,
        sample_count=rms.size * 441,
        source_path="E:/clip.mp4",
        frame_rate=frame_rate,
    )


def speech_then_pause(seconds=4):
    """Loud for the first half of every second, quiet for the second half."""
    db = np.tile(np.concatenate([np.full(50, -30.0), np.full(50, -70.0)]), seconds)
    return make_levels(db)


class RangeTest(unittest.TestCase):
    def test_range_grows_to_whole_levels(self):
        levels = make_levels(np.full(1000, -40.0))
        start, end, notes = view.resolve_range(levels, 1.234, 1.301)
        self.assertEqual((start, end, notes), (123, 131, []))

    def test_default_is_the_whole_recording(self):
        levels = make_levels(np.full(1000, -40.0))
        self.assertEqual(view.resolve_range(levels, None, None)[:2], (0, 1000))

    def test_end_past_the_recording_is_cut_back_with_a_note(self):
        levels = make_levels(np.full(1000, -40.0))
        start, end, notes = view.resolve_range(levels, 9.0, 30.0)
        self.assertEqual((start, end), (900, 1000))
        self.assertIn("10.000 s", notes[0])

    def test_bad_ranges_are_errors(self):
        levels = make_levels(np.full(1000, -40.0))
        with self.assertRaisesRegex(LevelsError, "after --start"):
            view.resolve_range(levels, 5.0, 5.0)
        with self.assertRaisesRegex(LevelsError, "only up to 10.000"):
            view.resolve_range(levels, 12.0, 13.0)
        with self.assertRaisesRegex(LevelsError, "starts at 0"):
            view.resolve_range(levels, -1.0, 3.0)


class ScaleTest(unittest.TestCase):
    def test_quiet_default_is_halfway_between_the_recording_levels(self):
        scale = view.measure_scale(np.concatenate([np.full(50, -30.0), np.full(50, -70.0)]), None)
        self.assertEqual((scale.low_db, scale.high_db, scale.quiet_db), (-70.0, -30.0, -50.0))
        self.assertFalse(scale.quiet_was_given)
        self.assertEqual((scale.axis_bottom_db, scale.axis_top_db), (-70.0, -30.0))

    def test_given_quiet_level_is_used(self):
        scale = view.measure_scale(np.full(10, -40.0), -45.0)
        self.assertEqual(scale.quiet_db, -45.0)
        self.assertTrue(scale.quiet_was_given)

    def test_digital_silence_does_not_break_the_scale(self):
        db = np.concatenate([np.full(50, -np.inf), np.full(50, -20.0)])
        scale = view.measure_scale(db, None)
        self.assertEqual(scale.quiet_db, -60.0)


class BuildTest(unittest.TestCase):
    def test_words_and_marks_in_the_range(self):
        transcript = Transcript(
            [Word("before", 0.1, 0.4), Word("[UM]", 1.1, 1.4), Word("after", 3.0, 3.4)],
            without_time=0,
            source_path="E:/clip.mp4",
        )
        shown = view.build(speech_then_pause(), transcript, 1.0, 2.0, None, 1410)
        self.assertEqual([word.text for word in shown.words], ["[UM]"])
        self.assertEqual([(s.label, s.start_hop, s.end_hop) for s in shown.quiet], [("A", 150, 200)])
        self.assertEqual(shown.dips, [])
        self.assertEqual(shown.notes, [])

    def test_a_quiet_span_keeps_its_real_ends_outside_the_range(self):
        shown = view.build(speech_then_pause(), None, 1.6, 1.8, None, 1410)
        self.assertEqual([(s.start_hop, s.end_hop) for s in shown.quiet], [(150, 200)])

    def test_dips_are_not_marked_on_a_wide_range(self):
        shown = view.build(speech_then_pause(), None, None, None, None, 100)
        self.assertIsNone(shown.dips)

    def test_only_the_longest_quiet_spans_get_a_label(self):
        shown = view.build(speech_then_pause(seconds=30), None, None, None, None, 10000)
        self.assertEqual(len(shown.quiet), 30)
        self.assertEqual(len(shown.labelled_quiet), 26)
        self.assertEqual(shown.labelled_quiet[-1].label, "Z")

    def test_transcript_from_another_file_is_noted(self):
        transcript = Transcript([], without_time=2, source_path="E:/other.wav")
        shown = view.build(speech_then_pause(), transcript, None, None, None, 1410)
        self.assertIn("2 words", shown.notes[0])
        self.assertIn("E:/other.wav", shown.notes[1])


class ReportTest(unittest.TestCase):
    def test_table_has_a_row_per_level_with_word_mark_and_frame(self):
        transcript = Transcript([Word("[UM]", 1.4, 1.52)], 0, "E:/clip.mp4")
        shown = view.build(speech_then_pause(), transcript, 1.48, 1.52, None, 1410)
        rows = view.report(shown, None, table=True).split("levels (one row per 10 ms")[1]
        self.assertIn("1.480    -30.0        [UM]", rows)
        self.assertIn("1.500    -70.0  A     [UM]  frame 36 starts at 1.500", rows)
        self.assertNotIn("warning", rows)

    def test_wide_table_says_how_to_get_every_level(self):
        shown = view.build(speech_then_pause(seconds=10), None, 2.0, 10.0, None, 1410)
        text = view.report(shown, None, table=True)
        self.assertIn("each row covers 30 ms", text)
        self.assertIn("--start 2.000 --end 5.000", text)

    def test_no_transcript_is_said(self):
        shown = view.build(speech_then_pause(), None, None, None, None, 1410)
        self.assertIn("no transcript was given", view.report(shown, None, table=False))

    def test_digital_silence_prints_as_minus_infinity(self):
        levels = make_levels(np.full(100, -40.0))
        levels.rms[10:20] = 0.0
        shown = view.build(levels, None, 0.0, 0.3, -50.0, 1410)
        self.assertIn("-inf", view.report(shown, None, table=True))


class ImageTest(unittest.TestCase):
    def test_detailed_and_wide_images(self):
        levels = speech_then_pause(seconds=30)
        transcript = Transcript([Word("so", 1.0, 1.2), Word("[UM]", 1.2, 1.5)], 0, "E:/clip.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            near = view.build(levels, transcript, 0.5, 2.5, None, plot.DETAIL_HOPS)
            note = plot.draw(near, Path(tmp) / "near.png")
            self.assertTrue(note.path.is_file())
            self.assertEqual((note.hops_per_step, note.words_labelled, note.frames_drawn),
                             (1, 2, True))
            self.assertNotIn("warning", view.report(near, note, table=False))

            wide = view.build(levels, transcript, None, None, None, plot.DETAIL_HOPS)
            note = plot.draw(wide, Path(tmp) / "wide.png")
            self.assertEqual((note.hops_per_step, note.frames_drawn), (3, False))
            text = view.report(wide, note, table=False)
            self.assertIn("warning: this range is 30.000 s", text)
            self.assertIn("Each step drawn covers 30 ms", text)
            self.assertIn("--start 0.000 --end 14.100", text)


class TranscriptTest(unittest.TestCase):
    def test_words_without_a_time_are_counted_not_placed(self):
        payload = {
            "source": {"path": "E:/clip.mp4"},
            "words": [
                {"word": "So", "start": 0.1, "end": 0.3},
                {"word": "lost", "start": None, "end": 0.5},
                {"word": "back", "start": 0.9, "end": 0.7},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transcript.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            transcript = view.load_transcript(path)
        self.assertEqual(transcript.words, [Word("So", 0.1, 0.3)])
        self.assertEqual(transcript.without_time, 2)
        self.assertEqual(transcript.source_path, "E:/clip.mp4")

    def test_unreadable_transcript_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "transcript.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(LevelsError, "not a transcript"):
                view.load_transcript(path)


if __name__ == "__main__":
    unittest.main()
