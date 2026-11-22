import math
import unittest
from pathlib import Path

import numpy as np

from video_transition import levels as lv
from video_transition.levels import Levels, LevelsError
from video_transition.media import MediaInfo, VideoInfo


def make_levels(rms, frame_rate=24):
    rms = np.asarray(rms, dtype=np.float64)
    return Levels(
        rms=rms,
        sample_rate=44100,
        hop_samples=441,
        sample_count=rms.size * 441,
        source_path="E:/clip.mp4",
        frame_rate=frame_rate,
    )


class RmsTest(unittest.TestCase):
    def test_full_scale_square_wave_is_zero_db(self):
        samples = np.full(882, -32768, dtype=np.int16)
        db = lv.to_db(lv.rms_per_hop(samples, 441))
        self.assertEqual(db.tolist(), [0.0, 0.0])

    def test_tail_shorter_than_a_hop_is_left_out(self):
        samples = np.ones(441 * 3 + 100, dtype=np.int16)
        self.assertEqual(lv.rms_per_hop(samples, 441).size, 3)

    def test_digital_silence_is_minus_infinity(self):
        db = lv.to_db(np.array([0.0, 0.5]))
        self.assertEqual(db[0], -math.inf)
        self.assertAlmostEqual(db[1], -6.0206, places=3)

    def test_measure_keeps_time_in_samples(self):
        info = MediaInfo(Path("clip.mp4"), 1.0, "aac", 44100, 1, VideoInfo(1920, 1080, 24.0, 24.0))
        pcm = np.zeros(441 * 100 + 33, dtype="<i2").tobytes()
        levels = lv.measure(info, pcm)
        self.assertEqual(levels.count, 100)
        self.assertEqual(levels.unmeasured_samples, 33)
        self.assertEqual(levels.seconds(100), 1.0)
        self.assertEqual(levels.frame_rate, 24)

    def test_measure_rejects_half_a_sample(self):
        info = MediaInfo(Path("clip.wav"), 1.0, "pcm_s16le", 44100, 1, None)
        with self.assertRaisesRegex(LevelsError, "whole number"):
            lv.measure(info, b"\x00" * 2001)


class PooledTest(unittest.TestCase):
    def test_rms_low_and_high_of_each_run(self):
        overall, low, high = lv.pooled_db(np.array([1.0, 0.0, 0.5, 0.5, 0.25]), 2)
        self.assertAlmostEqual(overall[0], 20 * math.log10(math.sqrt(0.5)), places=6)
        self.assertEqual(low[0], -math.inf)
        self.assertEqual(high[0], 0.0)
        self.assertAlmostEqual(overall[1], lv.to_db(np.array([0.5]))[0], places=6)
        # The last run holds one level.
        self.assertAlmostEqual(overall[2], lv.to_db(np.array([0.25]))[0], places=6)


class QuietSpansTest(unittest.TestCase):
    def test_short_runs_are_left_out(self):
        db = np.array([-70, -70, -30, -70, -70, -70, -30, -70], dtype=float)
        self.assertEqual(lv.quiet_spans(db, -50, 3), [(3, 6)])

    def test_runs_touching_both_ends(self):
        db = np.array([-70, -70, -30, -70, -70], dtype=float)
        self.assertEqual(lv.quiet_spans(db, -50, 2), [(0, 2), (3, 5)])

    def test_digital_silence_is_quiet(self):
        db = np.array([-30, -math.inf, -math.inf, -30], dtype=float)
        self.assertEqual(lv.quiet_spans(db, -50, 2), [(1, 3)])


class DipsTest(unittest.TestCase):
    def test_finds_a_valley_and_its_depth(self):
        # The left side rises to -40 and the right side to -41.
        db = np.array([-40, -42, -55, -41, -41], dtype=float)
        self.assertEqual(lv.find_dips(db, 6.0, 15), [(2, 14.0)])

    def test_shallow_valley_is_left_out(self):
        db = np.array([-40, -43, -40], dtype=float)
        self.assertEqual(lv.find_dips(db, 6.0, 15), [])

    def test_depth_is_the_smaller_side(self):
        db = np.array([-20, -50, -45, -45], dtype=float)
        self.assertEqual(lv.find_dips(db, 6.0, 15), [])

    def test_flat_bottom_is_marked_in_the_middle(self):
        db = np.array([-40, -60, -60, -60, -40], dtype=float)
        self.assertEqual(lv.find_dips(db, 6.0, 15), [(2, 20.0)])

    def test_depth_stops_at_a_lower_level(self):
        # The loud level at index 0 is beyond the deeper dip at index 1.
        db = np.array([-20, -70, -48, -55, -48, -70, -20], dtype=float)
        dips = dict(lv.find_dips(db, 6.0, 15))
        self.assertEqual(dips[3], 7.0)


class FrameTest(unittest.TestCase):
    def test_frames_start_every_1837_and_a_half_samples(self):
        levels = make_levels(np.ones(20))
        starts = {hop: lv.frame_starting_in(levels, hop) for hop in range(10)}
        self.assertEqual(starts[0], 0)
        # Frame 1 starts at sample 1837.5, inside hop 4 (samples 1764 to 2204).
        self.assertEqual(starts[4], 1)
        # Frame 2 starts at sample 3675, inside hop 8 (samples 3528 to 3968).
        self.assertEqual(starts[8], 2)
        self.assertEqual([hop for hop, frame in starts.items() if frame is None],
                         [1, 2, 3, 5, 6, 7, 9])

    def test_audio_only_has_no_frames(self):
        self.assertIsNone(lv.frame_starting_in(make_levels(np.ones(5), frame_rate=None), 0))


if __name__ == "__main__":
    unittest.main()
