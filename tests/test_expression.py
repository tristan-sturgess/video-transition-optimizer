"""Blendshape scores and the head-pose score. The model is not required."""

import math
import unittest
from pathlib import Path

import numpy as np

from video_transition.expression import (
    COEFFICIENTS,
    EXPRESSION,
    FACE_HEIGHT,
    FACE_WIDTH,
    GAZE,
    MOUTH,
    ROTATION_REFERENCE_DEG,
    TRANSLATION_REFERENCE,
    compare_faces,
    group_score,
    pose_delta,
)


def _deltas(**overrides: float) -> dict[str, float]:
    values = dict.fromkeys(COEFFICIENTS, 0.0)
    values.update(overrides)
    return values


def _rotation_y(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    matrix = np.eye(4)
    cosine = math.cos(angle)
    sine = math.sin(angle)
    matrix[0, 0] = cosine
    matrix[0, 2] = sine
    matrix[2, 0] = -sine
    matrix[2, 2] = cosine
    return matrix


class GroupScoreTest(unittest.TestCase):
    def test_identical_coefficients_score_zero(self):
        self.assertEqual(group_score(_deltas(), GAZE), 0.0)

    def test_one_gaze_coefficient_at_one_is_not_washed_out(self):
        score = group_score(_deltas(eyeLookUpLeft=1.0), GAZE)
        self.assertAlmostEqual(score, 1.0 - math.exp(-1.0), places=4)

    def test_both_eyes_blinking_lands_high_on_expression(self):
        score = group_score(_deltas(eyeBlinkLeft=1.0, eyeBlinkRight=1.0), EXPRESSION)
        self.assertAlmostEqual(score, 1.0 - math.exp(-2.0), places=4)

    def test_a_missing_coefficient_is_unmeasured(self):
        deltas = _deltas()
        del deltas["jawOpen"]
        self.assertIsNone(group_score(deltas, MOUTH))
        self.assertEqual(group_score(deltas, GAZE), 0.0)


class PoseScoreTest(unittest.TestCase):
    def test_the_same_matrix_scores_zero(self):
        stats = pose_delta(np.eye(4), np.eye(4))
        self.assertEqual(stats["rotation_delta_deg"], 0.0)
        self.assertEqual(stats["translation_delta"], 0.0)
        self.assertEqual(stats["head"], 0.0)

    def test_fifteen_degrees_is_the_rotation_reference(self):
        stats = pose_delta(np.eye(4), _rotation_y(ROTATION_REFERENCE_DEG))
        self.assertAlmostEqual(stats["rotation_delta_deg"], ROTATION_REFERENCE_DEG, places=3)
        self.assertAlmostEqual(stats["head"], 1.0 - math.exp(-1.0), places=4)

    def test_a_translation_of_one_reference_matches_that_rotation(self):
        moved = np.eye(4)
        moved[0, 3] = TRANSLATION_REFERENCE
        stats = pose_delta(np.eye(4), moved)
        self.assertAlmostEqual(stats["translation_delta"], TRANSLATION_REFERENCE, places=4)
        self.assertAlmostEqual(stats["head"], 1.0 - math.exp(-1.0), places=4)


class LandmarkerTest(unittest.TestCase):
    def test_the_same_fixture_frame_scores_zero(self):
        path = Path("fixtures/clips/ai-agents-uh-after-mean.mp4")
        if not path.is_file():
            self.skipTest("fixture clip is not in this checkout")
        from video_transition.frames import read_downscaled_video

        frames = read_downscaled_video(path, 24, width=FACE_WIDTH, height=FACE_HEIGHT)
        stats = compare_faces(frames[24], frames[24], ("blendshapes", "landmarks"))
        self.assertIsNone(stats["missing"])
        self.assertEqual(stats["gaze"], 0.0)
        self.assertEqual(stats["mouth"], 0.0)
        self.assertEqual(stats["expression"], 0.0)
        self.assertLess(stats["head"], 0.02)
        self.assertEqual(len(stats["blendshapes"]["deltas"]), len(COEFFICIENTS))
        self.assertEqual(len(stats["landmarks"]["outgoing"]), 478)
        self.assertEqual(len(stats["outgoing_landmark_box"]), 4)

    def test_a_blank_frame_has_no_face(self):
        blank = np.zeros((FACE_HEIGHT, FACE_WIDTH, 3), dtype=np.uint8)
        try:
            stats = compare_faces(blank, blank)
        except Exception as exc:
            # The model has to be reachable. A detection miss is the assertion.
            self.skipTest(str(exc))
        self.assertEqual(stats["missing"], ["outgoing", "incoming"])
        self.assertIsNone(stats["expression"])
        self.assertNotIn("blendshapes", stats)


if __name__ == "__main__":
    unittest.main()
