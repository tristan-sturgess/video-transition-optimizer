import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from video_transition.cli import run
from video_transition.cuts import (
    CutError,
    apply_expression,
    apply_visual,
    evaluate,
    frame_at,
    frame_sample,
    nearest_frame,
    optimize,
    parse_request,
)
from video_transition.expression import FACE_HEIGHT, FACE_WIDTH
from video_transition.frames import FRAME_HEIGHT, FRAME_WIDTH, compare_frames


def source():
    return {
        "path": "clip.wav",
        "duration_seconds": 1.5,
        "sample_rate": 44100,
        "channels": 1,
        "frame_rate": 24,
        "video": False,
    }


def loud_silence_loud():
    """Half a second of tone, half a second of silence, half a second of tone."""
    loud = np.full(22050, 8000, dtype=np.int16)
    quiet = np.zeros(22050, dtype=np.int16)
    return np.concatenate([loud, quiet, loud])


def request(**overrides):
    data = {
        "outgoing_window_s": [0.40, 0.70],
        "incoming_window_s": [0.80, 1.10],
        "constraints": {"required_removal_s": [0.70, 0.80]},
        "top_k": 5,
    }
    data.update(overrides)
    return parse_request(data, need_cut=False)


class FrameTimeTest(unittest.TestCase):
    def test_frame_samples_round_the_half_sample_up(self):
        self.assertEqual(frame_sample(0), 0)
        self.assertEqual(frame_sample(1), 1838)
        self.assertEqual(frame_sample(2), 3675)
        self.assertEqual(nearest_frame(1.0), 24)
        self.assertEqual(frame_at(1.0), 24)
        self.assertIsNone(frame_at(1.0 + 0.01))


class OptimizeTest(unittest.TestCase):
    def test_best_cut_is_in_the_silence_and_keeps_the_removal(self):
        result = optimize(loud_silence_loud(), 1.5, request(), source())
        best = result["best"]
        self.assertIsNone(result["infeasible"])
        self.assertGreaterEqual(best["outgoing_end_s"], 0.5)
        self.assertLessEqual(best["outgoing_end_s"], 0.70)
        self.assertGreaterEqual(best["incoming_start_s"], 0.80)
        self.assertLessEqual(best["incoming_start_s"], 1.0)
        self.assertEqual(best["scores"]["audio"], 0.0)
        self.assertIn("digital silence", " ".join(best["warnings"]))
        self.assertIn("visual_discontinuity", result["unmeasured"])
        self.assertIn("expression", result["unmeasured"])
        self.assertIn("head_pose", result["unmeasured"])
        self.assertIn("motion_discontinuity", result["unmeasured"])
        self.assertEqual(result["confidence"], "uncalibrated")

    def test_a_loud_cut_is_still_returned(self):
        # The windows only cover the loud half, so the best feasible cut is still loud.
        loud = np.concatenate([
            np.full(22050, 8000, dtype=np.int16),
            np.full(22050, 400, dtype=np.int16),
        ])
        asked = request(
            outgoing_window_s=[0.10, 0.20],
            incoming_window_s=[0.25, 0.40],
            constraints={"required_removal_s": [0.20, 0.25]},
        )
        result = optimize(loud, 1.0, asked, source())
        self.assertIsNone(result["infeasible"])
        self.assertGreater(result["best"]["measurements"]["louder_edge_db"], -20)
        self.assertGreater(result["best"]["scores"]["audio"], 0.5)
        self.assertTrue(any("quiet level" in note for note in result["best"]["warnings"]))

    def test_required_removal_cannot_be_left_in(self):
        result = optimize(loud_silence_loud(), 1.5, request(), source())
        for candidate in [result["best"], *result["alternatives"]]:
            self.assertLessEqual(candidate["outgoing_end_s"], 0.70 + 1e-6)
            self.assertGreaterEqual(candidate["incoming_start_s"], 0.80 - 1e-6)

    def test_protected_speech_is_not_cut(self):
        asked = request(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 0.55]],
            }
        )
        result = optimize(loud_silence_loud(), 1.5, asked, source())
        self.assertIsNone(result["infeasible"])
        self.assertGreaterEqual(result["best"]["outgoing_end_s"], 0.55)

    def test_protected_speech_covering_the_window_is_infeasible(self):
        asked = request(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 1.2]],
            }
        )
        result = optimize(loud_silence_loud(), 1.5, asked, source())
        self.assertIsNone(result["best"])
        self.assertIn("protected speech", result["infeasible"])
        self.assertIsNone(result["best"])

    def test_contradictory_window_has_no_score(self):
        asked = request(outgoing_window_s=[0.90, 1.10])
        result = optimize(loud_silence_loud(), 1.5, asked, source())
        self.assertIsNone(result["best"])
        self.assertIn("required removal", result["infeasible"])

    def test_a_flat_silence_uses_the_middle_of_the_quiet_run(self):
        silence = np.zeros(44100 * 2, dtype=np.int16)
        asked = request(
            outgoing_window_s=[0.2, 0.8],
            incoming_window_s=[1.2, 1.8],
            constraints={"required_removal_s": [0.8, 1.2]},
        )
        result = optimize(silence, 2.0, asked, source())
        # Frames 5..19 and 29..43 are the plateau. Its center is frame 12 and 36.
        self.assertEqual(result["best"]["outgoing_frame"], 12)
        self.assertEqual(result["best"]["incoming_frame"], 36)
        self.assertEqual(result["scoring_version"], "audio-level-2")

    def test_diverse_cuts_are_not_adjacent_frames(self):
        silence = np.zeros(44100 * 2, dtype=np.int16)
        asked = request(
            outgoing_window_s=[0.2, 0.8],
            incoming_window_s=[1.2, 1.8],
            constraints={"required_removal_s": [0.8, 1.2]},
            top_k=5,
        )
        result = optimize(silence, 2.0, asked, source())
        frames = [(result["best"]["outgoing_frame"], result["best"]["incoming_frame"])]
        frames += [
            (item["outgoing_frame"], item["incoming_frame"]) for item in result["alternatives"]
        ]
        self.assertGreater(len(frames), 1)
        for earlier, later in zip(frames, frames[1:]):
            self.assertGreaterEqual(max(abs(earlier[0] - later[0]), abs(earlier[1] - later[1])), 3)

    def test_same_request_returns_the_same_frames(self):
        samples = loud_silence_loud()
        asked = request()
        first = optimize(samples, 1.5, asked, source())
        second = optimize(samples, 1.5, asked, source())
        self.assertEqual(first["best"]["outgoing_frame"], second["best"]["outgoing_frame"])
        self.assertEqual(first["best"]["incoming_frame"], second["best"]["incoming_frame"])

    def test_a_cut_at_the_start_does_not_invent_a_level(self):
        samples = loud_silence_loud()
        asked = parse_request(
            {"outgoing_end_s": 0.0, "incoming_start_s": 1.0},
            need_cut=True,
        )
        result = evaluate(samples, 1.5, asked, source())
        self.assertIsNone(result["best"]["scores"]["audio"])
        self.assertIn("outgoing_edge_db", result["best"]["unmeasured"])
        self.assertIsNotNone(result["best"]["measurements"]["incoming_edge_db"])


class EvaluateTest(unittest.TestCase):
    def test_scores_the_frame_it_was_given(self):
        samples = loud_silence_loud()
        # Frame 16 is 0.666... s and frame 20 is 0.833... s, both in the silence.
        asked = parse_request(
            {
                "outgoing_end_s": 16 / 24,
                "incoming_start_s": 20 / 24,
                "constraints": {"required_removal_s": [0.70, 0.80]},
            },
            need_cut=True,
        )
        result = evaluate(samples, 1.5, asked, source())
        self.assertEqual(result["best"]["outgoing_frame"], 16)
        self.assertEqual(result["best"]["incoming_frame"], 20)
        self.assertEqual(result["analysis"]["mode"], "exact")
        self.assertEqual(result["best"]["scores"]["audio"], 0.0)

    def test_a_time_between_frames_is_an_error(self):
        samples = loud_silence_loud()
        asked = parse_request(
            {"outgoing_end_s": 0.76, "incoming_start_s": 21 / 24},
            need_cut=True,
        )
        with self.assertRaisesRegex(CutError, "not a frame boundary"):
            evaluate(samples, 1.5, asked, source())

    def test_cutting_protected_speech_is_not_scored(self):
        samples = loud_silence_loud()
        asked = parse_request(
            {
                "outgoing_end_s": 12 / 24,
                "incoming_start_s": 20 / 24,
                "constraints": {"protected_speech_s": [[0.4, 0.6]]},
            },
            need_cut=True,
        )
        result = evaluate(samples, 1.5, asked, source())
        self.assertIsNone(result["best"])
        self.assertIn("protected speech", result["infeasible"])


class RequestTest(unittest.TestCase):
    def test_split_edits_and_a_second_file_are_refused(self):
        with self.assertRaisesRegex(CutError, "split"):
            parse_request(
                {
                    "outgoing_window_s": [0.1, 0.2],
                    "incoming_window_s": [0.3, 0.4],
                    "constraints": {"allow_split_audio_video": True},
                },
                need_cut=False,
            )
        with self.assertRaisesRegex(CutError, "one file"):
            parse_request(
                {
                    "source": "a.mp4",
                    "source_b": "b.mp4",
                    "outgoing_window_s": [0.1, 0.2],
                    "incoming_window_s": [0.3, 0.4],
                },
                need_cut=False,
            )


class VisualTest(unittest.TestCase):
    def test_identical_frames_score_zero(self):
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        frame[..., 1] = 40
        stats = compare_frames(frame, frame.copy())
        self.assertEqual(stats["mean_abs_diff"], 0.0)
        self.assertEqual(stats["ssim"], 1.0)
        self.assertEqual(stats["visual"], 0.0)

    def test_a_different_frame_scores_higher(self):
        left = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        right = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 255, dtype=np.uint8)
        stats = compare_frames(left, right)
        self.assertGreater(stats["mean_abs_diff"], 200)
        self.assertLess(stats["ssim"], 0.2)
        self.assertGreater(stats["visual"], 0.8)

    def test_visual_numbers_do_not_change_the_audio_order(self):
        samples = loud_silence_loud()
        asked = request()
        result = optimize(samples, 1.5, asked, source())
        before = [
            (result["best"]["outgoing_frame"], result["best"]["incoming_frame"]),
            *[
                (item["outgoing_frame"], item["incoming_frame"])
                for item in result["alternatives"]
            ],
        ]
        frames = np.zeros((40, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        frames[0, :, :, 0] = 255
        apply_visual(result, frames, 0)
        after = [
            (result["best"]["outgoing_frame"], result["best"]["incoming_frame"]),
            *[
                (item["outgoing_frame"], item["incoming_frame"])
                for item in result["alternatives"]
            ],
        ]
        self.assertEqual(before, after)
        self.assertNotIn("visual_discontinuity", result["unmeasured"])
        self.assertIn("expression", result["unmeasured"])
        self.assertIn("head_pose", result["unmeasured"])
        self.assertIn("motion_discontinuity", result["unmeasured"])
        self.assertEqual(result["scoring_version"], "audio-level-2+frame-1")
        self.assertIsNotNone(result["best"]["scores"]["visual"])
        self.assertIn("mean_abs_diff", result["best"]["measurements"])
        self.assertEqual(
            result["best"]["outgoing_picture_frame"],
            result["best"]["outgoing_frame"] - 1,
        )
        self.assertEqual(
            result["best"]["incoming_picture_frame"],
            result["best"]["incoming_frame"],
        )

    def test_a_cut_at_frame_zero_leaves_the_picture_unmeasured(self):
        samples = loud_silence_loud()
        asked = parse_request(
            {"outgoing_end_s": 0.0, "incoming_start_s": 1.0},
            need_cut=True,
        )
        result = evaluate(samples, 1.5, asked, source())
        frames = np.zeros((30, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        apply_visual(result, frames, 0)
        self.assertIsNone(result["best"]["scores"]["visual"])
        self.assertIn("visual", result["best"]["unmeasured"])
        self.assertIn("visual_discontinuity", result["unmeasured"])


class ExpressionRequestTest(unittest.TestCase):
    def test_detail_accepts_blendshapes_and_landmarks(self):
        asked = parse_request(
            {
                "outgoing_window_s": [0.1, 0.2],
                "incoming_window_s": [0.3, 0.4],
                "detail": ["landmarks", "blendshapes", "blendshapes"],
            },
            need_cut=False,
        )
        self.assertEqual(asked.detail, ("landmarks", "blendshapes"))

    def test_an_unknown_detail_is_refused(self):
        with self.assertRaisesRegex(CutError, "detail"):
            parse_request(
                {
                    "outgoing_window_s": [0.1, 0.2],
                    "incoming_window_s": [0.3, 0.4],
                    "detail": ["pose"],
                },
                need_cut=False,
            )

    def test_expression_numbers_do_not_change_the_audio_order(self):
        samples = loud_silence_loud()
        result = optimize(samples, 1.5, request(), source())
        before = result["best"]["outgoing_frame"]
        frames = np.zeros((40, FACE_HEIGHT, FACE_WIDTH, 3), dtype=np.uint8)

        def fake(outgoing, incoming, detail=()):
            payload = {
                "gaze": 0.2,
                "mouth": 0.3,
                "expression": 0.4,
                "head": 0.5,
                "rotation_delta_deg": 3.0,
                "translation_delta": 0.4,
                "outgoing_landmark_box": [10, 20, 30, 40],
                "incoming_landmark_box": [12, 22, 30, 40],
                "missing": None,
                "missing_coefficients": [],
                "missing_pose": False,
            }
            if "blendshapes" in detail:
                payload["blendshapes"] = {"deltas": {"jawOpen": 0.2}}
            return payload

        apply_expression(result, frames, 0, ("blendshapes",), fake)
        self.assertEqual(result["best"]["outgoing_frame"], before)
        self.assertEqual(result["scoring_version"], "audio-level-2+expression-1+pose-1")
        self.assertNotIn("expression", result["unmeasured"])
        self.assertNotIn("head_pose", result["unmeasured"])
        self.assertEqual(result["best"]["scores"]["gaze"], 0.2)
        self.assertEqual(result["best"]["scores"]["head"], 0.5)
        self.assertEqual(result["best"]["measurements"]["rotation_delta_deg"], 3.0)
        self.assertIn("blendshapes", result["best"]["measurements"])
        self.assertNotIn("landmarks", result["best"]["measurements"])

    def test_a_missing_face_is_named(self):
        result = optimize(loud_silence_loud(), 1.5, request(), source())
        frames = np.zeros((40, FACE_HEIGHT, FACE_WIDTH, 3), dtype=np.uint8)

        def fake(outgoing, incoming, detail=()):
            return {
                "gaze": None,
                "mouth": None,
                "expression": None,
                "head": None,
                "rotation_delta_deg": None,
                "translation_delta": None,
                "outgoing_landmark_box": None,
                "incoming_landmark_box": [1, 2, 3, 4],
                "missing": ["outgoing"],
                "missing_coefficients": [],
                "missing_pose": False,
            }

        apply_expression(result, frames, 0, (), fake)
        self.assertEqual(result["scoring_version"], "audio-level-2")
        self.assertIn("expression", result["unmeasured"])
        self.assertIn("expression:outgoing", result["best"]["unmeasured"])
        self.assertIsNone(result["best"]["scores"]["mouth"])


class CommandTest(unittest.TestCase):
    def test_optimize_writes_the_same_cut_the_library_does(self):
        samples = loud_silence_loud()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "clip.wav"
            with wave.open(str(wav), "w") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(44100)
                handle.writeframes(samples.tobytes())
            request_path = root / "request.json"
            output = root / "out.json"
            body = {
                "source": str(wav),
                "outgoing_window_s": [0.40, 0.70],
                "incoming_window_s": [0.80, 1.10],
                "constraints": {"required_removal_s": [0.70, 0.80]},
            }
            request_path.write_text(json.dumps(body), encoding="utf-8")
            code = run(["optimize", "--request", str(request_path), "--output", str(output)])
            self.assertEqual(code, 0)
            written = json.loads(output.read_text(encoding="utf-8"))
            direct = optimize(samples, 1.5, request(), source())
            self.assertEqual(written["best"]["outgoing_frame"], direct["best"]["outgoing_frame"])
            self.assertEqual(written["best"]["incoming_frame"], direct["best"]["incoming_frame"])
            self.assertTrue(written["analysis"]["notes"])


if __name__ == "__main__":
    unittest.main()
