"""Picture search, and the frame lists on the audio search."""

import io
import json
import math
import tempfile
import unittest
import wave
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_transition.cli import run
from video_transition.cuts import (
    CutError,
    _feasible_pairs,
    _measure_edges,
    _prepare,
    evaluate,
    face_sum,
    frames_needed,
    match,
    optimize,
    parse_request,
)
from video_transition.expression import COEFFICIENTS, FACE_HEIGHT, FACE_WIDTH
from video_transition.frames import FRAME_HEIGHT, FRAME_WIDTH


def audio_source():
    return {
        "path": "clip.wav",
        "duration_seconds": 1.5,
        "sample_rate": 44100,
        "channels": 1,
        "frame_rate": 24,
        "video": False,
    }


def picture_source():
    info = audio_source()
    info["path"] = "clip.mp4"
    info["video"] = True
    return info


def loud_silence_loud():
    loud = np.full(22050, 8000, dtype=np.int16)
    quiet = np.zeros(22050, dtype=np.int16)
    return np.concatenate([loud, quiet, loud])


def ask(**overrides):
    data = {
        "outgoing_window_s": [0.40, 0.70],
        "incoming_window_s": [0.80, 1.10],
        "constraints": {"required_removal_s": [0.70, 0.80]},
        "top_k": 5,
    }
    data.update(overrides)
    return parse_request(data, need_cut=False)


def arrays(count=40):
    visual = np.zeros((count, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    faces = np.zeros((count, FACE_HEIGHT, FACE_WIDTH, 3), dtype=np.uint8)
    for index in range(count):
        faces[index, 0, 0, 0] = index
    return visual, faces


def face_stats(gaze, mouth=0.0, expression=0.0, head=0.0, missing=None):
    present = missing is None
    return {
        "gaze": None if not present else gaze,
        "mouth": None if not present else mouth,
        "expression": None if not present else expression,
        "head": None if not present else head,
        "rotation_delta_deg": 1.25 if present else None,
        "translation_delta": 0.5 if present else None,
        "outgoing_landmark_box": None if missing and "outgoing" in missing else [1, 2, 3, 4],
        "incoming_landmark_box": None if missing and "incoming" in missing else [5, 6, 7, 8],
        "missing": missing,
        "missing_coefficients": [],
        "missing_pose": False,
    }


def candidates(result):
    if result["best"] is None:
        return []
    return [result["best"], *result["alternatives"]]


class FaceSumTest(unittest.TestCase):
    def test_the_sum_is_the_four_scores(self):
        scores = {"gaze": 0.25, "mouth": 0.25, "expression": 0.25, "head": 0.25}
        self.assertEqual(face_sum(scores), 1.0)

    def test_a_missing_score_has_no_sum(self):
        self.assertIsNone(face_sum({"gaze": 0.1, "mouth": 0.2, "expression": 0.3}))
        self.assertIsNone(
            face_sum({"gaze": 0.1, "mouth": None, "expression": 0.3, "head": 0.4})
        )
        self.assertIsNone(face_sum({}))


class ConsideredFramesTest(unittest.TestCase):
    def test_every_feasible_frame_is_listed_with_its_edge(self):
        samples = loud_silence_loud()
        asked = ask(top_k=1)
        result = optimize(samples, 1.5, asked, audio_source())
        edges, _scale, limit, notes = _prepare(samples, 1.5)
        pairs, reason, _count = _feasible_pairs(asked, limit, notes)
        self.assertIsNone(reason)
        self.assertEqual(result["analysis"]["returned"], 1)
        self.assertEqual(
            [item["frame"] for item in result["considered"]["outgoing"]],
            sorted({pair[0] for pair in pairs}),
        )
        self.assertEqual(
            [item["frame"] for item in result["considered"]["incoming"]],
            sorted({pair[1] for pair in pairs}),
        )
        self.assertGreater(len(result["considered"]["outgoing"]), 1)
        self.assertGreater(len(result["considered"]["incoming"]), 1)
        self.assertIn(
            result["best"]["outgoing_frame"],
            [item["frame"] for item in result["considered"]["outgoing"]],
        )
        for side, row in (
            ("outgoing", edges.before),
            ("incoming", edges.after),
        ):
            for item in result["considered"][side]:
                raw = float(row[item["frame"]])
                if math.isnan(raw):
                    self.assertIsNone(item["edge_db"])
                    self.assertTrue(item["unmeasured"])
                elif math.isinf(raw):
                    self.assertIsNone(item["edge_db"])
                    self.assertTrue(item["silence"])
                    self.assertNotIn("unmeasured", item)
                else:
                    self.assertEqual(item["edge_db"], round(raw, 2))
                    self.assertNotIn("silence", item)
                    self.assertNotIn("unmeasured", item)
        self.assertTrue(any(item.get("silence") for item in result["considered"]["outgoing"]))
        self.assertTrue(any(isinstance(item["edge_db"], float) for item in result["considered"]["outgoing"]))
        json.dumps(result, allow_nan=False)

    def test_the_first_frame_has_no_outgoing_edge(self):
        samples = np.zeros(44100, dtype=np.int16)
        asked = parse_request(
            {
                "outgoing_window_s": [0.0, 0.15],
                "incoming_window_s": [0.30, 0.50],
                "constraints": {"required_removal_s": [0.15, 0.30]},
            },
            need_cut=False,
        )
        result = optimize(samples, 1.0, asked, audio_source())
        first = result["considered"]["outgoing"][0]
        self.assertEqual(first["frame"], 0)
        self.assertEqual(first["time_s"], 0.0)
        self.assertIsNone(first["edge_db"])
        self.assertTrue(first["unmeasured"])
        self.assertNotIn("silence", first)
        self.assertTrue(any(item.get("silence") for item in result["considered"]["outgoing"]))

    def test_an_infeasible_search_lists_no_frames(self):
        asked = ask(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 1.2]],
            }
        )
        result = optimize(loud_silence_loud(), 1.5, asked, audio_source())
        self.assertIsNone(result["best"])
        self.assertEqual(result["considered"], {"outgoing": [], "incoming": []})

    def test_evaluate_does_not_list_frames(self):
        asked = parse_request(
            {"outgoing_end_s": 0.5, "incoming_start_s": 1.0},
            need_cut=True,
        )
        result = evaluate(loud_silence_loud(), 1.5, asked, audio_source())
        self.assertNotIn("considered", result)

    def test_optimize_ignores_frame_lists(self):
        samples = loud_silence_loud()
        wide = optimize(samples, 1.5, ask(), audio_source())
        listed = ask(outgoing_frames=[{"frame": 15, "edge_db": -1.0, "time_s": 15 / 24}])
        narrowed = optimize(samples, 1.5, listed, audio_source())
        self.assertEqual(
            [item["frame"] for item in wide["considered"]["outgoing"]],
            [item["frame"] for item in narrowed["considered"]["outgoing"]],
        )
        self.assertGreater(len(narrowed["considered"]["outgoing"]), 1)


class MatchConstraintTest(unittest.TestCase):
    def test_required_removal_and_protected_speech_hold(self):
        visual, faces = arrays()
        asked = ask(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 0.55]],
            }
        )
        result = match(
            asked, picture_source(), 1.5, visual, faces, compare_face=lambda *_args: face_stats(0.2)
        )
        self.assertIsNone(result["infeasible"])
        self.assertTrue(candidates(result))
        for candidate in candidates(result):
            self.assertLessEqual(candidate["outgoing_end_s"], 0.70 + 1e-6)
            self.assertGreaterEqual(candidate["incoming_start_s"], 0.80 - 1e-6)
            self.assertGreaterEqual(candidate["outgoing_end_s"], 0.55 - 1e-9)

    def test_a_contradictory_window_has_no_score(self):
        asked = ask(
            outgoing_window_s=[0.10, 0.20],
            incoming_window_s=[0.30, 0.40],
            constraints={"required_removal_s": [0.90, 1.00]},
        )
        result = match(asked, picture_source(), 1.5, None, None)
        self.assertIsNone(result["best"])
        self.assertIn("required removal", result["infeasible"])
        self.assertEqual(result["alternatives"], [])
        self.assertNotIn("recording_levels", result)
        self.assertIn("audio", result["unmeasured"])
        json.dumps(result, allow_nan=False)

    def test_protected_speech_covering_the_window_is_infeasible(self):
        asked = ask(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 1.2]],
            }
        )
        result = match(asked, picture_source(), 1.5, None, None)
        self.assertIsNone(result["best"])
        self.assertIn("protected speech", result["infeasible"])


class FrameListTest(unittest.TestCase):
    def test_a_considered_list_can_be_passed_straight_in(self):
        samples = loud_silence_loud()
        audio = optimize(samples, 1.5, ask(), audio_source())
        outgoing = [item for item in audio["considered"]["outgoing"] if item["frame"] == 15]
        self.assertEqual(len(outgoing), 1)
        incoming = audio["considered"]["incoming"]
        asked = ask(outgoing_frames=outgoing, incoming_frames=incoming)
        visual, faces = arrays()
        result = match(
            asked, picture_source(), 1.5, visual, faces, compare_face=lambda *_args: face_stats(0.2)
        )
        self.assertIsNone(result["infeasible"])
        for candidate in candidates(result):
            self.assertEqual(candidate["outgoing_frame"], 15)
            self.assertIn(candidate["incoming_frame"], [item["frame"] for item in incoming])

    def test_a_listed_frame_inside_protected_speech_is_not_used(self):
        def fake(outgoing, incoming, detail=()):
            if int(outgoing[0, 0, 0]) == 9:
                return face_stats(0.0)
            return face_stats(0.9)

        visual, faces = arrays()
        asked = ask(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 0.60]],
            },
            outgoing_frames=[
                {"frame": 10, "edge_db": -90.0},
                {"frame": 16, "edge_db": -90.0, "silence": False},
            ],
        )
        result = match(asked, picture_source(), 1.5, visual, faces, compare_face=fake)
        self.assertIsNone(result["infeasible"])
        self.assertEqual(result["best"]["outgoing_frame"], 16)
        self.assertEqual(result["best"]["scores"]["gaze"], 0.9)
        for candidate in candidates(result):
            self.assertNotEqual(candidate["outgoing_frame"], 10)
        self.assertTrue(
            any("1 outgoing frame" in note for note in result["analysis"]["notes"])
        )

    def test_a_list_outside_the_windows_leaves_no_candidate(self):
        visual, faces = arrays()
        result = match(
            ask(outgoing_frames=[3]),
            picture_source(),
            1.5,
            visual,
            faces,
            compare_face=lambda *_args: face_stats(0.0),
        )
        self.assertIsNone(result["best"])
        self.assertIn("frame lists", result["infeasible"])
        self.assertTrue(any("not among" in note for note in result["analysis"]["notes"]))

    def test_frame_entries_are_numbers_or_objects(self):
        asked = parse_request(
            {
                "outgoing_window_s": [0.4, 0.7],
                "incoming_window_s": [0.8, 1.1],
                "outgoing_frames": [15, 15, {"frame": 15}],
                "incoming_frames": [{"frame": 20, "edge_db": None, "silence": True}],
            },
            need_cut=False,
        )
        self.assertEqual(asked.outgoing_frames, (15,))
        self.assertEqual(asked.incoming_frames, (20,))
        with self.assertRaisesRegex(CutError, "outgoing_frames"):
            parse_request(
                {
                    "outgoing_window_s": [0.4, 0.7],
                    "incoming_window_s": [0.8, 1.1],
                    "outgoing_frames": [{"edge_db": -1}],
                },
                need_cut=False,
            )
        with self.assertRaisesRegex(CutError, "incoming_frames"):
            parse_request(
                {
                    "outgoing_window_s": [0.4, 0.7],
                    "incoming_window_s": [0.8, 1.1],
                    "incoming_frames": [True],
                },
                need_cut=False,
            )


class PictureOrderTest(unittest.TestCase):
    def test_pairs_are_ordered_by_the_face_sum_and_kept_apart(self):
        visual, faces = arrays()
        visual[:] = 30
        visual[9] = 0
        visual[20] = 255
        visual[13] = 40
        visual[24] = 40

        def fake(outgoing, incoming, detail=()):
            pair = (int(outgoing[0, 0, 0]), int(incoming[0, 0, 0]))
            known = {
                (9, 20): (0.01, 0.0, 0.0, 0.0),
                (10, 20): (0.02, 0.0, 0.0, 0.0),
                (13, 24): (0.03, 0.0, 0.0, 0.0),
            }
            return face_stats(*known.get(pair, (0.2, 0.2, 0.2, 0.2)))

        result = match(ask(), picture_source(), 1.5, visual, faces, compare_face=fake)
        self.assertEqual(result["order"], "provisional")
        self.assertIn("not a score", result["parameters"]["rank"])
        self.assertEqual(
            (result["best"]["outgoing_frame"], result["best"]["incoming_frame"]),
            (10, 20),
        )
        self.assertGreater(result["best"]["scores"]["visual"], 0.5)
        self.assertEqual(
            (result["alternatives"][0]["outgoing_frame"], result["alternatives"][0]["incoming_frame"]),
            (14, 24),
        )
        self.assertEqual(result["alternatives"][0]["scores"]["visual"], 0.0)
        self.assertLess(
            face_sum(result["best"]["scores"]),
            face_sum(result["alternatives"][0]["scores"]),
        )
        returned = [
            (item["outgoing_frame"], item["incoming_frame"]) for item in candidates(result)
        ]
        self.assertNotIn((11, 20), returned)
        for index, pair in enumerate(returned):
            for earlier in returned[:index]:
                self.assertGreaterEqual(
                    max(abs(pair[0] - earlier[0]), abs(pair[1] - earlier[1])),
                    3,
                )
        self.assertNotIn("audio", result["best"]["scores"])
        self.assertNotIn("face_sum", result["best"])
        self.assertNotIn("sum", result["best"]["scores"])
        self.assertNotIn("recording_levels", result)

    def test_a_missing_face_sorts_after_a_measured_pair_and_is_returned(self):
        _visual, faces = arrays()

        def fake(outgoing, incoming, detail=()):
            pair = (int(outgoing[0, 0, 0]), int(incoming[0, 0, 0]))
            if pair == (13, 24):
                return face_stats(0.4)
            return face_stats(0.0, missing=["outgoing"])

        result = match(
            ask(top_k=2),
            picture_source(),
            1.5,
            _visual,
            faces,
            compare_face=fake,
        )
        self.assertEqual(
            (result["best"]["outgoing_frame"], result["best"]["incoming_frame"]),
            (14, 24),
        )
        self.assertEqual(result["best"]["scores"]["gaze"], 0.4)
        missing = result["alternatives"][0]
        self.assertIsNone(missing["scores"]["mouth"])
        self.assertIsNone(missing["scores"]["head"])
        self.assertIn("expression:outgoing", missing["unmeasured"])
        self.assertIn("head_pose:outgoing", missing["unmeasured"])
        self.assertIsNotNone(missing["measurements"]["incoming_landmark_box"])

    def test_each_face_frame_is_read_once(self):
        visual, faces = arrays()
        reads = []

        def fake_read(image):
            reads.append(int(image[0, 0, 0]))
            return {
                "blendshapes": dict.fromkeys(COEFFICIENTS, 0.0),
                "landmarks": [],
                "matrix": np.eye(4),
                "box": [0, 0, 1, 1],
            }

        with patch("video_transition.expression._read_face", fake_read):
            result = match(ask(), picture_source(), 1.5, visual, faces)
        self.assertGreater(result["analysis"]["feasible_pairs"], len(reads))
        self.assertEqual(len(reads), len(set(reads)))
        self.assertEqual(len(reads), result["analysis"]["picture_frames"])
        self.assertEqual(result["best"]["scores"]["gaze"], 0.0)
        self.assertEqual(result["best"]["scores"]["head"], 0.0)

    def test_the_same_pair_matches_evaluate(self):
        from video_transition.cuts import apply_expression, apply_visual

        visual, faces = arrays()
        visual[12] = 20
        visual[24] = 50
        seen = {}

        def fake(outgoing, incoming, detail=()):
            seen["detail"] = detail
            stats = face_stats(0.2, 0.1, 0.0, 0.3)
            if "blendshapes" in detail:
                stats["blendshapes"] = {"deltas": {"jawOpen": 0.2}}
            return stats

        found = match(
            ask(detail=["blendshapes"], top_k=1),
            picture_source(),
            1.5,
            visual,
            faces,
            compare_face=fake,
        )
        pair = found["best"]
        self.assertEqual(seen["detail"], ("blendshapes",))
        scored = evaluate(
            loud_silence_loud(),
            1.5,
            parse_request(
                {
                    "outgoing_end_s": pair["outgoing_end_s"],
                    "incoming_start_s": pair["incoming_start_s"],
                },
                need_cut=True,
            ),
            audio_source(),
        )
        apply_visual(scored, visual, 0)
        apply_expression(scored, faces, 0, ("blendshapes",), fake)
        for key in ("visual", "gaze", "mouth", "expression", "head"):
            self.assertEqual(scored["best"]["scores"][key], pair["scores"][key])
        for key in (
            "mean_abs_diff",
            "ssim",
            "rotation_delta_deg",
            "translation_delta",
            "outgoing_landmark_box",
            "incoming_landmark_box",
            "blendshapes",
        ):
            self.assertEqual(scored["best"]["measurements"][key], pair["measurements"][key])
        self.assertEqual(scored["best"]["outgoing_picture_frame"], pair["outgoing_picture_frame"])
        self.assertEqual(scored["best"]["incoming_picture_frame"], pair["incoming_picture_frame"])

    def test_no_frames_are_needed_when_nothing_is_feasible(self):
        asked = ask(
            constraints={
                "required_removal_s": [0.70, 0.80],
                "protected_speech_s": [[0.0, 1.2]],
            }
        )
        self.assertIsNone(frames_needed(asked, 1.5))
        self.assertEqual(frames_needed(ask(), 1.5), 26)


class FixtureScoreTest(unittest.TestCase):
    def test_match_scores_equal_evaluate_on_a_fixture(self):
        from video_transition.cuts import apply_expression, apply_visual
        from video_transition.frames import read_downscaled_video
        from video_transition.media import probe_file, read_pcm

        path = Path("fixtures/clips/ai-agents-kept-uh-one.mp4")
        if not path.is_file():
            self.skipTest("fixture clip is not in this checkout")
        info = probe_file(path)
        samples = np.frombuffer(read_pcm(path), dtype="<i2")
        request = parse_request(
            {
                "outgoing_window_s": [0.50, 0.70],
                "incoming_window_s": [1.00, 1.20],
                "constraints": {"required_removal_s": [0.70, 1.00]},
                "top_k": 2,
            },
            need_cut=False,
        )
        through = frames_needed(request, info.duration_seconds)
        self.assertIsNotNone(through)
        visual = read_downscaled_video(path, through)
        faces = read_downscaled_video(path, through, width=FACE_WIDTH, height=FACE_HEIGHT)
        source = {
            "path": str(path),
            "duration_seconds": info.duration_seconds,
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "frame_rate": 24,
            "video": True,
        }
        found = match(request, source, info.duration_seconds, visual, faces)
        self.assertIsNone(found["infeasible"])
        self.assertNotIn("audio", found["best"]["scores"])
        for candidate in candidates(found):
            scored = evaluate(
                samples,
                info.duration_seconds,
                parse_request(
                    {
                        "outgoing_end_s": candidate["outgoing_end_s"],
                        "incoming_start_s": candidate["incoming_start_s"],
                    },
                    need_cut=True,
                ),
                source,
            )
            apply_visual(scored, visual, 0)
            apply_expression(scored, faces, 0)
            for key in ("visual", "gaze", "mouth", "expression", "head"):
                self.assertEqual(
                    scored["best"]["scores"][key],
                    candidate["scores"][key],
                    key,
                )
            for key in (
                "mean_abs_diff",
                "ssim",
                "rotation_delta_deg",
                "translation_delta",
            ):
                self.assertEqual(
                    scored["best"]["measurements"][key],
                    candidate["measurements"][key],
                    key,
                )


class MatchCommandTest(unittest.TestCase):
    def test_a_file_with_no_video_is_refused(self):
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
            request_path.write_text(
                json.dumps(
                    {
                        "source": str(wav),
                        "outgoing_window_s": [0.40, 0.70],
                        "incoming_window_s": [0.80, 1.10],
                        "constraints": {"required_removal_s": [0.70, 0.80]},
                    }
                ),
                encoding="utf-8",
            )
            errors = io.StringIO()
            with redirect_stderr(errors):
                code = run(
                    ["match", "--request", str(request_path), "--output", str(root / "out.json")]
                )
            self.assertEqual(code, 1)
            self.assertIn("video", errors.getvalue())
