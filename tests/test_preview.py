"""The preview is the cut itself: the frames on either side, joined on one frame."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from video_transition.cli import run
from video_transition.frames import read_downscaled_video
from video_transition.media import MediaError
from video_transition.preview import render_preview


def _source(path: Path) -> None:
    """1.5 s of red with a 440 Hz tone, then 1.5 s of blue with an 880 Hz tone."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=1920x1080:r=24:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1.5",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=1920x1080:r=24:d=1.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=44100:duration=1.5",
        "-filter_complex",
        "[0:v][1:a][2:v][3:a]concat=n=2:v=1:a=1[v][a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "1",
        str(path),
    ]
    subprocess.run(cmd, check=True)


class PreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.source = cls.root / "source.mov"
        _source(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_the_join_is_the_two_frames_the_cut_keeps(self):
        # Frames 0..35 are red. Frames 36..71 are blue. Keep 18..29, then 42..53.
        output = self.root / "preview.mp4"
        result = render_preview(self.source, output, 30, 42, pad_frames=12)
        self.assertEqual(result["before_frames"], 12)
        self.assertEqual(result["after_frames"], 12)
        self.assertEqual(result["join_at_s"], 0.5)
        self.assertEqual(result["fade"], "none")
        frames = read_downscaled_video(output, 23, width=16, height=16)
        self.assertEqual(len(frames), 24)
        before = frames[11].mean(axis=(0, 1))
        after = frames[12].mean(axis=(0, 1))
        self.assertGreater(before[0], before[2] + 40)
        self.assertGreater(after[2], after[0] + 40)

    def test_a_cut_at_the_start_has_nothing_to_show(self):
        with self.assertRaises(MediaError):
            render_preview(self.source, self.root / "nope.mp4", 0, 12)

    def test_the_command_uses_candidate_zero(self):
        output = self.root / "from-cli.mp4"
        analysis = self.root / "analysis.json"
        analysis.write_text(
            json.dumps(
                {
                    "source": {"path": self.source.as_posix()},
                    "best": {"outgoing_frame": 30, "incoming_frame": 42},
                    "alternatives": [{"outgoing_frame": 24, "incoming_frame": 48}],
                }
            ),
            encoding="utf-8",
        )
        code = run(
            ["preview", "--analysis", str(analysis), "--candidate", "0", "--output", str(output)]
        )
        self.assertEqual(code, 0)
        self.assertTrue(output.is_file())
        frames = read_downscaled_video(output, 12, width=8, height=8)
        # Default pad is 48 frames, so the before side starts at frame 0 (red)
        # and the join is 30 frames in.
        self.assertGreater(len(frames), 12)
        red = frames[0].mean()
        self.assertGreater(frames[0][:, :, 0].mean(), frames[0][:, :, 2].mean())
        self.assertGreater(red, 0)

    def test_output_in_samples_is_refused(self):
        analysis = self.root / "analysis.json"
        analysis.write_text(
            json.dumps(
                {
                    "source": {"path": self.source.as_posix()},
                    "best": {"outgoing_frame": 30, "incoming_frame": 42},
                }
            ),
            encoding="utf-8",
        )
        destination = self.root / "samples" / "preview.mp4"
        code = run(
            ["preview", "--analysis", str(analysis), "--candidate", "0", "--output", str(destination)]
        )
        self.assertEqual(code, 1)
        self.assertFalse(destination.exists())
