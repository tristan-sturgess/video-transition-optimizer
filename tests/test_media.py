import tempfile
import unittest
from pathlib import Path

from video_transition.media import (
    MediaError,
    MediaInfo,
    VideoInfo,
    assert_output_safe,
    check_sample_format,
    needs_pcm_extraction,
    parse_probe,
)


def audio_stream(**overrides):
    stream = {
        "codec_type": "audio",
        "codec_name": "pcm_s16le",
        "sample_rate": "44100",
        "channels": 1,
        "r_frame_rate": "0/0",
        "avg_frame_rate": "0/0",
        "duration": "30.0",
    }
    stream.update(overrides)
    return stream


def video_stream(**overrides):
    stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "width": 1920,
        "height": 1080,
        "r_frame_rate": "24/1",
        "avg_frame_rate": "24/1",
        "duration": "30.0",
        "disposition": {"attached_pic": 0},
    }
    stream.update(overrides)
    return stream


def probe(*streams, duration="30.0"):
    return {"format": {"duration": duration}, "streams": list(streams)}


class ParseProbeTest(unittest.TestCase):
    def test_wav_with_zero_frame_rate_is_audio_only(self):
        info = parse_probe(Path("clip.wav"), probe(audio_stream()))
        self.assertIsNone(info.video)
        self.assertEqual(info.sample_rate, 44100)
        self.assertEqual(info.channels, 1)
        self.assertEqual(info.audio_codec, "pcm_s16le")
        check_sample_format(info)

    def test_sample_video_passes(self):
        info = parse_probe(
            Path("clip.mp4"),
            probe(video_stream(), audio_stream(codec_name="aac")),
        )
        check_sample_format(info)
        self.assertEqual(info.video.width, 1920)
        self.assertEqual(info.video.r_frame_rate, 24.0)

    def test_attached_picture_is_not_a_second_video_stream(self):
        cover = video_stream(disposition={"attached_pic": 1}, width=600, height=600)
        info = parse_probe(
            Path("clip.mp4"),
            probe(video_stream(), cover, audio_stream(codec_name="aac")),
        )
        self.assertEqual(info.video.width, 1920)

    def test_missing_sample_rate(self):
        with self.assertRaisesRegex(MediaError, "sample rate could not be measured"):
            parse_probe(Path("clip.wav"), probe(audio_stream(sample_rate=None)))

    def test_two_audio_streams(self):
        with self.assertRaisesRegex(MediaError, "2 audio streams"):
            parse_probe(Path("clip.wav"), probe(audio_stream(), audio_stream()))

    def test_no_audio(self):
        with self.assertRaisesRegex(MediaError, "no audio stream"):
            parse_probe(Path("clip.mp4"), probe(video_stream()))

    def test_unreadable_frame_rate(self):
        with self.assertRaisesRegex(MediaError, "frame rate could not be measured"):
            parse_probe(
                Path("clip.mp4"),
                probe(video_stream(r_frame_rate="0/0"), audio_stream()),
            )


class FormatCheckTest(unittest.TestCase):
    def test_stereo_and_wrong_rate_are_both_reported(self):
        info = MediaInfo(
            path=Path("clip.wav"),
            duration_seconds=1.0,
            audio_codec="pcm_s16le",
            sample_rate=48000,
            channels=2,
            video=None,
        )
        with self.assertRaises(MediaError) as caught:
            check_sample_format(info)
        message = str(caught.exception)
        self.assertIn("48000", message)
        self.assertIn("channels are 2", message)

    def test_ntsc_frame_rate_fails(self):
        info = MediaInfo(
            path=Path("clip.mp4"),
            duration_seconds=1.0,
            audio_codec="aac",
            sample_rate=44100,
            channels=1,
            video=VideoInfo(
                width=1920,
                height=1080,
                r_frame_rate=24.0,
                avg_frame_rate=24000 / 1001,
            ),
        )
        with self.assertRaisesRegex(MediaError, "not constant"):
            check_sample_format(info)

    def test_wrong_size_fails(self):
        info = MediaInfo(
            path=Path("clip.mp4"),
            duration_seconds=1.0,
            audio_codec="aac",
            sample_rate=44100,
            channels=1,
            video=VideoInfo(1280, 720, 24.0, 24.0),
        )
        with self.assertRaisesRegex(MediaError, "1280x720"):
            check_sample_format(info)


class OutputAndExtractionTest(unittest.TestCase):
    def test_pcm_wav_does_not_need_extraction(self):
        info = MediaInfo(Path("clip.wav"), 1.0, "pcm_s16le", 44100, 1, None)
        self.assertFalse(needs_pcm_extraction(info))

    def test_video_and_unknown_codec_need_extraction(self):
        video = VideoInfo(1920, 1080, 24.0, 24.0)
        self.assertTrue(
            needs_pcm_extraction(MediaInfo(Path("clip.mp4"), 1.0, "aac", 44100, 1, video))
        )
        self.assertTrue(
            needs_pcm_extraction(MediaInfo(Path("clip.wav"), 1.0, None, 44100, 1, None))
        )

    def test_refuses_samples_and_source_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "take.wav"
            source.write_bytes(b"")
            with self.assertRaisesRegex(MediaError, "samples"):
                assert_output_safe(source, Path(tmp) / "samples" / "out.json")
            with self.assertRaisesRegex(MediaError, "overwrite"):
                assert_output_safe(source, source)


if __name__ == "__main__":
    unittest.main()
