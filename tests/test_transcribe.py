import unittest

from video_transition.transcribe import uncovered_transcript, words_from_model


class Word(object):
    def __init__(self, word, start, end, probability=0.5):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class UncoveredTranscriptTest(unittest.TestCase):
    def test_matching_text_has_no_note(self):
        words = [{"word": "So,", "start": 0.1, "end": 0.2}]
        self.assertIsNone(uncovered_transcript("So,", words))

    def test_unplaced_tail_is_reported(self):
        words = [{"word": "meaning", "start": 1.0, "end": 1.2}]
        note = uncovered_transcript("meaning of the word.", words)
        self.assertIn("of the word.", note)
        self.assertIn("not returned", note)

    def test_disagreement_in_the_middle_is_reported(self):
        words = [{"word": "alpha", "start": 0.0, "end": 0.2}]
        note = uncovered_transcript("beta alpha", words)
        self.assertEqual(note, "transcript text and timestamped words do not match")


class WordsFromModelTest(unittest.TestCase):
    def test_copies_timings(self):
        unmeasured = []
        words = words_from_model([Word("So", 0.1, 0.4, 0.91234)], unmeasured)
        self.assertEqual(words, [{"word": "So", "start": 0.1, "end": 0.4, "probability": 0.912}])
        self.assertEqual(unmeasured, [])

    def test_missing_word_list_is_not_filled_in(self):
        unmeasured = []
        self.assertEqual(words_from_model(None, unmeasured), [])
        self.assertIn("word timestamps were not returned", unmeasured)

    def test_missing_time_stays_null(self):
        unmeasured = []
        words = words_from_model([{"word": "[um]", "start": 1.0, "end": None}], unmeasured)
        self.assertIsNone(words[0]["end"])
        self.assertTrue(any("start or end time missing" in item for item in unmeasured))

    def test_inverted_times_are_kept_and_reported(self):
        unmeasured = []
        words = words_from_model([Word("[uh]", 1.5, 1.2)], unmeasured)
        self.assertEqual(words[0]["start"], 1.5)
        self.assertEqual(words[0]["end"], 1.2)
        self.assertTrue(any("before start" in item for item in unmeasured))

    def test_all_missing_times_are_one_note(self):
        unmeasured = []
        words_from_model(
            [Word("a", None, None, 0.2), Word("b", None, None, 0.2)],
            unmeasured,
        )
        self.assertTrue(any("all 2 words" in item for item in unmeasured))


if __name__ == "__main__":
    unittest.main()
