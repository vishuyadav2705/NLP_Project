import unittest

from plagiarism_core import split_sentences


class PreprocessUtilityTests(unittest.TestCase):
    def test_split_sentences_filters_short_segments(self):
        text = "Short. This sentence is definitely long enough! Tiny? Another valid sentence appears here."
        result = split_sentences(text, min_chars=10)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(len(sentence) >= 10 for sentence in result))

    def test_split_sentences_respects_limit(self):
        text = "Sentence one is long enough. Sentence two is also long enough. Sentence three is valid."
        result = split_sentences(text, max_sentences=2)
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
