import unittest

import numpy as np

from plagiarism_core import greedy_alignment, lexical_jaccard, normalize_cosine


class SimilarityUtilityTests(unittest.TestCase):
    def test_normalize_cosine(self):
        self.assertAlmostEqual(normalize_cosine(-1.0), 0.0)
        self.assertAlmostEqual(normalize_cosine(0.0), 0.5)
        self.assertAlmostEqual(normalize_cosine(1.0), 1.0)

    def test_lexical_jaccard(self):
        score = lexical_jaccard("cat sat on the mat", "cat sat near the mat")
        self.assertGreater(score, 0.3)
        self.assertLess(score, 1.0)

    def test_greedy_alignment_returns_unique_pairs(self):
        sim_matrix = np.array(
            [
                [0.9, 0.2],
                [0.6, 0.8],
            ]
        )
        result = greedy_alignment(
            sim_matrix=sim_matrix,
            sents1=["a1", "a2"],
            sents2=["b1", "b2"],
            min_similarity=0.3,
            top_k=5,
        )
        self.assertEqual(len(result.alignments), 2)
        left_indices = {row["text1_index"] for row in result.alignments}
        right_indices = {row["text2_index"] for row in result.alignments}
        self.assertEqual(len(left_indices), 2)
        self.assertEqual(len(right_indices), 2)


if __name__ == "__main__":
    unittest.main()
