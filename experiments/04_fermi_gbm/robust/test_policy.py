"""Small sample checks independent of the closed-form evaluation."""

import unittest
from fractions import Fraction as F
from math import comb

from evaluate import cases, category_probabilities
from policy import ALPHA, calibrated_test, encode, rank_probability


class PolicyTests(unittest.TestCase):
    def test_bad_inputs(self):
        for x in [-1, 128, 3.8, True]:
            with self.assertRaises(ValueError):
                encode(x)
        with self.assertRaises(ValueError):
            rank_probability(42, 1, [1, 2])
        with self.assertRaises(ValueError):
            rank_probability(50, 4, [1])
        with self.assertRaises(ValueError):
            calibrated_test(50, [0, 0, 0, 0])

    def test_cutpoints(self):
        self.assertEqual(
            [encode(c) for c in [29, 30, 31, 34, 35, 36, 37, 44, 45, 46, 47, 53, 54]],
            [0, 3, 1, 1, 3, 3, 0, 0, 3, 3, 2, 2, 0],
        )

    def test_ties(self):
        self.assertEqual(rank_probability(50, 1, [1] * 499), ALPHA)
        self.assertEqual(rank_probability(100, 2, [0] * 499), 1)
        self.assertEqual(rank_probability(50, 2, [3] * 499), 0)
        self.assertEqual(rank_probability(50, 3, [1] * 11 + [3] * 2 + [0] * 221), F(1, 4))

    def test_insertion(self):
        for counts in [(3, 2, 2), (0, 3, 1), (3, 0, 4), (1, 3, 0), (1, 1, 20), (0, 0, 22)]:
            N = sum(counts)
            for m in {0, min(2, N - 1), N - 1}:
                for replacement in [False, True]:
                    truth = [F(0)] * 3
                    for a in range(m + 1):
                        for b in range(m - a + 1):
                            c = m - a - b
                            if replacement:
                                mass = F(
                                    comb(m, a)
                                    * comb(m - a, b)
                                    * counts[0] ** a
                                    * counts[1] ** b
                                    * counts[2] ** c,
                                    N**m,
                                )
                            else:
                                mass = F(
                                    comb(counts[0], a) * comb(counts[1], b) * comb(counts[2], c),
                                    comb(N, m),
                                )
                            pool = [1] * a + [3] * b + [0] * c
                            for j, label in enumerate([1, 3, 0]):
                                truth[j] += mass * rank_probability(50, label, pool)
                    self.assertEqual(tuple(truth), category_probabilities(counts, m, replacement))

    def test_exact_null(self):
        for counts in [(2, 3, 4, 0), (1, 1, 4, 17), (15, 12, 100, 21)]:
            seq = [k for k, c in enumerate(counts) for _ in range(c)]
            for task in (50, 100):
                size = sum(
                    rank_probability(task, x, seq[:i] + seq[i + 1 :]) for i, x in enumerate(seq)
                ) / len(seq)
                self.assertEqual(size, ALPHA)

    def test_conditional(self):
        for day in cases():
            for j in (0, 1):
                m, _ = day.four(j)
                self.assertTrue(m["passes"])
                self.assertLessEqual(m["fa"], F(97, 2000))


if __name__ == "__main__":
    unittest.main()
