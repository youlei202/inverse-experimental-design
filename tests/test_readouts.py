"""Independent regression checks for the public power and readout functions."""

import unittest
from fractions import Fraction as F

from ied import encode, power, project, replay, test_table as table
from ied.bounds import roc_bound
from ied.model import Point
from ied.robust import power_losses

P = (F(80, 100), F(16, 100), F(4, 100))
Q = (F(10, 100), F(40, 100), F(50, 100))
A = F(1, 25)
PLANS = [(P, Q, n, A) for n in (1, 2)]


class Detector(unittest.TestCase):
    def test_exact_powers(self):
        self.assertEqual([power(*row) for row in PLANS], [F(1, 2), F(81, 100)])
        for labels, i in [((0, 0, 1), 0), ((0, 1, 1), 1)]:
            losses = power_losses(encode(labels), PLANS)
            self.assertEqual(losses[i], 0)
            self.assertGreater(losses[1 - i], F(1, 20))
        self.assertEqual(power_losses(encode(range(3)), PLANS), (0, 0))

    def test_all_randomized_bits(self):
        points = [Point(*args, power(*args)) for args in PLANS]
        lo, hi, flags, _ = roc_bound(points, tol=F(1, 10**11), max_nodes=2000)
        self.assertGreater(lo, F("0.2674258487"))
        self.assertLess(hi, F("0.2674258488"))
        self.assertLessEqual(hi - lo, F(1, 10**11))
        kernel = [(1 - x, x) for x in flags]
        self.assertEqual(max(power_losses(kernel, PLANS)), hi)
        for n in (1, 2):
            fixed = table(project(P, kernel), project(Q, kernel), n, A)
            self.assertEqual(replay(P, kernel, fixed), A)

    def test_invalid_labels(self):
        for labels in [(), (0, 2), (0, -1), (False, 1), (1.2, 0)]:
            with self.assertRaises(ValueError):
                encode(labels)
        with self.assertRaises(ValueError):
            project(P, [(1, 0), (0, 1), (1, 1)])
        with self.assertRaises(ValueError):
            power_losses(encode([0, 1, 2]), [])
