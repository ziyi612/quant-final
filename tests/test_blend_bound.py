from itertools import product
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import blend_bound as b


class Bounds(TestCase):
    def test_single_account_withdrawal_and_cash(self):
        paths = np.array([[1., 1.], [.6, 1.], [1.5, 1.]])
        summary, proof = b.bound(paths)
        self.assertTrue(summary["incompatible"])
        self.assertAlmostEqual(summary["target_loss"], .30)
        self.assertAlmostEqual(summary["terminal_upper"], 1.375)
        self.assertLessEqual(summary["loss_lower"], .4)
        self.assertGreater(summary["loss_lower"], .399999)
        self.assertEqual(proof["target_loss"][0][:2], (0, 1))

    def test_opposite_drawdowns_can_cancel(self):
        paths = np.array([[1., 1., 1.], [.5, 1.5, 1.], [1.5, .5, 1.], [1.5, 1.5, 1.]])
        summary, _ = b.bound(paths)
        self.assertFalse(summary["incompatible"])
        self.assertEqual(summary["loss_lower"], 0.)
        self.assertAlmostEqual(b.maximum(paths, 0.)[0], 1.5)
        self.assertEqual(b.worst(np.array([1., 1.2, 1.1, 1.3, .9]))[:2], (3, 4))

    def test_upper_bound_on_grid_and_dual_recheck(self):
        random = np.random.default_rng(135)
        w = np.array([(i, j, 20-i-j) for i, j in product(range(21), repeat=2) if i+j <= 20])/20.
        for _ in range(15):
            equity = np.exp(random.normal(.02, .12, (18, 2)).cumsum(0))
            paths = np.column_stack([np.vstack([[1., 1.], equity]), np.ones(19)])
            threshold = .10
            upper, earned, actual, proof = b.maximum(paths, threshold)
            adjusted = paths[-1].copy()
            for i, j, multiplier in proof:
                self.assertGreater(multiplier, 0.)
                self.assertLess(i, j)
                adjusted -= multiplier*((1.-threshold)*paths[i]-paths[j])
            self.assertAlmostEqual(upper, adjusted.max())
            self.assertAlmostEqual(upper, earned)
            self.assertLessEqual(actual, threshold+1.e-8)
            nav = paths@w.T
            valid = (nav/np.maximum.accumulate(nav, axis=0)).min(axis=0) >= 1.-threshold
            self.assertLessEqual(nav[-1, valid].max(), upper+1.e-9)

    def test_invalid_inputs(self):
        for matrix in (np.eye(3), np.ones((1, 2)), np.array([[1., 1.], [1., 1.1]]),
                       np.array([[1., 1.], [np.nan, 1.]])):
            with self.assertRaises(ValueError):
                b.maximum(matrix, .5)
        for x in (-.1, 1., np.nan):
            with self.assertRaises(ValueError):
                b.maximum(np.ones((3, 2)), x)
