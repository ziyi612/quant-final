from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))


import drawdown_order as seq
from itertools import permutations


class OrderTests(TestCase):
    def test_all_paths_match_direct_daily_replays(self):
        rng = np.random.default_rng(746)
        x = np.log1p(rng.normal(size=(52, 5))*.03)
        labels = np.repeat(np.arange(4), [11, 15, 9, 17])
        orders = np.asarray(list(permutations(range(4))))
        actual = seq.drawdowns(seq.blocks(x, labels), orders)
        for row, order in zip(actual, orders, strict=True):
            returns = np.vstack([x[labels == i] for i in order])
            w = np.exp(np.vstack([np.zeros(x.shape[1]), returns.cumsum(axis=0)]))
            expected = (w/np.maximum.accumulate(w, axis=0)-1.).min(axis=0)
            np.testing.assert_allclose(row, expected, rtol=0., atol=1.e-12)
            np.testing.assert_allclose(w[-1], np.exp(x.sum(0)))

    def test_includes_initial_wealth_and_carries_peak(self):
        x = np.log(np.array([[.8, 1.3], [1.6, .9], [.75, .8], [1.2, .95]]))
        order = np.array([[0, 1]])
        dd = seq.drawdowns(seq.blocks(x, np.array([0, 0, 1, 1])), order)
        np.testing.assert_allclose(dd, [[-.25, .9*.8*.95-1.]])
        dd = seq.drawdowns(seq.blocks(x[:2], np.array([0, 0])), np.array([[0]]))
        np.testing.assert_allclose(dd[0], [-.2, -.1])

    def test_schedule_is_shared_and_uses_each_block_once(self):
        for n in (6, 12, 24):
            schedule = seq.schedules(n)
            np.testing.assert_array_equal(schedule, seq.schedules(n))
            self.assertEqual(schedule.shape, (720 if n == 6 else 20000, n))
            self.assertTrue((np.sort(schedule, axis=1) == np.arange(n)).all())
            if n == 6:
                self.assertEqual(len(np.unique(schedule, axis=0)), 720)

    def test_missing_month_out_of_order_and_repeated_blocks_rejected(self):
        days = pd.bdate_range("2020-01-01", "2025-12-31")
        x = np.zeros((len(days), 2))
        with self.assertRaises(ValueError):
            seq.scenarios(x, days[::-1], 12)
        with self.assertRaises(ValueError):
            seq.scenarios(x[30:], days[30:], 12)
        with self.assertRaises(ValueError):
            seq.blocks(x[:2], np.array([0, 2]))
        with self.assertRaises(ValueError):
            seq.drawdowns(seq.blocks(x[:2], np.array([0, 1])), np.array([[0, 0]]))
        actual, simulated = seq.scenarios(x, days, 12)
        self.assertFalse(actual.any() or simulated.any())
