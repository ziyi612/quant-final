"""合成价格、缺报禁单及美国基金日历，均不依赖任何策略收益。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import foreign_funds as ff


class ForeignFundTests(TestCase):
    def test_gap_and_dollar_units(self):
        idx = np.delete(np.arange(42), 20)
        raw = np.tile([10., 10., 10., 10., 2450.], (len(idx), 1))
        raw[20] = [11., 12., 10., 12., 2450.]
        growth, opening, adv = ff._relative(42, idx, raw)
        self.assertEqual(adv[19], 24.)
        self.assertFalse(adv[20:40].any())
        self.assertEqual(adv[40], 24.)
        self.assertEqual(growth[20], 0.)
        self.assertEqual(opening[20], 0.)
        self.assertAlmostEqual(opening[21], 1.1)
        self.assertAlmostEqual(growth[21], .2)
        self.assertAlmostEqual(growth[22], 10/12-1)
        self.assertFalse(adv[:19].any())
        self.assertEqual(opening[0], 0.)

    def test_invalid_quotes(self):
        bars = np.ones((3, 5))
        with self.assertRaises(ValueError):
            ff._relative(3, np.array([0, 1, 1]), bars)
        bars[1, 4] = 0.
        with self.assertRaises(ValueError):
            ff._relative(3, np.arange(3), bars)

    def test_no_lookahead(self):
        ix = np.arange(64)
        a = np.ones((64, 5))
        a[:, 4] = 5000
        b = a.copy()
        b[40:] *= 10.
        for before, after in zip(ff._relative(64, ix, a), ff._relative(64, ix, b), strict=True):
            np.testing.assert_array_equal(before[:40], after[:40])

    def test_both_pairs(self):
        for alt, pair in ((False, ("GLD.US", "IEF.US")), (True, ("IAU.US", "SHY.US"))):
            x = ff.read(ROOT/"data", alt)
            self.assertEqual(pair, x.symbols)
            self.assertEqual(x.dates[0], pd.Timestamp("2005-02-25"))
            self.assertEqual(x.dates[-1], pd.Timestamp("2016-12-30"))
            self.assertEqual(len(x.dates), 2984)
            gap = x.dates.get_loc("2011-02-17")
            np.testing.assert_array_equal(x.traded.sum(0), [2983, 2983])
            self.assertFalse(x.traded[gap].any())
            np.testing.assert_array_equal(x.price[gap], x.price[gap-1])
            self.assertFalse(x.opening[gap].any())
            self.assertTrue((x.opening[gap+1] > 0).all())
            self.assertFalse(x.adv[gap:gap+20].any())
            self.assertTrue((x.adv[gap+20] > 0).all())
            self.assertFalse(x.income.any() or x.wait.any())
            np.testing.assert_allclose(x.price[1:]/x.price[:-1]-1, x.returns[1:], atol=1e-14)
