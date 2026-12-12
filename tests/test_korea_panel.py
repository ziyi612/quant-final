"""合成日线与日历测试。无真实收益或持仓结果断言。"""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import korea_panel as kr


class KoreaInputs(unittest.TestCase):
    def test_calendar(self):
        dates = pd.bdate_range("2007-03-05", "2017-06-30").difference(
            pd.to_datetime(["2008-04-14", "2008-04-15"]))
        order = kr._schedule(dates)
        self.assertEqual(len(order), 220)
        self.assertEqual(dates[order[0]], pd.Timestamp("2008-03-31"))
        self.assertEqual(dates[order[1]], pd.Timestamp("2008-04-11"))
        self.assertEqual(dates[order[-1]], pd.Timestamp("2017-05-15"))
        self.assertTrue((np.diff(order) >= 2).all())
        self.assertTrue((dates[order+1].month == dates[order+2].month).all())

    def test_history_and_capacity(self):
        prices = np.full((253, 40), 100.)
        prices[1:, 0] = 150.
        amounts = np.full_like(prices, 10.)
        amounts[0, 1] = np.nan
        amounts[-1, 2] = 30.
        amounts[-2, 3] = np.nan
        a, _, mean = kr._inputs(prices, amounts, False)
        b, _, median = kr._inputs(prices, amounts, True)
        self.assertEqual(set(a)-set(b), {0, 1})
        self.assertNotIn(3, a)
        self.assertEqual((mean[2], median[2]), (11., 10.))
        self.assertEqual((mean[3], median[3]), (0., 0.))

    def test_signal(self):
        prices = np.full((253, 40), 100.)
        prices[-22:, 0] = 110.
        prices[-1, 0] = 121.
        amounts = np.full_like(prices, 10.)
        s, f, _ = kr._signal(252, pd.Timestamp("2012-12-31"), prices, amounts, True)
        self.assertEqual(s.execute_index, 253)
        self.assertAlmostEqual(s.raw[0, 2], .1)
        self.assertAlmostEqual(s.volatility[0], np.std([.1, .1]+[0.]*61, ddof=1))
        self.assertFalse(s.z.any() or s.raw[:, 1].any())
        np.testing.assert_array_equal(f.scores["tilt"], f.scores["pressure"])


if __name__ == "__main__":
    unittest.main()
