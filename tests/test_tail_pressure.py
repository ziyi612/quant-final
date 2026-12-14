"""验证预警的历史分位数、股票池、滞后和相邻信号去重。"""
from types import SimpleNamespace
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import tail_pressure as pressure


class PressureTest(TestCase):
    def test_levels_and_ties(self):
        r = np.zeros((255, 10))
        # 每列各有 13 个极端负收益，互不重合。
        for j in range(10):
            r[j*13:(j+1)*13, j] = -.01*(j+1)
        r[252, 0] = -.01
        r[253, :2] = [-.01, -.02]
        r[254] = -.009
        result = pressure.classify(r, np.array([0, 1]))
        np.testing.assert_array_equal(result.all_critical, [.1]*3)
        np.testing.assert_array_equal(result.small_critical, [.5]*3)
        np.testing.assert_array_equal(result.all_shock, [False, True, False])
        np.testing.assert_array_equal(result.small_shock, [False, True, False])
        np.testing.assert_allclose(result.all_rate, [.1, .2, 0.])
        r[254] = -1.
        later = pressure.classify(r, np.array([0, 1]))
        pd.testing.assert_frame_equal(result.iloc[:2], later.iloc[:2])

    def test_zero_is_not_a_loss(self):
        r = np.zeros((253, 5))
        out = pressure.classify(r, np.array([2]))
        self.assertFalse(out.all_shock.any())
        self.assertEqual(out.all_rate.iat[0], 0.)
        self.assertEqual(out.all_critical.iat[0], 0.)
        for bad in (np.array([5]), np.array([2, 2]), np.array([.4])):
            with self.assertRaises(ValueError):
                pressure.classify(r, bad)
        r[10, 0] = np.nan
        with self.assertRaises(ValueError):
            pressure.classify(r, np.array([0]))

    def test_known_names_and_own_history(self):
        days = pd.bdate_range("2001-01-01", periods=258)
        marks = np.ones((len(days), 6))
        marks[253:, 1] = .9
        marks[255:, 3] = .8
        marks[253:, 5] = 0.
        def signal(i, j):
            raw = np.zeros((6, 2))
            raw[j, 1] = 2.
            return SimpleNamespace(raw=raw, eligible=np.arange(6) < 5, index=i, date=days[i])
        market = SimpleNamespace(dates=days, marks=marks)
        signals = [signal(240, 1), signal(255, 3)]
        x = pressure.observations((market, signals))
        self.assertEqual(x.index[0], days[253])
        self.assertEqual(x.universe_date.iat[0], days[240])
        np.testing.assert_allclose(x.all_rate, [.2, 0., .2, 0., 0.])
        np.testing.assert_allclose(x.small_rate, [1., 0., 1., 0., 0.])
        marks[-1, :5] *= .7
        y = pressure.observations((market, signals))
        pd.testing.assert_frame_equal(x.iloc[:-1], y.iloc[:-1])

    def test_activation_and_increment(self):
        dates = pd.bdate_range("2020-02-03", periods=11)
        shock = pd.Series(np.arange(11) < 2, index=dates)
        np.testing.assert_array_equal(np.flatnonzero(pressure.active(shock, 0)), np.arange(6))
        np.testing.assert_array_equal(np.flatnonzero(pressure.active(shock, 2)), np.arange(2, 8))
        previous = pd.DataFrame(dict(date=dates, sample="frozen", capital=100, cost_bps=15, severe=False,
                                     could_act=np.arange(11) != 4, tail=np.isin(np.arange(11), [2, 3, 4, 8]),
                                     prior_alert=np.arange(11) == 2, net=-.001))
        d = pd.DataFrame(dict(all_shock=shock, small_shock=~shock))
        out = pressure.watch_table({"regular": d}, previous).iloc[0]
        self.assertEqual((out.days, out.hits, out.incremental, out.prior_hits), (5, 2, 1, 1))
        with self.assertRaises(ValueError):
            pressure.active(shock, 1)
