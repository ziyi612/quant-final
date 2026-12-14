"""单独验证规模预算、投资者当日可知的信息和之前发生的净值损失。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import balanced as bd
import balanced_study as study


class RiskTest(TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(31)
        prices = np.exp(np.cumsum(rng.normal(0., .03, (161, 40)), axis=0))
        windows = [(i, np.arange(k, k+30), np.arange(k, k+6)) for k, i in enumerate(range(63, 160, 20))]
        full = bd.market_path(prices, windows)
        for stop in (64, 70, 83, 84, 100, 104, 156):
            earlier = bd.market_path(prices[:stop], [s for s in windows if s[0] < stop])
            pd.testing.assert_frame_equal(full.loc[:stop-1], earlier)

    def test_joint_recovery(self):
        prices = np.array([[.1, .2, -.03, -.01], [.1, .1, -.06, -.03], [.2, .1, -.12, .01],
                           [.7, .2, -.08, .04], [.8, .2, -.06, .02]])
        x = np.tile(prices, (1, 2))
        x[3, 4] = .3
        risk = bd.policy(x, np.arange(5))
        np.testing.assert_allclose(risk.limit, [.5, .25, .5, .5, 1.])
        np.testing.assert_allclose(risk.floor, [0., 0., .5, .5, .75])

    def test_cushion_uses_actual_wealth(self):
        status = SimpleNamespace(small_week=.4, broad_week=.7, rebound=False)
        c = bd.Cushion()
        self.assertAlmostEqual(c.observe(1., status)[0], 1.)
        self.assertAlmostEqual(c.observe(.90, status)[0], (.9-.85)/(.9*.15))
        self.assertEqual(c.observe(.80, status), (.10, 0.))
        status.small_week = .6
        self.assertEqual(c.observe(.80, status), (1., 0.))
        status.small_week = .4
        for _ in range(64):
            limit, _ = c.observe(.8, status)
        self.assertAlmostEqual(limit, 1.)
        with self.assertRaises(ValueError):
            c.observe(np.nan, status)

    def test_size_and_venue(self):
        market = np.arange(30) % 3
        group = np.repeat([0, 1, 2], 10)
        for cushion, limit in ((True, 6), (False, 5)):
            ids = bd.select(-np.arange(30.), np.ones(30, bool), np.zeros(30, bool), 10,
                            market, group, .005, cushion=cushion)
            self.assertEqual(len(ids), 10)
            self.assertEqual((group[ids] == 0).sum(), limit)
            self.assertLessEqual(np.bincount(market[ids]).max(), 5)

    def test_outside_residue_and_fixed_minimum(self):
        policy = bd.Diversified({}, pd.DataFrame({"signal_date": []}), 5, .0015)
        policy.size = np.array([0, 0, 1, 1, 0])
        idx = np.arange(4)
        target = np.array([.2, .2, .1, .1, 0.])
        stranded = np.array([0., 0., 0., 0., .1])
        hi = np.full(4, .25)
        lo = np.array([.15, 0., 0., 0.])
        bounded = policy.upper_bounds(None, idx, target, stranded, lo, hi)
        np.testing.assert_allclose(bounded, [.15, .05, .15, .15], atol=1e-10)
        stranded[4] = .25
        bounded = policy.upper_bounds(None, idx, target, stranded, lo, hi)
        np.testing.assert_allclose(bounded[:2], lo[:2], atol=1e-10)

    def test_signal_universe(self):
        s = SimpleNamespace(raw=np.column_stack([np.zeros(11), np.arange(11)]), eligible=np.arange(11) != 7)
        result = bd.buckets(s)
        self.assertEqual(result[7], -1)
        np.testing.assert_array_equal(np.flatnonzero(result == 0), [9, 10])

    def test_labels_skip_crossings(self):
        dates = pd.bdate_range("2014-12-01", periods=600)
        b = SimpleNamespace(dates=dates, marks=np.ones((len(dates), 6)), out=np.full(6, np.datetime64("NaT")))
        ss = [SimpleNamespace(index=i, date=dates[i], eligible=np.ones(6, bool)) for i in range(0, 560, 20)]
        fs = {s.index: SimpleNamespace(scores={"pressure": np.arange(6.)}) for s in ss}
        df = bd.calibration((b, ss, [], fs, {}))
        self.assertTrue(len(df) and len(df) < len(ss))
        self.assertTrue(((df.maturity.dt.year < 2015) | (df.date.dt.year > 2015)).all())

    def test_scenarios(self):
        jobs = [job for kind in study.CALENDARS for job in study.jobs(kind)]
        self.assertEqual(len(set(jobs)), 39)
        self.assertEqual({j[4] for j in jobs}, {5})
        self.assertTrue(all(j[3] == (300_000_000 if j[5] else 100_000_000) for j in jobs))
        self.assertEqual(sum(j[0] == "rolling" for j in jobs), 6)
        self.assertTrue(all(j[2] < "2026" for j in jobs))
