"""逐日预算、卖出上限和预警滞后。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import joint
import risk_watch as watch


class RiskWatchTest(TestCase):
    def test_tail_allocation(self):
        w = np.array([.2, .3, .2, .1])
        flag = np.array([True, False, False, False])
        hist = np.zeros((252, 4))
        now = hist.copy()
        now[-13:] = [-.05, -.02, .01, 0.]
        r = watch.assess(w, hist, now, np.zeros(4), flag)
        self.assertAlmostEqual(r["equity_es252"], .016)
        self.assertAlmostEqual(r["small_es252"], .01)
        self.assertAlmostEqual(r["gold_es252"], -.002)
        self.assertAlmostEqual(r["live_excess"], .014)
        self.assertEqual(r["frozen_excess"], 0.)

    def test_exact_limits(self):
        x = np.random.default_rng(8).normal(size=(252, 3))*.01
        w = np.array([.3, .2, .4])
        risk = joint.risk(x@w)
        r = watch.assess(w, x, x, risk, np.zeros(3, bool))
        self.assertAlmostEqual(r["live_excess"], 0.)
        self.assertAlmostEqual(r["es63"], -np.sort((x@w)[-63:])[:4].mean())

    def test_bad_risk_input(self):
        h = np.zeros((252, 3))
        for w, mask in ((np.array([.5, .5, .1]), np.zeros(3, bool)),
                        (np.zeros(3), np.ones(3, bool))):
            with self.assertRaises(ValueError):
                watch.assess(w, h, h, np.zeros(4), mask)
        with self.assertRaises(ValueError):
            watch.assess(np.zeros(3), h, h[1:], np.zeros(4), np.zeros(3, bool))

    def test_capacity_and_halt(self):
        args = (np.array([.25, .2, .1]), np.array([1, 0, 3]),
                np.array([1100, 9000, 2000], dtype=np.uint16), np.array([1.1, 1., 1.]))
        # 1.1 亿日均额，按 5% 和 1.1 预留，初始资金为 1 亿。
        np.testing.assert_allclose(watch.overhang(*args, 1.e8, .05, 1.), [.4, .3, .2])
        np.testing.assert_allclose(watch.overhang(*args, 1.e8, .05, 2.), [.475, .375, .325])

    def test_bad_status(self):
        with self.assertRaises(ValueError):
            watch.overhang(np.zeros(1), np.array([2]), np.zeros(1), np.ones(1), 1.e8, .05, 1.)

    def data(self):
        ds = pd.bdate_range("2001-02-01", periods=9)
        d = pd.DataFrame(dict(age=[1, 2, 3, 4, 5, 1, 2, 3, 4],
                              alert=[True, True, False, True, True, True, True, False, False],
                              frozen_alert=False, live_excess=.001, equity=.4, small=.2, gold=.1,
                              stock_value=.4, small_value=.2, small_es252=.01, es252=.03,
                              left1=.2, left3=.1, left5=.02), index=ds)
        return d, pd.Series([1., 1., .98, .89, .9, .91, .93, .95, .97], index=ds)

    def test_two_closes_not_one(self):
        d, p = self.data()
        detail, s = watch.review(d, p)
        self.assertListEqual(np.flatnonzero(detail.prior_alert).tolist(), [3, 5, 8])
        self.assertEqual(s["warned_tail_days"], 1)
        self.assertEqual(s["alerts"], 4)
        self.assertEqual(s["positive_days"], 2)
        self.assertEqual(s["settlement_alerts"], 0)
        self.assertAlmostEqual(s["small_fraction"], .5)

    def test_market_value_and_daily_normalization_are_distinct(self):
        d, p = self.data()
        d.loc[d.index[-1], ["stock_value", "small_value", "small"]] = [.8, 0., 0.]
        _, s = watch.review(d, p)
        self.assertAlmostEqual(s["small_fraction"], 1.6/4.)
        self.assertAlmostEqual(s["small_fraction_equal_nav"], 1.6/3.6)
        d.loc[d.index[-1], "small_value"] = .81
        with self.assertRaises(ValueError):
            watch.review(d, p)

    def test_future_prices_do_not_change_alert_timing(self):
        d, p = self.data()
        a, _ = watch.review(d, p)
        p.iloc[-2:] *= .1
        b, _ = watch.review(d, p)
        pd.testing.assert_series_equal(a.prior_alert, b.prior_alert)
        self.assertFalse(a["tail"].equals(b["tail"]))

    def test_missing_day(self):
        d, p = self.data()
        with self.assertRaises(ValueError):
            watch.review(d.iloc[1:], p)
        d.iloc[3, 0] = 8
        with self.assertRaises(ValueError):
            watch.review(d, p)
