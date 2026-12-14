"""风险预测与交易时间的最小可复现检查。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import common_risk as risk
import risk_action
import risk_forecast as study
import risk_path


class Paths(TestCase):
    def test_monthly_group_is_applied_with_lag(self):
        dates = pd.bdate_range("2020-01-29", "2020-03-03")
        names = list("abcde")
        ss = []
        for stamp, sign in (("2020-01-31", 1), ("2020-02-28", -1)):
            raw = np.zeros((len(names), 4))
            raw[:, 1] = np.arange(len(names))*sign
            ss.append(SimpleNamespace(date=pd.Timestamp(stamp), raw=raw, eligible=np.ones(len(names), bool)))
        result = risk_path.membership(dates, names, ss)
        self.assertTrue((result[dates <= ss[0].date] == -1).all())
        np.testing.assert_array_equal(result[dates.get_loc(ss[1].date)], [1, 1, 1, 1, 0])
        np.testing.assert_array_equal(result[-1], [0, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            risk_path.membership(dates, names, ss+ss)

    def test_price_changes_reconcile_and_no_fill_from_future(self):
        q = np.zeros((2, 48, 3), np.uint32)
        q[0, 3] = 1020, 980, 1000
        q[0, 7] = 990, 970, 2000
        marked, count = risk_path.changes(np.array([10., 10.]), np.array([10.1, 9.75]), q)
        np.testing.assert_array_equal(count, [2, 0])
        np.testing.assert_allclose(marked.sum(1), [.01, -.025])
        self.assertFalse(marked[:, :7].any())
        self.assertAlmostEqual(marked[0, 7], -.02)
        np.testing.assert_allclose(marked[:, -1], [.03, -.025])

    def test_day_and_ticker_batches_match(self):
        days = pd.bdate_range("2020-02-03", periods=3)
        labels = ["a", "b", "c"]
        sizes = np.tile([0, 1, 1], (3, 1))
        data = np.ones((3, 3, 3))*10.
        data[1, :, 2] = 9.
        data[2, 1, 2] = 0.
        obs = risk_path.Recorder(days, labels, sizes, data)
        q = np.tile(np.array([1005, 995, 3000], np.uint32), (9, 48, 1))
        obs.add(np.arange(3), np.arange(3), q, block=2)
        with self.assertRaises(ValueError):
            obs.add(np.arange(3), np.arange(3), q)
        full = obs.finish()
        np.testing.assert_allclose(full[1][:, 1, -1], [-.05, 0., -.05])
        np.testing.assert_array_equal(full[2][1, 1], [2, 1, 1, 48])
        obs = risk_path.Recorder(days, labels, sizes, data)
        for j in range(2):
            obs.add(np.arange(3), np.array([j]), q[j::3])
        with self.assertRaises(ArithmeticError):
            obs.finish()
        obs.add(np.arange(3), np.array([2]), q[2::3])
        np.testing.assert_array_equal(full[1], obs.finish()[1])


class Prediction(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(810)
        cls.days = pd.bdate_range("2016-02-01", "2026-09-24")
        cls.moves = rng.normal(size=(len(cls.days), 2, 49))*.001
        cls.models = risk.fit(cls.days, cls.moves)
        cls.archive = risk.forecast(cls.days, cls.moves, cls.models)

    def test_no_loss_credit_for_next_untradeable_interval(self):
        returns = np.zeros((20, 1))
        returns[1] = -.9
        returns[2] = -.03
        returns[6] = -.04
        returns[7] = -.8
        observed = risk.losses(returns)
        self.assertAlmostEqual(observed[0, 0], 2.*(.03**2+.04**2)/5.)
        self.assertAlmostEqual(observed[1, 0], 2.*(.04**2+.8**2)/5.)
        self.assertTrue(np.isnan(observed[-6:]).all())
        self.assertTrue(np.isfinite(observed[:-6]).all())

    def test_forecast_before_truncation_is_identical(self):
        tests = study.check_timing(self.days, self.moves, self.models, self.archive)
        self.assertEqual(len(tests), 3)
        self.assertTrue((tests.identical > 0).all())
        self.assertTrue(all(m.through.year < 2020 and (m.coefficient[1:] >= 0.).all() for m in self.models))
        self.assertEqual({m.omitted for m in self.models}, {2017, 2018, 2019})
        n = self.days.get_loc("2020-01-01")
        damaged = self.moves.copy()
        damaged[n:] = np.nan
        other = risk.fit(self.days, damaged)
        pd.testing.assert_frame_equal(study.estimates(self.models), study.estimates(other), check_exact=True)

    def test_validation_windows_and_matched_intervals(self):
        forecast, realized, stats = study.records(*self.archive)
        self.assertNotIn("realized", forecast)
        self.assertEqual(len(stats), 48)
        self.assertTrue(realized["first"].lt(realized.risk_start).all())
        self.assertTrue(realized.maturity.le(self.days[-1]).all())
        intervals = study.uncertainty(realized, repetitions=100)
        self.assertEqual(len(intervals), 32)
        self.assertTrue(intervals.gain.between(intervals.lower, intervals.upper).all())
        self.assertFalse(intervals["sample"].eq("follow").any())

    def test_qlike_and_constant_prediction(self):
        y = np.array([0., 4.])
        cost = lambda f: risk.qlike(y, np.full_like(y, f)).mean()
        self.assertLess(cost(2.), min(cost(1.), cost(3.)))
        with self.assertRaises(ValueError):
            cost(0.)
        params = risk.optimize(np.zeros((50, 3)), np.full(50, 2.), 10)
        np.testing.assert_allclose(params, np.r_[np.log(2.), np.zeros(3)])


class RiskOrder(TestCase):
    def test_charge_buffer_and_previous_reduction(self):
        anchor = np.array([100., 100., 100., 100.])
        positions = np.array([100., 50., 100., 100.])
        group = np.array([0, 0, 1, -1])
        base = np.array([.01**2, .02**2])
        forecast = np.array([.02**2, .018**2])
        gap = risk_action.excess(anchor, positions, group, base, forecast, np.zeros(4))
        np.testing.assert_allclose(gap, [50., 0., 0., 50.])
        adjusted = risk_action.excess(anchor, positions, group, base, forecast, np.full(4, .01))
        self.assertTrue((adjusted <= gap).all())
        self.assertTrue(adjusted[0] < gap[0])
        with self.assertRaises(ValueError):
            risk_action.keep(base, forecast, -.01)

    def test_missing_or_different_forecast_dates(self):
        days = pd.bdate_range("2020-01-01", periods=4)
        f = dict(year=np.ones((3, 4)), quarter=np.ones((3, 4))*2, intraday_low=np.full((3, 4), 3.))
        archive = days[1:], None, f
        lookup = risk_action.limits(days, archive, "intraday")
        self.assertNotIn(0, lookup)
        np.testing.assert_array_equal(lookup[1][0], [2., 2.])
        with self.assertRaises(ValueError):
            risk_action.limits(days, archive, "intraday_high")
