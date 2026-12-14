"""趋势删段、证券身份、限幅切换、同步抽样与事后风险对照。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import persistence as p
import research as r
from market_data import Bundle, listed_as, price_limits, wide_bands
from settlement import replay


class PersistenceTests(unittest.TestCase):
    def test_matches_every_leave_one_out_sum(self):
        rng = np.random.default_rng(312)
        for n in (3, 6, 11, 12):
            x = rng.normal(size=(n, 200))
            trials = np.stack([np.delete(x, i, axis=0).sum(axis=0) for i in range(n)])
            expected = np.where((trials > 0).all(axis=0), trials.min(axis=0),
                                np.where((trials < 0).all(axis=0), trials.max(axis=0), 0.))
            np.testing.assert_allclose(p.confirmed_sum(x), expected, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(p.confirmed_sum(-x), -expected, rtol=1e-13, atol=1e-13)

    def test_single_jump_and_opposing_paths_are_unconfirmed(self):
        x = np.array([[.8, -.8, 1., 1., -1.], [0., 0., 1., -.5, -1.], [0., 0., 1., 0., -1.]])
        np.testing.assert_array_equal(p.confirmed_sum(x), [0., 0., 2., 0., -2.])
        for bad in (x[:1], x[0], np.array([[0.], [np.nan]])):
            with self.assertRaises(ValueError):
                p.confirmed_sum(bad)

    def test_monthly_clock_recent_skip_and_cross_section(self):
        # 两只上涨，一只下跌。共同趋势不改变相对动量，最近一段只影响广度。
        dates = np.arange(253)[:, None]/21
        prices = np.exp(dates*np.array([.01, .02, -.01, .03]))
        eligible = np.array([True, True, True, False])
        prices[:, -1] = np.nan
        trend, breadth, ambiguous = p.evidence(prices, eligible)
        np.testing.assert_allclose(trend, [0., .1, -.2], atol=1e-12)
        self.assertAlmostEqual(breadth, 2/3)
        self.assertEqual(ambiguous, 0.)
        prices[-1, :2] *= .5
        later, changed, ambiguous = p.evidence(prices, eligible)
        np.testing.assert_array_equal(later, trend)
        self.assertAlmostEqual(changed, 1/3)
        self.assertAlmostEqual(ambiguous, 2/3)
        prices[0, 0] = 0.
        with self.assertRaises(ValueError):
            p.evidence(prices, eligible)

    def test_signal_cutoff_and_flat_portfolio(self):
        use = np.ones(3, dtype=bool)
        x = np.ones((253, 3))
        self.assertEqual(p.evidence(x, use)[1:], (.5, 1.))
        with self.assertRaises(ValueError):
            p.evidence(x[1:], use)
        with self.assertRaises(ValueError):
            p.evidence(x, ~use)

    def test_simultaneous_intervals_share_the_same_draws(self):
        rng = np.random.default_rng(56)
        days = rng.integers(16, 24, size=72)
        a = rng.normal(.002, .01, size=len(days))
        x = np.column_stack([a, -2*a, np.zeros_like(a)])
        z = p.synchronized_intervals(x, days, 6, draws=400)
        np.testing.assert_allclose(z.annual_log_gap, x.sum(axis=0)*252/days.sum())
        self.assertAlmostEqual(z.joint_low[0]*-2, z.joint_high[1])
        self.assertAlmostEqual(z.joint_high[0]*-2, z.joint_low[1])
        self.assertEqual(z.joint_low[2], 0.)
        self.assertTrue((z.joint_low <= z.point_low).all() and (z.joint_high >= z.point_high).all())
        with self.assertRaises(ValueError):
            p.synchronized_intervals(x, days[1:], 6)

    def test_matched_returns_are_equal_for_cash_dilution(self):
        dates = pd.date_range("2017-01-01", periods=48, freq="MS")
        returns = np.tile([.01, -.05, .02, .04], 12)
        d = pd.DataFrame({name: returns*(1. if name == p.CANDIDATE else .75) for name in p.ARMS}, index=dates)
        matched = p.paired_risk(d, 252)
        np.testing.assert_allclose(matched.matched_annualized_gap, 0., atol=1e-13)
        np.testing.assert_allclose(matched.baseline_scale, .75)
        self.assertTrue((matched.rolling_36m_count == 13).all() and (matched.omit_year_count == 4).all())
        with self.assertRaises(ValueError):
            p.paired_risk(d.drop(dates[12]), 252)


    def test_comparisons_keep_the_same_signal_and_cost_controls(self):
        for arm in p.ARMS:
            spec, order = p.choice(arm, 5, {999: .75})
            self.assertEqual(spec["cost_bps"], 5)
            self.assertEqual(spec["initial_capital"], 100_000_000)
            self.assertEqual(spec["holdings"], 100)
            self.assertEqual(order, arm if arm in ("reserve", "guarded") else "original")
            self.assertEqual(spec["model"] == "confirmed", arm in ("trend_only", "both"))
            self.assertEqual(spec["risk_budget"] == "confirmed", arm in ("breadth_only", "both"))
        with self.assertRaises(ValueError):
            p.choice("unregistered", 5, {})
        for bad in (0, 15, 50):
            with self.assertRaises(ValueError):
                p.choice("both", bad, {})

    def test_synchronized_resampling_refuses_misaligned_months(self):
        calendar = pd.date_range("2018-01-01", periods=96, freq="MS")
        frame = pd.MultiIndex.from_product([calendar, p.MARKETS, p.ARMS, p.COSTS],
                                           names=["date", "market", "arm", "cost_bps"]).to_frame(index=False)
        frame["sample"], frame["days"], frame["log_return"] = "course", 21, .001
        frame["signal_date"] = frame.date-pd.Timedelta(days=1)
        frame["completion"] = frame.date+pd.Timedelta(days=1)
        frame.loc[0, "days"] += 1
        with self.assertRaisesRegex(ValueError, "calendar"):
            p.intervals(frame)
        frame.loc[0, "days"] -= 1
        with self.assertRaisesRegex(ValueError, "calendar"):
            p.intervals(frame.iloc[1:])


class BoardTests(unittest.TestCase):
    def test_transition_and_exceptions(self):
        codes = np.array(["300001.SZ", "301111.SZ", "300216.SZ", "300156.SZ", "300090.SZ",
                          "688001.SH", "600000.SH", "000001.SZ"])
        bands = wide_bands(codes)
        st = np.array([False, True, True, False, False, True, False, True])
        a, b = [price_limits(bands, pd.Timestamp(day), st, r.DEFAULT_CONFIG)
                for day in ("2020-08-21", "2020-08-24")]
        np.testing.assert_array_equal(a, [.098, .048, .048, .098, .098, .198, .098, .048])
        np.testing.assert_array_equal(b, [.198, .198, .098, .098, .098, .198, .098, .048])

    def test_cash_reservation_when_reform_occurs_between_fills(self):
        dates = pd.to_datetime(["2020-08-20", "2020-08-21", "2020-08-24"])
        marks = np.array([[1.], [1.], [1.15]])
        frames = {key: pd.DataFrame(x) for key, x in dict(close=marks, vol=[[1], [0], [1]],
                  is_st=np.zeros_like(marks), adj_factor=np.ones_like(marks)).items()}
        b = Bundle(frames, dates, np.array(["300001.SZ"]), pd.DataFrame(marks), marks,
                   np.array(["2010-01-01"], dtype="datetime64[D]"), np.array(["NaT"], dtype="datetime64[D]"),
                   {}, pd.Series(np.ones(3), index=dates), [])
        signal = SimpleNamespace(date=dates[0], index=0, execute_index=1,
                                 adv=np.array([4e6]), z=np.zeros((1, 4)))
        cfg = dict(r.DEFAULT_CONFIG, backtest_start="2020-08-21", backtest_end="2020-08-24")
        spec = dict(initial_capital=1e8, cost_bps=5)
        target = (None, np.array([0]), np.array([1.]), None, None)
        with patch.object(r, "allocation", return_value=target):
            for quote, expected in ((1.15, 1/(1.2*1.0005)), (1.2, 0.)):
                prices = {dates[2]: (np.array([quote]), np.array([1]))}
                daily, orders, (units, cash) = replay(b, [signal], {}, spec, cfg, prices, "next_open")
                self.assertEqual(orders.first_buys.iat[0], 0.)
                self.assertAlmostEqual(units[0], expected)
                self.assertAlmostEqual(cash, 1-expected*quote*1.0005)
                self.assertAlmostEqual(daily.reserved.iat[1], 1.)

    def test_continuous_identity_and_disjoint_coverage(self):
        data = ROOT/"data"
        b, adv, opening = p.growth_panel(data)
        self.assertEqual((len(b.codes), len(opening), np.isfinite(b.out).sum()), (1430, 119, 37))
        self.assertEqual((b.ipo == np.datetime64("2024-01-02")).sum(), 6)
        for name in ("market", "transfer"):
            with np.load(data/f"{name}.npz", allow_pickle=False) as src:
                self.assertFalse(set(b.codes).intersection(src["codes"]))
        self.assertEqual(listed_as("sz.302132", "2025-02-14"), "sz.300114")
        self.assertEqual(listed_as("sz.302132", "2025-02-17"), "sz.302132")
        self.assertNotIn("300114.SZ", b.codes)
        self.assertEqual((b.codes == "302132.SZ").sum(), 1)
        j = pd.Index(b.codes).get_loc("302132.SZ")
        i = b.dates.get_loc("2025-02-17")
        self.assertAlmostEqual(b.marks[i, j]/b.marks[i-1, j]-1, -.057772, places=11)
        self.assertTrue(np.isnat(b.out[j]))
        self.assertTrue(adv.index.equals(b.dates))


if __name__ == "__main__":
    unittest.main()
