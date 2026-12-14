"""每日信号、成本分布与独立损益核对。合成数据即可运行，不依赖境外行情。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import balanced as bd
import balanced_study as study
import cost_basis as cb
import diversified as dv
import diversified_transfer as transfer
import portfolio_attribution as attr
import rotation_transfer as kr


class CostTests(TestCase):
    def test_independent_lots_and_adjustment(self):
        p = np.full((252, 3), 10.)
        close, amount, turn, volume = np.full((4, 252, 3), np.nan)
        # 前日换手 50%，当日换手 20%，旧买入留存 40%。第二只当天成交价高于收盘。
        close[-2:] = [[5., 10., 1.], [10., 10., 1.]]
        volume[-2:] = 100.
        amount[-2:] = [[500., 1000., 100.], [1000., 1250., 100.]]
        turn[-2:] = [[50., 50., 0.], [20., 20., 0.]]
        p[-2, 0] = 8.
        result = cb.estimates(p, close, amount, turn, volume)
        np.testing.assert_allclose(result[:, 0], .4*np.log(10./8.))
        np.testing.assert_allclose(result[:, 1], [.2*np.log(1.25), 0.])
        self.assertTrue(np.isnan(result[:, 2]).all())
        turn[-1, 0] = 140.
        np.testing.assert_allclose(cb.estimates(p, close, amount, turn, volume)[:, 0], 0.)

    def test_invalid_length(self):
        p = np.ones((251, 2))
        with self.assertRaises(ValueError):
            cb.estimates(p, p, p, p, p)

    def test_time_and_symbol_alignment(self):
        dates = pd.bdate_range("2010-01-01", periods=270)
        b = SimpleNamespace(dates=dates, codes=np.array(["a", "b", "c"]), marks=np.ones((len(dates), 3)))
        raw = np.ones((7, len(dates), 3))
        s = SimpleNamespace(eligible=np.array([True, False, True]), index=253)
        sample = b, [s], []
        a = cb.signals(raw, dates, b.codes, sample)
        raw[:, 254:] = 200.
        b.marks[254:] = 5.
        z = cb.signals(raw, dates, b.codes, sample)
        np.testing.assert_array_equal(a["values"], z["values"])
        np.testing.assert_array_equal(a["values"][0, :, 1], 0)
        with self.assertRaises(ValueError):
            cb.signals(raw, dates, ["a", "b", "x"], sample)


class MarketTests(TestCase):
    def test_truncation_changes_no_signal(self):
        rng = np.random.default_rng(105)
        prices = np.exp(np.cumsum(rng.normal(.0005, .03, (460, 47)), axis=0))
        obs = [(i, np.arange(k, k+30), np.arange(k, k+6), np.arange(k+18, k+30))
               for k, i in enumerate(range(252, 460, 21))]
        tape = dv.market_path(prices, obs)
        budgets = pd.Series(np.linspace(.25, 1., len(obs)), index=[o[0] for o in obs])
        result = dv.targets(tape, budgets)
        for stop in (253, 256, 272, 273, 274, 304, 395, 444):
            sample = dv.market_path(prices[:stop], [o for o in obs if o[0] < stop])
            target = dv.targets(sample, budgets.loc[:stop-1])
            pd.testing.assert_frame_equal(result.loc[:stop-1], target, rtol=1e-9, atol=1e-10)
        with self.assertRaises(ValueError):
            dv.market_path(prices, [(252, np.arange(30), np.arange(5), np.arange(3, 12))])

    def test_drift_band_and_stress(self):
        tape = pd.DataFrame(dict(tilt=[0., 0., .2, 1.5, 1.5, -.1], ceiling=[1., 1., 1., 1., .4, 1.]))
        anchors = pd.Series([.5, .75], index=[1, 5])
        result = dv.targets(tape, anchors)
        self.assertTrue(np.isnan(result.limit.iloc[0]))
        np.testing.assert_allclose(result.limit.iloc[1:], [.49, .49, .79, .4, .715])
        self.assertAlmostEqual(dv.targets(tape, anchors, risk=False).limit.iloc[4], .79)
        with self.assertRaises(ValueError):
            dv.targets(tape, anchors.iloc[::-1])

    def test_attempts_restart_only_with_new_target(self):
        orders = dv.Adjustment()
        with self.assertRaises(ValueError):
            orders.allow(.8, False)
        self.assertTrue(orders.allow(.8, True))
        self.assertFalse(orders.allow(.8, False))
        self.assertEqual([orders.allow(.35, False) for _ in range(5)], [True]*3+[False]*2)
        self.assertTrue(orders.allow(.8, False))
        orders.allow(.8, True)
        self.assertFalse(orders.allow(.8, False))

    def test_venue_and_joint_size_stress(self):
        n = 10
        sizes = np.repeat(np.arange(5), 10)
        ids = bd.select(-np.arange(50.), np.ones(50, bool), np.zeros(50, bool), n,
                        np.arange(50) % 3, sizes, .0015, cushion=True, pair_fraction=.8)
        self.assertEqual(np.sum(sizes[ids] == 0), 6)
        self.assertEqual(np.sum(sizes[ids] <= 1), 8)
        equity = bd.Diversified({}, pd.DataFrame({"signal_date": []}), n, .0015)
        equity.fraction = .6
        equity.pair_fraction = .8
        equity.size = np.array([0, 0, 1, 2, 1])
        target = np.array([.3, .3, .2, .2, 0.])
        hi = equity.upper_bounds(None, np.arange(4), target, np.array([0., 0., 0., 0., .1]),
                                 np.array([.1, .1, .2, .1]), np.full(4, .5))
        self.assertLessEqual(hi[:3].sum(), .7+1e-12)
        self.assertLessEqual(hi[:2].sum(), .6+1e-12)
        self.assertGreaterEqual(hi[2], .2)

    def test_alternate_schedule_only_in_new_study(self):
        self.assertNotIn("sixth", study.calendars("balanced"))
        jobs = [j for s in study.calendars("diversified") for j in study.jobs(s, rule="diversified")]
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertTrue({"prior", "sixth", "sixth_review", "crisis"}.issubset(j[0] for j in jobs))
        self.assertTrue(all(j[2] <= "2025-12-31" for j in jobs))


class AttributionTests(TestCase):
    def test_exit_and_outsider(self):
        live = np.datetime64("2019-01-02")
        end = np.datetime64("2019-01-03")
        out = np.array(["NaT", "NaT", "2019-01-03", "NaT"], dtype="datetime64[D]")
        units = np.array([.1, 0., .1, .2])
        p = np.ones(4)
        mark = np.array([1.1, 1., 1., .8])
        parts = attr.stocks(np.array([0, 0, 1, -1]), p, mark, units, out, live, end)
        self.assertAlmostEqual(sum(parts), -.13)
        self.assertAlmostEqual(parts[0], -.12)
        self.assertAlmostEqual(parts[2], .005)
        self.assertAlmostEqual(parts[3], .02)

    def test_total_reconciliation_including_first_day(self):
        r = np.array([-.20, .10, -.05, .3])
        x = pd.DataFrame(0., index=pd.bdate_range("2018-01-02", periods=4), columns=attr.LEGS)
        x["market"], x["cost"], x["net"] = r+.002, -.002, r
        stats = attr.summary(x).set_index("measure")
        self.assertAlmostEqual(stats.at["drawdown_log", "total"], np.log(.80))
        self.assertAlmostEqual(stats.at["tail_mean", "total"], -.2)
        self.assertAlmostEqual(stats.at["annual_log", "total"], np.log1p(r).mean()*252)
        x["cost"] = 0.
        with self.assertRaises(AssertionError):
            attr.summary(x)


class TransferTests(TestCase):
    def test_original_codes_are_unique_after_normalization(self):
        dates = pd.to_datetime(["1999-01-04", "1999-01-05"])
        x = pd.DataFrame(dict(Code=["10", "000010"], Date=dates))
        self.assertEqual(kr.normalize_codes(x).Code.to_list(), ["000010", "000010"])
        with self.assertRaises(ValueError):
            kr.normalize_codes(x.assign(Date=dates[0]))

    def test_historical_limits(self):
        days = pd.to_datetime(["2005-03-25", "2005-03-28", "2018-01-02"])
        np.testing.assert_allclose(transfer.bands(days, "KSQ"), [.12, .15, .30])
        np.testing.assert_allclose(transfer.bands(days, "STK"), [.15, .15, .30])
