"""用人工行情检查建仓与事后退出之间的信息边界。"""
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import bar_execution
import depth_inputs as inputs
import depth_study as study
import depth_review as review
import exit_depth as depth
import market_data
import research
import standing_ticks


class CapacityTests(TestCase):
    def setUp(self):
        self.days = pd.date_range("2022-03-01", periods=2)
        self.names = np.array(["600001.SH", "688002.SH"])
        self.bars = np.zeros((4, 48, 3), np.uint32)
        self.bars[:, :, :2] = [1001, 999]
        self.bars[:, [0, 1, 2, 23, 24, 25], 2] = [50000, 29999, 10000, 50000, 60000, 30000]
        self.previous = np.full(4, 1000, np.int32)
        self.st = np.array([False, False, True, False])

    def test_cents_near_price_limit(self):
        previous = np.array([104, 104, 105], np.int32)
        masks = market_data.auction_bands(np.array(["600001.SH", "000001.SZ", "600005.SH"]))
        day = pd.Timestamp("2023-11-01")
        band, low, high = bar_execution.cent_bounds(previous, masks, day, np.zeros(3, bool),
                                                     research.DEFAULT_CONFIG)
        np.testing.assert_array_equal(low, [94, 94, 95])
        np.testing.assert_array_equal(high, [114, 114, 116])
        q = np.zeros((3, 48, 3), np.uint32)
        q[:, :3] = [104, 104, 40000]
        q[0, 1] = [114, 114, 40000]
        q[1, 1] = [94, 94, 40000]
        q[2, 1] = [95, 95, 40000]
        args = (q, previous, band, masks[0], .01, np.full(3, 1000.), np.array([False, True, True]),
                np.zeros(3, bool), np.full(3, 140.))
        legacy = bar_execution.breakdown(*args, last=False)[0]
        actual = bar_execution.breakdown(*args, last=False, ticks=(low, high))[0]
        np.testing.assert_array_equal(legacy[:, 1], [400, 400, 400])
        np.testing.assert_array_equal(actual[:, 1], [0, 0, 0])
        np.testing.assert_array_equal(actual[:, 2], [400, 400, 400])
        lots = inputs.batches(previous, np.zeros(3, bool), q, np.array(["600001.SH", "000001.SZ", "600005.SH"]),
                              pd.DatetimeIndex([day]))
        np.testing.assert_array_equal(lots[:, 0]*100, actual.sum(1))

    def test_st_effective_date_and_board(self):
        masks = market_data.auction_bands(np.array(["600001.SH", "000002.SZ", "300777.SZ", "688008.SH"]))
        close = np.full(4, 1000, np.int32)
        st = np.ones(4, bool)
        for date, rates in (("2020-08-21", [5, 5, 5, 20]), ("2020-08-24", [5, 5, 20, 20]),
                            ("2026-07-03", [5, 5, 20, 20]), ("2026-07-06", [10, 10, 20, 20])):
            band, low, high = bar_execution.cent_bounds(close, masks, pd.Timestamp(date), st,
                                                       research.DEFAULT_CONFIG)
            np.testing.assert_allclose(band, np.array(rates)*.01-.002)
            np.testing.assert_array_equal(high, close+np.array(rates)*10)
            np.testing.assert_array_equal(low, close-np.array(rates)*10)
        with self.assertRaises(ValueError):
            bar_execution.cent_bounds(close.astype(float), masks, self.days[0], st, research.DEFAULT_CONFIG)

    def test_batch_and_continuous_orders(self):
        q = inputs.batches(self.previous, self.st, self.bars, self.names, self.days)
        np.testing.assert_array_equal(q, [[6, 34], [2, 16], [6, 34], [2, 16]])
        bands = market_data.auction_bands(self.names)
        for k, fraction in enumerate((.01, .05)):
            star = np.tile(bands[0], 2)
            width = np.concatenate([market_data.price_limits(bands, dt, self.st[2*i:2*i+2], research.DEFAULT_CONFIG)
                                    for i, dt in enumerate(self.days)])
            actual, _ = bar_execution.breakdown(self.bars, self.previous, width, star, fraction,
                                                 np.full(4, 100_000.), np.ones(4, bool), np.zeros(4, bool),
                                                 np.full(4, 1200.), last=False)
            self.assertFalse(actual[:, [0, 24]].any())
            np.testing.assert_array_equal(q[~star, k]*100, actual[~star].sum(1))
            self.assertTrue((q[star, k]*200 <= actual[star].sum(1)).all())

    def test_price_filter_and_invalid_quotes(self):
        self.bars[0, 1, 0] = 1100
        self.bars[2, 1, 1] = 950
        self.previous[-1] = 0
        q = inputs.batches(self.previous, self.st, self.bars, self.names, self.days)
        np.testing.assert_array_equal(q[[0, 2, 3], 0], [4, 4, 0])
        self.bars[2, 1, 0] = 10
        with self.assertRaises(ValueError):
            inputs.batches(self.previous, self.st, self.bars, self.names, self.days)
        with self.assertRaises(ValueError):
            inputs.batches(self.previous, self.st, self.bars[:2], self.names, self.days)

    def test_future_capacity_can_be_physically_removed(self):
        q = inputs.batches(self.previous, self.st, self.bars, self.names, self.days)
        cap = inputs.Capacity(self.days, self.names, self.previous, q, used=np.ones(4, bool))
        with TemporaryDirectory() as directory:
            inputs.pack(cap, Path(directory))
            for source in (cap, inputs.read(Path(directory))):
                trimmed = study.truncate_capacity(source, self.days[0])
                self.assertEqual(len(trimmed.days), 1)
                self.assertIsNone(trimmed.used)
                np.testing.assert_array_equal(trimmed.lots, q[:2])
                with self.assertRaises(ValueError):
                    trimmed.lookup(np.array([1]), np.array([0]), "one")
                with self.assertRaises(ValueError):
                    study.truncate_capacity(source, self.days[-1])

    def test_sparse_capacity(self):
        q = inputs.batches(self.previous, self.st, self.bars, self.names, self.days)
        cap = inputs.Capacity(self.days, self.names, self.previous, q, used=np.zeros(4, bool))
        with TemporaryDirectory() as where:
            with self.assertRaises(ValueError):
                inputs.pack(cap, Path(where))
            cols = np.array([0, 0])
            rows = np.array([0, 1])
            full = cap.lookup(rows, cols, "one")
            inputs.pack(cap, Path(where))
            small = inputs.read(Path(where))
            np.testing.assert_array_equal(small.lookup(rows, cols, "one"), full)
            np.testing.assert_array_equal(small.lookup(rows, cols, "five")[1], [34, 34])
            self.assertEqual(len(small.names), 1)
            with self.assertRaises(ValueError):
                small.lookup(rows, cols+1, "one")
            with self.assertRaises(ValueError):
                small.lookup(rows-1, cols, "one")
            with self.assertRaises(ValueError):
                replace(small, index=small.index[::-1])
            with self.assertRaises(ValueError):
                replace(small, previous=np.zeros(2, np.int32))

    def test_manifest_and_holdout(self):
        data = ROOT/"data"
        with np.load(data/inputs.SOURCES, allow_pickle=False) as z:
            days = pd.DatetimeIndex(np.unique(z["day"]))
        self.assertEqual(len(days), 34)
        self.assertFalse(days.isin(standing_ticks.DATES).any())
        all_days = days.union(standing_ticks.DATES)
        self.assertEqual(len(inputs.sources(data, all_days)), 329)
        with self.assertRaises(ValueError):
            inputs.sources(data, all_days[1:])
        fresh = all_days.isin(days)
        tests = np.r_[np.lib.stride_tricks.sliding_window_view(fresh, 5).sum(1), [-1]*4]
        sample = pd.DataFrame(dict(date=all_days, new_days=tests, new_first=fresh, equity=.6, day1=.4,
                                   day5=np.where(tests >= 0, .1, np.nan), sample="extension", capital=100000000,
                                   cost_bps=15, severe=False, window="average", level="one", rule="guarded"))
        table = study.liquidity(sample)
        self.assertEqual(list(table.starts), [49, 34, 45, 20])
        self.assertAlmostEqual(table.iloc[-1].stock_share, 1./6.)
        sample.loc[sample.new_first, "new_first"] = False
        with self.assertRaises(ArithmeticError):
            study.liquidity(sample)


class ComparisonTests(TestCase):
    def test_stress_uses_the_next_five_days_and_common_dates(self):
        base = pd.Series(np.ones(21), index=pd.bdate_range("2021-01-04", periods=21))
        base.iloc[12] = .25
        worst = review.tail(base)
        self.assertEqual(worst.tolist(), [base.index[7]])
        old = pd.DataFrame(dict(equity=[.8, .4], day5=[.4, .2]), index=base.index[:2])
        change = review.compare(old, old*.5)
        self.assertAlmostEqual(change["mean_gain"], .15)
        self.assertAlmostEqual(change["stock_share_gain"], 0.)
        with self.assertRaises(ValueError):
            review.compare(old, old.iloc[::-1])

    def test_lower_mean_is_not_enough(self):
        x = pd.DataFrame(dict(equity=.8, day5=[.2, .2, .2, .2, .2]))
        y = x.assign(day5=[.01, .01, .01, .01, .21])
        self.assertFalse(review.compare(x, y)["improved"])
        self.assertTrue(review.compare(x, x.assign(day5=.1))["improved"])
        with self.assertRaises(ValueError):
            review.compare(x, x.assign(equity=.1))

    def test_liquidity_is_not_annualized(self):
        index = pd.bdate_range("2020-01-03", "2021-12-31")
        a = pd.Series(1., index=index)
        b = pd.Series(np.exp(.10*np.arange(1, len(a)+1)/252.), index=index)
        x = pd.DataFrame(dict(day5=.4), index=index[:-5])
        y = pd.DataFrame(dict(day5=.15), index=index[:-5])
        expected = review.INFERENCE["bridge"]
        changes = review.months(a, b, x, y, expected)
        stats = review.intervals([({"name": "pair"}, changes)], "bridge", repetitions=500)
        for col in ("estimate", "lower", "upper", "worst_omit"):
            np.testing.assert_allclose(stats[col], [.10, .25])
        np.testing.assert_array_equal(stats.omit_wins, [2, 2])
        with self.assertRaises(ValueError):
            review.months(a, b, x, y[:-1], expected)


class ExitTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2023-01-03", periods=40)
        self.names = np.array(["600001.SH", "688002.SH"])
        self.market = SimpleNamespace(dates=self.days, codes=np.r_[self.names, np.array(["GOLD", "BOND"])],
                                      marks=np.full((40, 4), 10.))
        self.history = SimpleNamespace(status=np.ones((40, 2), np.uint8), capacity=np.full((40, 2), 500.))
        self.cap = inputs.Capacity(self.days, self.names, np.full(80, 1000, np.int32),
                                   np.ones((80, 2), np.uint32), used=np.zeros(80, bool))
        self.desk = depth.Desk(self.cap, self.market, self.history, "one", False, cutoff=self.days[30])

    def test_round_down_both_limits_and_do_not_impute(self):
        result = depth.quantity([1000, 1000, 0, 500, 1000, 1000], 5, 100, [999, 1000, 2000, 9999, 9999, 3500],
                                [10, 10, 10, 10, 0, 20])
        np.testing.assert_array_equal(result, [0, 100, 0, 250, 0, 150])
        with self.assertRaises(ValueError):
            depth.quantity(1000, 5.5, 100, 5000, 10)
        with self.assertRaises(ValueError):
            depth.quantity(1000, 5, 100, np.nan, 10)

    def test_lower_percentile_only_uses_eligible_starts(self):
        x = np.arange(40.)[:, None]+np.zeros((40, 3))
        available = x >= np.array([0., 20., 21.])
        np.testing.assert_array_equal(depth.quantile(x, available), [2., 21., np.inf])
        with self.assertRaises(ValueError):
            depth.quantile(x, available[:39])

    def test_contemporaneous_and_frozen_forecast(self):
        ix = np.array([0, 1])
        marks = self.market.marks
        self.assertTrue(np.isinf(self.desk.estimate(23, marks[:24], ix)).all())
        np.testing.assert_array_equal(self.desk.estimate(24, marks[:25], ix), [5000, 10000])
        self.assertFalse(self.cap.used[50:].any())
        self.cap.lots[62:] = 99999
        self.history.capacity[31:] = 0.
        self.market.marks[31:] = 1.
        np.testing.assert_array_equal(self.desk.estimate(39, marks, ix), [5000, 10000])
        self.assertFalse(self.cap.used[62:].any())
        with self.assertRaises(ValueError):
            self.desk.estimate(24, marks, ix)
        self.history.status[:] = 0
        self.assertTrue(np.isinf(self.desk.estimate(39, marks, ix)).all())

    def test_independent_starts_original_prices_and_incomplete_windows(self):
        d = pd.DataFrame(dict(stock=.8, nav=1.1, uninvested_income=.04, receivable=.06), index=self.days[:7])
        opening = np.zeros((7, 2))
        opening[1:, 0] = .08
        before = opening.copy()
        self.cap.lots[2, :] = 0
        out = self.desk.exits(d, opening, self.market, 10000.)
        np.testing.assert_allclose(out.day1, [.8, .7, .7, .7, .7, .7])
        np.testing.assert_allclose(out.day5, [.4, .3, np.nan, np.nan, np.nan, np.nan])
        np.testing.assert_array_equal(opening, before)
        self.assertFalse(out.new_first.any())
        with self.assertRaises(ValueError):
            self.desk.exits(d.iloc[[0, 1, 2, 3, 4, 6]], opening[:6], self.market, 10000.)
        with self.assertRaises(AssertionError):
            self.desk.exits(d, opening*2., self.market, 10000.)
