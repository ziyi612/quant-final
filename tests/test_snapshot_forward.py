from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

from dataclasses import dataclass

import forward_assets as funds
import mixed_forward as mixed
import snapshot_forward as snap
import stock_forward as stock


DATA = Path(__file__).resolve().parents[1]/"data"


class PointInTimeTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-01-01", "2025-06-30")
        self.signals = pd.to_datetime(["2025-04-02", "2025-04-03"])
        self.mv = np.full((len(self.days), 1), 1000.)
        self.close = np.full_like(self.mv, 10.)
        rows = []
        for period, day in zip([202401, 202402, 202403, 202404], [20240421, 20240721, 20241021, 20250215]):
            rows.extend([(period, day, 1, 2.), (period, day, 2, .5)])
        rows.extend([(202404, 20250402, 1, 4.), (202404, 20250402, 2, 1.5)])
        self.r = pd.DataFrame(rows, columns=["period", "date", "field", "value"]).assign(ticker="600001.SH")

    def value(self, reports):
        return snap.valuations(self.days, np.array(["600001.SH"]), self.mv, self.close, reports, [1, 2],
                               self.signals)

    def test_same_day_revision_lag_and_future_capital(self):
        pb, pe, c = self.value(self.r)
        idx = self.days.get_indexer(self.signals)
        np.testing.assert_allclose(pb[idx, 0], [5., 2.5])
        np.testing.assert_allclose(pe[idx, 0], [5., 10./3.])
        np.testing.assert_array_equal(c.last_known, pd.to_datetime(["2025-02-15", "2025-04-02"]))
        self.mv[self.days > self.signals.max()] *= 100.
        a, b, _ = self.value(self.r)
        np.testing.assert_array_equal(pb[idx], a[idx])
        np.testing.assert_array_equal(pe[idx], b[idx])
        self.assertTrue(np.isnan(a[self.days < self.signals.min()]).all())

    def test_missing_quarter_is_neutral_and_never_backfilled(self):
        pb, pe, _ = self.value(self.r.loc[self.r.period != 202402])
        idx = self.days.get_indexer(self.signals)
        self.assertTrue(np.isnan(pe[idx]).all())
        self.assertTrue(np.isfinite(pb[idx]).all())
        self.close[self.days == "2024-12-31"] = np.nan
        pb, pe, _ = self.value(self.r)
        self.assertTrue(np.isnan(pb[idx]).all() and np.isnan(pe[idx]).all())

    def test_premature_and_conflicting_observations(self):
        with self.assertRaises(ValueError):
            self.value(pd.concat([self.r, self.r.iloc[:1]], ignore_index=True))
        self.r.loc[0, "date"] = 20240331
        with self.assertRaises(ValueError):
            self.value(self.r)

    def test_suspension_and_invalid_traded_return(self):
        returns = snap.changes(np.array([1., 0., np.nan]), np.array([5., 8., np.nan]))
        np.testing.assert_allclose(returns, [.05, 0., 0.])
        for bad in [np.nan, -100., -120., np.inf]:
            with self.assertRaises(ValueError):
                snap.changes(np.array([1.]), np.array([bad]))

    def test_delistings_preserve_history_and_dates(self):
        codes = np.array(["600000.SH", "000001.SZ"])
        old = np.array(["2017-05-15", "NaT"], dtype="datetime64[D]")
        x = pd.DataFrame(dict(ts_code=codes, list_date=["2010-01-01"]*2,
                              delist_date=["2017-05-15", "2026-08-01"]))
        np.testing.assert_array_equal(snap.delistings(codes, old, x),
                                      np.array(["2017-05-15", "2026-08-01"], dtype="datetime64[D]"))
        with self.assertRaises(ValueError):
            snap.delistings(codes, old, pd.concat([x, x]))
        x.loc[1, "delist_date"] = "2026-06-01"
        with self.assertRaises(ValueError):
            snap.delistings(codes, old, x)


class ForwardTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA/snap.FILE, allow_pickle=False) as src:
            cls.days = pd.DatetimeIndex(src["days"])

    def test_signal_intersection_and_lag(self):
        a, b = snap.calendar(self.days)
        self.assertEqual((len(a), len(b)), (9, 9))
        self.assertTrue(a[:6].equals(stock.SIGNALS))
        self.assertEqual(self.days[349], stock.END)
        self.assertEqual(self.days[350], pd.Timestamp("2026-06-03"))
        self.assertEqual(len(self.days[350:]), 81)
        with self.assertRaises(ValueError):
            snap.calendar(self.days[:-1])

    def test_hold_carries_cash_writes_off_only_on_delisting_day(self):
        names = np.array(["600000.SH", "000001.SZ"])
        t = self.days[350:353]
        held = pd.DataFrame(dict(rule="guarded", ticker=names, cash=.2, nav=1., amount=[.45, .35],
                                 capital=1.e8, cost_bps=15, severe=False, as_of=stock.END))
        returns = np.array([[.1, 0.], [-.1, 0.], [.2, 0.]])
        end = np.array(["2026-06-04", "NaT"], dtype="datetime64[D]")
        a = snap.hold(held, names, t, returns, end)
        np.testing.assert_allclose(a.nav, [1.045, .55, .55])
        np.testing.assert_allclose(a.cash, .2)
        self.assertAlmostEqual(snap.stats(a).max_drawdown.iloc[0], .55/1.045-1.)
        held.loc[1, "cash"] = .3
        with self.assertRaises(ArithmeticError):
            snap.hold(held, names, t, returns, end)

    def test_stock_screen_only_removes_shares(self):
        @dataclass
        class Signal:
            eligible: np.ndarray
        original = Signal(np.array([True, False, True]))
        x, = stock.screen([original], np.array([[True, True, False]]))
        np.testing.assert_array_equal(x.eligible, [True, False, False])
        np.testing.assert_array_equal(original.eligible, [True, False, True])
        with self.assertRaises(ValueError):
            stock.screen([original], np.array([[1, 0, 0]]))

    def test_full_mixed_path_resets_peak_at_boundary_without_resetting_cash(self):
        days = self.days[253:]
        x = pd.DataFrame(dict(nav=1., bought=0., sold=0., stock=0., small=0., cash=1., entitlement=0.,
                              gold=0., bond=0., trading_cost=0., interest=0.), index=days)
        x.iloc[0, x.columns.get_loc("bought")] = .5
        x["cash"], x["stock"] = .5, .5
        x.loc[days[96]:, "stock"] = .7
        x.loc[days[97]:, "stock"] = .46
        x.nav = x.cash+x.stock
        x.loc[days[97]:, "interest"] = .012
        with self.assertRaises(ValueError):
            mixed.periods(x.iloc[:0])
        a, b, c = mixed.periods(x)
        self.assertEqual([a["days"], b["days"], c["days"]], [97, 81, 178])
        self.assertAlmostEqual(b["starting_wealth"], 1.2)
        self.assertAlmostEqual(b["total_return"], .972/1.2-1.)
        self.assertAlmostEqual(b["max_drawdown"], .972/1.2-1.)
        self.assertAlmostEqual(c["total_return"], -.028)
        x.loc[days[97], "cash"] = .7
        with self.assertRaises(AssertionError):
            mixed.periods(x)

    def test_prefix_detects_leaks_and_ineffective_perturbation(self):
        first, last = pd.to_datetime(["2026-06-02", "2026-06-03"])
        path = pd.DataFrame(dict(date=[first, last], completion=[first, last],
                                 signal_date=[first, last], nav=[1., 1.1], **dict.fromkeys(mixed.KEYS, 1.)))
        keys = ("daily", "extra", "scheduled", "coefficients", "disclosures")
        ref, changed = ({k: path.copy() for k in keys} for _ in range(2))
        with self.assertRaises(AssertionError):
            mixed.check_prefix(ref, changed, first)
        changed["daily"].loc[1, "nav"] = .99
        result = mixed.check_prefix(ref, changed, first)
        self.assertEqual(result.identical_rows.sum(), len(keys))
        self.assertEqual(result.changed_later_nav.sum(), 1)
        self.assertFalse(result.isna().any().any())
        for key in keys:
            changed[key].loc[0, "nav"] = 1.+1.e-15
            with self.assertRaises(AssertionError):
                mixed.check_prefix(ref, changed, first)
            changed[key].loc[0, "nav"] = 1.

    def test_fund_distributions_and_cash_use(self):
        series, normal = funds.read(DATA, self.days, overnight=False)
        other, short = funds.read(DATA, self.days, overnight=True)
        np.testing.assert_array_equal(series.price, other.price)
        self.assertTrue(series.dates.equals(self.days))
        self.assertTrue(all(k == 0 and j+1 == end for j, k, end, *_ in short[2]))
        # 固定费用下，历史报价未必能让多天期覆盖成本。另用正、负净息算例核对期限选择。
        self.assertTrue(all(gain > 0. for *_, gain in normal[2]))
        dates = self.days[-60:]
        quotes = np.full_like(normal[1]["open"][-60:], .1)
        self.assertEqual(funds.repo_cash.plans(dates, quotes), [])
        quotes[:, 1] = 12.
        term = funds.repo_cash.plans(dates, quotes)
        self.assertTrue(term)
        self.assertTrue(all(k == 1 and gain > 0. for _, k, _, _, gain in term))
        self.assertEqual(funds.repo_cash.plans(dates, quotes, overnight=True), [])
        new = self.days >= "2026"
        self.assertFalse(series.income[new, 0].any())
        self.assertEqual((series.income[new, 1] > 0.).sum(), 3)
        for ex, pay, _ in funds.DISTRIBUTIONS:
            i = self.days.get_loc(ex)
            self.assertEqual(self.days[i+series.wait[i, 1]], pd.Timestamp(pay))
            self.assertAlmostEqual((series.price[i, 1]+series.income[i, 1])/series.price[i-1, 1]-1.,
                                   series.returns[i, 1])
        with self.assertRaises(ValueError):
            funds.read(DATA, self.days[:-1], overnight=True)
