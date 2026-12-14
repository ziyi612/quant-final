from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import auction_capacity as daily
import closing_window as closing
import window_study as study


class WindowTests(TestCase):
    def setUp(self):
        self.days = pd.date_range("2025-12-29", periods=3)
        self.codes = np.array(["000001.SZ", "600100.SH"])
        self.table = closing.Table(self.days, self.codes, np.array([100, 120, 100, 200, 400, 0], np.uint32),
                                   np.array([200000, 3400, 200000, 500000, 5000, 0], np.int64),
                                   np.array([10000, 0, 12000, 20000, 200, 0], np.int64),
                                   used=np.zeros(6, bool))

    def test_daily_bar_checks_prices_and_never_rescales_up(self):
        x = pd.DataFrame(dict(close=[1., 1., 1., 1., 1., 1.], volume=[4000]*6,
                              bars=[48, 48, 48, 48, 48, np.nan], final=[1, 1, 1, 1, 1, np.nan],
                              last=[1., 1., 1., 1.01, 1., np.nan],
                              lots=[550., 550., 550., 550., 4500., np.nan],
                              total=[4000., 4400., 3600., 4000., 4500., np.nan]))
        price, volume, last = closing.quantities(x)
        np.testing.assert_array_equal(price, [100]*6)
        np.testing.assert_array_equal(volume, [4000]*6)
        np.testing.assert_array_equal(last, [550, 500, 550, 0, 0, 0])
        for column, value in (("bars", 49), ("final", 2), ("close", 0.), ("volume", .5),
                              ("lots", -1.), ("total", 100.)):
            with self.assertRaises(ValueError):
                closing.quantities(x.assign(**{column: value}))

    def test_separate_missing_quote_and_short_window(self):
        idx = np.arange(2)
        for kind, sizes in (("day", [200000., 3400.]), ("matched", [200000., 0.]), ("last", [10000., 0.])):
            v = self.table.view(kind)
            price, volume, buy, sell = v.lookup(0, idx)
            np.testing.assert_array_equal(volume, sizes)
            np.testing.assert_array_equal(buy, volume > 0)
            np.testing.assert_array_equal(sell, buy)
            self.assertAlmostEqual(price[0], 1.)
            self.assertEqual(v.lookup(2, idx)[1][-1], 0.)
        with self.assertRaises(ValueError):
            self.table.view("other")

    def test_fail_closed_and_minimal_roundtrip(self):
        for name in closing.VIEWS:
            self.table.view(name).lookup(1, np.array([1]))
            self.table.view(name).lookup(2, np.array([0, 1]))
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            closing.pack(self.table, data/closing.FILE)
            reduced = closing.read(data)
            self.assertEqual(len(reduced.index), 3)
            self.assertTrue(reduced.days.equals(self.days[1:]))
            for name in closing.VIEWS:
                actual = reduced.view(name)
                a = self.table.view(name).lookup(2, np.array([1, 0]))
                b = actual.lookup(1, np.array([1, 0]))
                for left, right in zip(a, b, strict=True):
                    np.testing.assert_array_equal(left, right)
                for i, j in ((0, 0), (1, 2), (-1, 1), (0, -1), (2, 1)):
                    with self.assertRaises(ValueError):
                        actual.lookup(i, np.array([j]))
            with self.assertRaises(ValueError):
                replace(reduced, index=reduced.index[::-1])
            with self.assertRaises(ValueError):
                closing.pack(reduced, data/closing.FILE)

    def test_bundled_window_evidence(self):
        sparse = closing.read(Path(__file__).resolve().parents[1]/"data")
        # 买卖各万五时所需的证券日。逐条与原始收盘和末五分钟成交量对齐。
        self.assertEqual((len(sparse.days), len(sparse.codes), len(sparse.index)), (1180, 2351, 316589))
        self.assertEqual(sparse.days[0], pd.Timestamp("2022-01-04"))
        self.assertEqual(sparse.days[-1], pd.Timestamp("2026-12-10"))
        self.assertEqual((sparse.last > 0).sum(), 297032)
        self.assertEqual((sparse.full > 0).sum(), 315877)

    def test_invalid_table_and_unsupported_activity(self):
        for fields in (dict(codes=self.codes[[1, 1]]), dict(days=self.days[::-1]), dict(last=-self.table.last),
                       dict(full=self.table.last), dict(last=self.table.full+1), dict(cents=self.table.cents[:-1]),
                       dict(used=self.table.used[1:])):
            with self.assertRaises(ValueError):
                replace(self.table, **fields)

    def test_fill_does_not_see_future_or_increase_orders(self):
        from types import SimpleNamespace

        def fill(table):
            venue = daily.Auction(table.view("last"), .05)
            b = SimpleNamespace(dates=self.days, codes=np.r_[self.codes, np.array(["gold", "bond"])])
            venue.start(b, {"initial_capital": 100_000}, None, "next_close")
            return venue.apply(0, "first", np.ones(4), np.array([.02, 0., .01, 0.]),
                               np.array([0., .01, 0., 0.]), np.array([0., .01, 0., 0.]))
        baseline = fill(self.table)
        np.testing.assert_allclose(baseline[0], [.005, 0., .01, 0.])
        np.testing.assert_allclose(baseline[1], 0.)
        later = self.table.last.copy()
        later[2:] = 0
        altered = fill(replace(self.table, last=later))
        for before, after in zip(baseline, altered, strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(self.table.used, [True, True, False, False, False, False])

    def test_fresh_period_includes_first_loss_and_cash_interest(self):
        d = pd.DataFrame(dict(nav=[1.08, .96, 1.18], interest=[.02, .03, .03], stock=[.55, .33, .605]),
                         index=self.days)
        x = study.period(d, 1)
        self.assertEqual(x["days"], 2)
        self.assertAlmostEqual(x["cumulative"], .1)
        self.assertAlmostEqual(x["drawdown"], -.1)
        self.assertAlmostEqual(x["tail"], .1)
        self.assertAlmostEqual(x["stock"], (1./3.+.5)/2)
        for bad in (d.iloc[::-1], d.iloc[:0], d.assign(interest=-2.)):
            with self.assertRaises(ValueError):
                study.period(bad)
