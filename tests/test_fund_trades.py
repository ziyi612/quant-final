"""场内基金的股数、实际占款、时点与估值分离。"""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import fund_trades as trades
import fund_follow


def tape(count):
    return np.tile(np.array([1020, 980, 999, 1000, 125000], np.int64), (2, count, 1))


class FundFills(TestCase):
    def test_fixed_precision_and_conservative_daily_volume(self):
        x = pd.DataFrame(dict(high=[1.001, 1.], low=[.999, .999], volume=[100., 200.], amount=[10002., 20000.]))
        q = trades.pack_bars(x, rounded=True)
        np.testing.assert_array_equal(q[0], [1001, 999, 1000, 1001, 9950])
        np.testing.assert_array_equal(q[1], [1000, 999, 1000, 1000, 19950])
        with self.assertRaises(ValueError):
            trades.pack_bars(x.assign(amount=0.), rounded=True)
        with self.assertRaises(ValueError):
            trades.marks(np.array([1.0001]))

    def test_size_is_minimum_of_request_previous_and_current(self):
        q = tape(2)
        q[0, 0, -1] = 99000
        q[1, 1, -1] = 85000
        side = np.array([True, False])
        inputs = (q, np.array([2000., 1999.9]), side, np.full(2, 1000), np.full(2, 1100.))
        filled, price = trades.execute(*inputs, 100, "average")
        np.testing.assert_array_equal(filled, [[0, 900], [0, 800]])
        np.testing.assert_array_equal(price[:, 1], [999, 1000])
        filled, price = trades.execute(*inputs, 20, "adverse")
        np.testing.assert_array_equal(filled, [[0, 2000], [0, 1900]])
        np.testing.assert_array_equal(price[:, 1], [980, 1020])
        q[0, 1, 0] = 1098
        q[1, 1, 1] = 902
        self.assertFalse(trades.execute(*inputs, 20, "average")[0].any())
        with self.assertRaises(ValueError):
            trades.execute(*inputs, 10, "average")

    def test_intraday_clock_keeps_filled_prefix(self):
        q = tape(15)
        args = (np.full(2, 20000.), np.array([True, False]), np.full(2, 1000),
                np.full(2, 1100.), 100, "average")
        fill, _ = trades.execute(q, *args)
        self.assertFalse(fill[:, [0, 8]].any())
        self.assertEqual(fill.sum(), 2*13*1200)
        q[:, 9:, -1] = 50
        changed, _ = trades.execute(q, *args)
        np.testing.assert_array_equal(fill[:, :9], changed[:, :9])
        self.assertFalse(changed[:, 9:].any())


class DataAndBalance(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.quotes = trades.read(ROOT/"data")

    def test_clock_starts_only_when_it_is_available(self):
        q = self.quotes
        for i in (len(q.days)-227, len(q.days)-50):
            a, b = q.sessions(i, "quarter"), q.sessions(i, "hour")
            self.assertEqual(a[1], "hour")
            np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(q.sessions(len(q.days)-49, "quarter")[0].shape, (2, 15, 5))
        self.assertEqual(q.sessions(len(q.days)-49, "daily")[0].shape, (2, 2, 5))
        for i in (len(q.days)-228, 0, len(q.days)):
            with self.assertRaises(ValueError):
                q.sessions(i, "hour")
        with self.assertRaises(ValueError):
            replace(q, days=q.days[::-1])

    def test_price_conversion_and_lot_ownership(self):
        q = self.quotes
        n = len(q.days)
        cap = 100_000_000
        marks = q.close/q.close[0]
        market = SimpleNamespace(marks=marks, codes=np.array(["518880.SH", "511010.SH"]), dates=q.days)
        dealer = trades.Dealer(q, market, cap, "one", "average", "daily")
        i = n-3
        order = SimpleNamespace(units=np.array([.03, .02]), ceiling=marks[i-1]*1.1)
        zero, ended = np.zeros(2), np.zeros(2, bool)
        add, cut, paid, received = dealer.match(i, "first", marks[i-1], order, zero, zero, ended)
        self.assertFalse(cut.any() or received.any())
        self.assertTrue((paid <= order.units*order.ceiling).all())
        for j, record in enumerate(dealer.events):
            self.assertEqual(record["shares"] % 100, 0)
            self.assertGreater(record["shares"], 0)
            self.assertAlmostEqual(add[j]*cap*1000/q.close[0, j], record["shares"], places=5)
        with self.assertRaises(ArithmeticError):
            dealer.match(i, "first", marks[i-1], order, zero, zero, ended)
        with self.assertRaises(ArithmeticError):
            dealer.match(i+1, "next_close", marks[i], order, add, add, ended)
        zero_order = SimpleNamespace(units=zero, ceiling=marks[i]*1.1)
        dealer.match(i+1, "next_close", marks[i], zero_order, zero, add, ended)
        path = pd.DataFrame({"gold": add[0]*marks[i:, 0], "bond": add[1]*marks[i:, 1],
                             "bought": [paid.sum(), 0., 0.], "sold": 0.}, index=q.days[i:])
        events = pd.DataFrame(dict(date=q.days[i:i+2], stage=["first", "next_close"],
                                   cash_paid=0., cash_received=0.))
        check = trades.audit(path, events, q, cap, dealer)
        self.assertEqual(len(check), 4)
        path.iloc[-1, 0] *= 1.01
        with self.assertRaises(ArithmeticError):
            trades.audit(path, events, q, cap, dealer)

    def test_intraday_prefix_detects_contamination(self):
        tag = dict(zip(fund_follow.KEY[:-1], (100_000_000, 15, False, "average", "one", "guarded"), strict=True))
        x = pd.DataFrame(dict(date=self.quotes.days[-227:], nav=1., **tag))
        joined = pd.concat([x.assign(clock=k) for k in ("hour", "quarter")], ignore_index=True)
        check = fund_follow.prefix(joined, joined.iloc[[0, 227]])
        self.assertEqual(check.sessions.iat[0], 178)
        joined.loc[230, "nav"] += .001
        with self.assertRaises(AssertionError):
            fund_follow.prefix(joined, joined.iloc[[0, 227]])
