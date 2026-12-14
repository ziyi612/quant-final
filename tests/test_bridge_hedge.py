from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bridge_hedge as hedge
import joint


def terms(code="IC2502", *, settle=1000., short=0., execution=0., peak=10., cap=10):
    return hedge.Contract(code, settle, short, execution, peak, cap)


class HedgeTests(TestCase):
    def setUp(self):
        self.q = terms()
        self.book = {self.q.code: self.q}
        self.index = np.tile([-.01, .01], 126)
        self.portfolio = .6*self.index
        self.bound = joint.risk(self.index*.3)
        self.choice = self.q, self.index

    def test_smallest_integer_cover_and_incompatible_hedge(self):
        num, before, after = hedge.size(self.portfolio, self.index, self.bound, .1, 7)
        self.assertEqual(num, 3)
        self.assertAlmostEqual(before, .003)
        self.assertAlmostEqual(after, 0.)
        num, before, after = hedge.size(self.portfolio, -self.index, self.bound, .1, 7)
        self.assertEqual(num, 0)
        self.assertEqual(before, after)
        with self.assertRaises(ValueError):
            hedge.size(self.portfolio, self.index[1:], self.bound, .1, 7)

    def test_no_order_without_prior_quotes_settled_stock_or_excess(self):
        for choice, core, bound in ((None, self.portfolio, self.bound), (self.choice, None, None),
                                    (self.choice, self.portfolio, self.bound*3)):
            order, _ = hedge.order(hedge.Holding(5000.), choice, self.book, 10000., 5000., core, bound)
            self.assertEqual(order.change, 0)

    def test_capital_buffer_and_hard_to_liquidate_limit(self):
        for cash, residual, amount in ((4500., 8000., 3), (3500., 8000., 2), (5000., 1700., 1)):
            order, _ = hedge.order(hedge.Holding(cash), self.choice, self.book, 10000., residual,
                                    self.portfolio, self.bound)
            self.assertEqual(order.change, amount)
            self.assertLessEqual(1.2*order.change*self.q.settle, cash)
            self.assertLessEqual(order.change*self.q.settle, residual)

    def test_pnl_sign_open_hold_and_exit(self):
        q = terms(settle=980., short=20., execution=4.)
        book = {q.code: q}
        a, one = hedge.settle(hedge.Holding(6000.), hedge.Order(q.code, 2), book, "")
        self.assertEqual(one["variation"], 8.)
        self.assertAlmostEqual(one["fee"], 984.*2.*.0005)
        self.assertEqual(one["friction"], 80.)
        self.assertAlmostEqual(a.cash, 6008.-one["fee"]-80.)
        b, two = hedge.settle(a, hedge.Order(q.code, 0), book, "")
        self.assertEqual(b.cash-a.cash, 40.)
        c, three = hedge.settle(b, hedge.Order(q.code, -2), book, "")
        self.assertEqual(three["variation"], 32.)
        self.assertEqual(c.lots, 0)
        self.assertEqual(c.code, "")
        self.assertAlmostEqual(c.cash-6000., 80.-160.-2*one["fee"])

    def test_delivery_and_roll_retain_actual_variation(self):
        old = terms("IC2501", short=11.)
        first = hedge.Holding(4000., old.code, 2)
        book = dict(self.book, IC2501=old)
        order, _ = hedge.order(first, self.choice, book, 10000., 5000., self.portfolio, self.bound)
        self.assertEqual(order, hedge.Order(old.code, -2))
        new, row = hedge.settle(first, order, book, old.code)
        self.assertEqual(new.lots, 0)
        self.assertEqual(row["closed"], 2)
        self.assertEqual(row["filled"], 0)
        self.assertAlmostEqual(new.cash, 4022.-2000.*.0005)

    def test_limit_market_and_partial_fill(self):
        order = hedge.Order(self.q.code, 3)
        for n in (0, 1, 2):
            book = {self.q.code: terms(cap=n)}
            new, detail = hedge.settle(hedge.Holding(5000.), order, book, "")
            self.assertEqual(new.lots, n)
            self.assertEqual(detail["filled"], n)
        with self.assertRaises(ValueError):
            hedge.settle(hedge.Holding(5000.), hedge.Order(self.q.code, -1), self.book, "")
        with self.assertRaises(ArithmeticError):
            hedge.settle(hedge.Holding(5.), hedge.Order(self.q.code, 2), self.book, "")

    def test_orders_precede_fill_day_and_no_backfill(self):
        days = pd.date_range("2025-01-01", periods=6)
        fields = 10000., 5000., self.portfolio, self.bound, self.bound*3
        obs = dict.fromkeys(days, fields)
        obs[days[3]] = None
        tape, choices = dict.fromkeys(days, self.book), dict.fromkeys(days, self.choice)
        market = tape, choices, set()
        d = hedge.replay(days, obs, market, 5000., method="fixed")
        self.assertEqual(list(d.held), [0, 3, 3, 3, 0, 3])
        updated = hedge.replay(days, obs, market, 5000., method="relative")
        self.assertFalse(updated.held.any())
        tape[days[2]] = {self.q.code: terms(cap=0, short=100.)}
        with self.assertRaises(ValueError):
            hedge.replay(days, obs, market, 5000., method="fixed")
        choices[days[2]] = tape[days[2]][self.q.code], self.index
        changed = hedge.replay(days, obs, market, 5000., method="fixed")
        pd.testing.assert_frame_equal(d.iloc[:2], changed.iloc[:2])
        self.assertNotEqual(d.cash.iat[2], changed.cash.iat[2])

    def test_bad_quotes_and_calendar_fail(self):
        days = pd.date_range("2025-01-01", periods=2)
        frame = pd.DataFrame(dict(date=np.repeat(days, 2), code=["IF2501", "IF2502"]*2,
                                  short=0., peak=10., settle=1000., execution=1., cap=3))
        book, chosen, _ = hedge.organize(frame, days)
        self.assertEqual(len(book), 2)
        self.assertFalse(chosen)
        frame.loc[2, "short"] = .5
        with self.assertRaises(ValueError):
            hedge.organize(frame, days)
        with self.assertRaises(ValueError):
            hedge.organize(frame.iloc[:3], days)

    def test_archive_checks_and_historical_chain(self):
        tape, choices, expiries = hedge.load(Path(__file__).resolve().parents[1]/"data")
        self.assertGreater(len(choices), 3000)
        self.assertEqual(len(set(tape)&expiries), len(expiries))
        self.assertEqual({q.code[:2] for q, _ in choices.values()}, {"IF", "IC", "IM"})
        self.assertLessEqual(max(tape).year, 2025)
        steps = list(tape)
        for date, (q, index) in list(choices.items())[::193]:
            i = steps.index(date)
            self.assertGreaterEqual(i, 251)
            expected = []
            for d in steps[i-251:i+1]:
                name = max(c for c in tape[d] if c[:2] == q.code[:2])
                item = tape[d][name]
                expected.append(-item.short/(item.settle+item.short))
            np.testing.assert_allclose(index, expected, rtol=0., atol=1.e-14)
