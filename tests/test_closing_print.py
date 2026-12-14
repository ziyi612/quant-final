from dataclasses import replace
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import closing_print as closing
import closing_window as quotes


class PrintTests(TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2026-09-24", "2026-09-28"])
        self.codes = np.array(["000001.SZ", "600000.SH"])
        self.table = quotes.Table(self.days, self.codes, np.full(4, 100, np.uint32), np.full(4, 10000, np.int64),
                                  np.array([800, 700, 600, 500], np.int64))
        self.tail = quotes.Table(self.days[1:], self.codes[::-1], np.array([100, 100], np.uint32),
                                 np.array([500, 600], np.int64), np.array([100, 0], np.int64))

    def test_final_print_never_scales_up_or_invents_liquidity(self):
        price = np.array([1., 1., 1., 1., 1.01, 1.])
        five = np.array([400, 400, 400, 400, 400, 0])
        daily = np.full_like(five, 5000)
        volume = np.array([200, 200, 500, 5100, 300, 200])
        total = np.array([10000., 3000., 600., 6000., 5000., 5000.])
        cents = np.full_like(five, 100)
        result = closing.limit(cents, daily, five, price, volume, total)
        np.testing.assert_array_equal(result, [100, 200, 400, 0, 0, 0])
        for invalid in (volume+.1, -volume, total+1, volume*np.nan):
            with self.assertRaises(ValueError):
                closing.limit(cents, daily, five, price, invalid, total)

    def test_switch_only_after_boundary_and_align_symbols(self):
        old = self.table.view("last")
        for name, size in [("matched", [0., 500.]), ("last", [0., 100.])]:
            view = closing.Window(old, self.tail.view(name))
            np.testing.assert_array_equal(view.lookup(0, np.arange(2))[1], [800., 700.])
            np.testing.assert_array_equal(view.lookup(1, np.arange(2))[1], size)
            with self.assertRaises(ValueError):
                view.lookup(-1, np.array([0]))
        with self.assertRaises(ValueError):
            closing.Window(old, old)

    def test_no_fabricated_quote_or_duplicate_record(self):
        reduced = replace(self.tail, codes=self.codes[:1], cents=self.tail.cents[:1],
                          last=self.tail.last[:1], full=self.tail.full[:1])
        view = closing.Window(self.table.view("last"), reduced.view("last"))
        with self.assertRaises(ValueError):
            view.lookup(1, np.array([1]))
        item = pd.DataFrame(dict(stock_code=["000001"], date=self.days[1:], at_close=[1.], shares=[100],
                                 turnover=[10_000], flat=[1]))
        keys, amounts, metrics = closing.profile(self.table, item)
        np.testing.assert_array_equal(keys, [2])
        np.testing.assert_array_equal(amounts, [100])
        self.assertEqual(metrics["comparable"], 1)
        with self.assertRaises(ValueError):
            closing.profile(self.table, pd.concat([item, item], ignore_index=True))
