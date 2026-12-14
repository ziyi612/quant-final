from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

from types import SimpleNamespace

import auction_capacity as ac


class CapacityTests(TestCase):
    def setUp(self):
        d = pd.bdate_range("2020-01-02", periods=3)
        c = np.array(["600001.SH", "688001.SH", "000001.SZ"])
        self.b = SimpleNamespace(dates=d, codes=np.r_[c, ["518880.SH", "511010.SH"]])
        values = np.zeros((4, len(d), len(c)))
        values[:] = np.array([10., 9., 11., 350.])[:, None, None]
        self.tape = ac.Tape(d, c[::-1], values)
        self.auction = ac.Auction(self.tape, .01)
        self.auction.start(self.b, dict(initial_capital=1000000), {}, "next_close")
        self.price = np.ones(5)
        self.held = np.array([.01, .02, .03, 0., .001])
        self.buy = np.array([.007, .00234, 0., .002, 0.])
        self.sell = np.array([0., 0., .0042, 0., .0005])

    def test_lot_sizes_and_terminal_odd_lots(self):
        goal = np.array([80., 76., 320., 199., 231.9, 78.])
        limit = np.array([500., 76., 209., 1000., 300., 78.])
        owned = np.array([100., 76., 501., 500., 501., 78.])
        star = np.array([False, False, False, True, True, True])
        buy = ac.round_lots(goal, limit, owned, star, sell=False)
        sell = ac.round_lots(goal, limit, owned, star, sell=True)
        np.testing.assert_array_equal(buy, [0., 0., 200., 0., 231., 0.])
        np.testing.assert_array_equal(sell, [0., 76., 200., 0., 231., 78.])
        with self.assertRaises(ValueError):
            ac.round_lots(-goal, limit, owned, star, sell=True)

    def test_budget_actual_shares_funds_untouched(self):
        buy, sell = self.auction.apply(0, "first", self.price, self.buy, self.sell, self.held)
        np.testing.assert_allclose(buy, [.003, .00234, 0., .002, 0.])
        np.testing.assert_allclose(sell, [0., 0., .003, 0., .0005])
        np.testing.assert_allclose(self.buy, [.007, .00234, 0., .002, 0.])
        self.assertEqual(self.auction.events[0]["clipped"], 2)
        self.assertLessEqual(self.auction.events[0]["peak_filled"], .01)
        with self.assertRaises(ValueError):
            self.auction.apply(0, "next_close", self.price, self.buy, self.sell, self.held)

    def test_high_low_limits_and_missing_liquidity(self):
        self.tape.values[0, 1, 2] = 11.
        self.tape.values[0, 1, 0] = 9.
        self.tape.values[3, 1, 1] = np.nan
        a, b = self.auction.apply(1, "between", self.price, self.buy, self.sell, self.held)
        self.assertFalse(a[:-2].any() or b[:-2].any())
        self.assertEqual(self.auction.events[0]["missing"], 1)
        self.tape.values[0, 2, 0] = 11.
        _, sell = self.auction.apply(2, "between", self.price, self.buy, self.sell, self.held)
        self.assertGreater(sell[2], 0.)

    def test_no_automatic_lookahead_into_open(self):
        with self.assertRaises(ValueError):
            self.auction.start(self.b, dict(initial_capital=1000000), {}, "next_open")
        with self.assertRaises(ValueError):
            self.auction.apply(0, "next_open", self.price, self.buy, self.sell, self.held)
        with self.assertRaises(ValueError):
            self.auction.apply(0, "first", self.price, self.buy, self.sell, self.held*0.)
        with self.assertRaises(ValueError):
            self.auction.apply(0, "first", self.price, self.sell, self.sell, self.held)
        with self.assertRaises(ValueError):
            ac.Auction(self.tape, 0.)

    def test_diagnostic_mode_never_edits_eligible_fills(self):
        other = ac.Auction(self.tape, None)
        other.start(self.b, dict(initial_capital=1000000), {}, "next_close")
        self.tape.values[3, 0, 2] = 10.
        a, b = other.apply(0, "first", self.price, self.buy, self.sell, self.held)
        np.testing.assert_array_equal(a, self.buy)
        np.testing.assert_array_equal(b, self.sell)
        self.assertEqual(other.events[0]["above_five_pct"], 1)
        self.assertEqual(other.events[0]["clipped"], 0)

    def test_offline_record_covers_only_queried_inputs(self):
        from tempfile import TemporaryDirectory
        from dataclasses import replace
        table = replace(self.tape, values=self.tape.values.astype(np.float32), used=np.zeros((3, 3), bool))
        table.values[0, 0] = [10.17, 11., 10.]
        table.values[3, 1, 1] = 0.
        table.values[3, 1, 2] = 123456.78
        keys = [(0, np.arange(3)), (1, np.array([2, 1]))]
        expected = [table.lookup(i, j) for i, j in keys]
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            ac.pack(table, folder/ac.FILE)
            small = ac.read(folder)
        for (i, j), result in zip(keys, expected, strict=True):
            for raw, derived in zip(result, small.lookup(i, j), strict=True):
                np.testing.assert_array_equal(raw, derived)
        with self.assertRaises(ValueError):
            small.lookup(1, np.array([0]))
        for i, j in [(1, -1), (0, 4), (-1, 1), (2, 1)]:
            with self.assertRaises(ValueError):
                small.lookup(i, np.array([j]))
        with self.assertRaises(ValueError):
            replace(small, index=small.index[::-1])
        with self.assertRaises(ValueError):
            replace(small, limit=small.limit*-1.)

    def test_bundled_settlement_only_input(self):
        tape = ac.read(Path(__file__).resolve().parents[1]/"data")
        self.assertEqual((len(tape.days), len(tape.codes), len(tape.index)), (3184, 3625, 455541))
        self.assertEqual(tape.days[[0, -1]].tolist(), list(pd.to_datetime(["2011-01-04", "2025-12-31"])))
        self.assertFalse((tape.flags[tape.lot == 0.] != 0).any())
        self.assertTrue((tape.flags[tape.lot > 0.] > 0).all())
        for i in (0, 100, len(tape.days)-1):
            rows = tape.index//len(tape.codes) == i
            cols = tape.index[rows] % len(tape.codes)
            close, shares, buy, sell = tape.lookup(i, cols)
            np.testing.assert_allclose(close*shares*.01, tape.limit[rows], rtol=1.e-14, atol=1.e-12)
            np.testing.assert_array_equal(buy.astype(int)+2*sell.astype(int), tape.flags[rows])

    def test_column_reconciliation_and_missing_calendar(self):
        with self.assertRaises(ValueError):
            ac.Tape(self.tape.days[::-1], self.tape.codes, self.tape.values)
        invalid = ac.Auction(ac.Tape(self.tape.days[1:], self.tape.codes, self.tape.values[:, 1:]), .01)
        invalid.start(self.b, dict(initial_capital=1000000), {}, "next_close")
        with self.assertRaises(ValueError):
            invalid.apply(0, "first", self.price, self.buy, self.sell, self.held)
