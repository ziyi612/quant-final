from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import auction_study as audit
import call_sizes as calls
import closing_window as closing


class AuctionTests(TestCase):
    def setUp(self):
        self.codes = np.array(["000001.SZ", "600000.SH"])
        self.days = calls.SESSIONS
        self.tables = []
        for qty in (2_000, 6_000):
            lots = np.full(12, 100, np.uint32)
            sizes = np.full(12, qty, np.int64)
            self.tables.append(closing.Table(self.days, self.codes, lots, sizes, sizes, used=np.zeros(12, bool)))
        self.b = SimpleNamespace(codes=np.array([*self.codes, "518880.SH", "511010.SH"]),
                                 dates=self.days.insert(0, audit.study.snap.END))
        self.spec = dict(initial_capital=100000.)
        self.buy, self.sell = np.array([.02, 0., .01, 0.]), np.array([0., .01, 0., 0.])
        self.mark = np.ones(4)

    def test_open_does_not_use_close_or_full_day_volume(self):
        frame = pd.DataFrame(dict(open=[1., 1., 1., 1., np.nan], open_low=[10000, 10000, 0, 20000, 10000],
                                  open_high=[10000, 10100, 0, 20000, 10000], open_size=[100, 100, 0, 100, 100]))
        result = calls.quantities(frame, "open")
        for actual, expected in zip(result, ([100, 0, 0, 0, 0], [100, 0, 0, 0, 0]), strict=True):
            np.testing.assert_array_equal(actual, expected)
        late = frame.assign(volume=1., close=.2, close_size=1.e6)
        for a, b in zip(calls.quantities(late, "open"), result, strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            calls.quantities(frame.assign(open_size=-5), "open")
        with self.assertRaises(ValueError):
            calls.quantities(frame, "unknown")

    def test_aggregate_splits_and_flag_multiple_prices(self):
        part = pd.DataFrame(dict(stock_code=["600000"], total=[100], outside=[0], trades=[1], open_low=[12000],
                                 open_high=[12000], open_size=[100], close_low=[np.iinfo(np.int64).max],
                                 close_high=[0], close_size=[0]))
        other = part.assign(total=300, trades=2, open_size=200, open_low=12100, open_high=12100,
                            close_size=100, close_low=10000, close_high=10000)
        table = calls.grouped([part, other]).assign(open=1.2, close=1.)
        self.assertEqual(table.total.iat[0], 400)
        self.assertEqual(table.trades.iat[0], 3)
        self.assertEqual(calls.quantities(table, "open")[1][0], 0)
        self.assertEqual(calls.quantities(table, "close")[1][0], 100)

    def test_separate_stock_auctions_unchanged_funds_and_prefix(self):
        venue = audit.Collection(self.tables, .05)
        venue.start(self.b, self.spec, {}, "next_open")
        order = (self.mark, self.buy, self.sell, self.sell)
        a, b = venue.apply(0, "first", *order)
        np.testing.assert_array_equal(a, self.buy)
        np.testing.assert_array_equal(b, self.sell)
        self.assertFalse(venue.events)
        first = venue.apply(1, "first", *order)
        second = venue.apply(2, "next_open", self.mark, self.buy, np.zeros(4), self.sell)
        np.testing.assert_allclose(first[0], [.003, 0., .01, 0.])
        np.testing.assert_allclose(first[1], [0., .003, 0., 0.])
        np.testing.assert_allclose(second[0], [.001, 0., .01, 0.])
        self.assertEqual(venue.events[1]["stage"], "next_open")
        self.assertEqual(venue.events[1]["above_total"], 0)
        with self.assertRaises(ValueError):
            venue.apply(2, "next_open", *order)
        with self.assertRaises(ValueError):
            venue.apply(3, "next_close", *order)
        with self.assertRaises(ValueError):
            venue.apply(4, "first", self.mark*np.nan, self.buy, self.sell, self.sell)

    def test_severe_uses_close_and_unfilled_never_assumed(self):
        self.tables[1].last[2] = 0
        self.tables[1].cents[2] = 0
        venue = audit.Collection(self.tables, .01)
        venue.start(self.b, self.spec, {}, "next_close")
        fill, _ = venue.apply(2, "next_close", self.mark, self.buy, np.zeros(4), self.sell)
        np.testing.assert_array_equal(fill, [0., 0., .01, 0.])
        self.assertEqual(venue.events[0]["missing"], 1)
        self.assertEqual(venue.events[0]["above_total"], 0)
        self.assertEqual(venue.events[0]["over_capacity"], .02)
        self.assertFalse(self.tables[0].used.any())

    def test_sparse_auction_roundtrip_and_missing_key(self):
        for t in self.tables:
            t.view("last").lookup(2, np.array([1]))
            t.view("last").lookup(4, np.array([0]))
        with TemporaryDirectory() as path:
            data = Path(path)
            calls.pack(self.tables, data/calls.FILE)
            for full, part in zip(self.tables, calls.read(data), strict=True):
                self.assertEqual(len(part.index), 2)
                expected = full.view("last").lookup(4, np.array([0]))
                actual = part.view("last").lookup(4, np.array([0]))
                for a, b in zip(expected, actual, strict=True):
                    np.testing.assert_array_equal(a, b)
                with self.assertRaises(ValueError):
                    part.view("last").lookup(5, np.array([0]))
            invalid = replace(self.tables[0], used=None)
            with self.assertRaises(ValueError):
                calls.pack([invalid, self.tables[1]], data/calls.FILE)
