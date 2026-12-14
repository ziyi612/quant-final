from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import research
import settlement
import tick_session as ticks


class Series:
    null_count = 0

    def __init__(self, values):
        self.values = np.asarray(values)

    def to_numpy(self, **_):
        return self.values

    def dictionary_encode(self):
        codes, seq = np.unique(self.values, return_inverse=True)
        return SimpleNamespace(dictionary=Series(codes), indices=Series(seq))


class Batch:
    def __init__(self, symbols, times, prices, volumes):
        self.fields = dict(ticker=Series(symbols), time_s=Series(times),
                           price_x10000=Series(prices), volume=Series(volumes))

    def __len__(self):
        return len(self.fields["ticker"].values)

    def column(self, key):
        return self.fields[key]


class TickTests(TestCase):
    def setUp(self):
        self.days = ticks.calls.SESSIONS
        self.names = np.array(["000001.SZ", "600000.SH"])
        self.q = np.zeros((12, 48, 3), np.uint32)
        self.q[:] = [102, 99, 10_000]
        self.table = ticks.bars.Tape(self.days, self.names, np.full(12, 100, np.int32), np.zeros(12, bool),
                                     self.q, used=np.zeros(12, bool))

    def test_time_boundaries(self):
        seconds = [33900, 34199, 34200, 34499, 34500, 41399, 41400, 41401, 46799, 46800,
                   47100, 53700, 53819, 53820, 54000, 54300]
        got = ticks.intervals(np.array(seconds))
        np.testing.assert_array_equal(got, [-1, -1, 0, 0, 1, 23, 23, -1, -1, 24, 25, 47, 47, -1, -1, -1])
        with self.assertRaises(ValueError):
            ticks.intervals(np.array([86400]))

    def test_disjoint_auctions_split_partitions_and_rounding(self):
        batches = [Batch(["000001"]*5, [33900, 34200, 34500, 54000, 54300],
                         [9900, 10000, 10300, 10100, 10200], [100, 100, 100, 400, 500]),
                   Batch(["000001", "000002"], [34501, 34502], [10200, 10000], [100, 200])]
        parts = [("00", SimpleNamespace(iter_batches=lambda *_, **kw: iter(batches)))]
        codes = pd.Index(["000001"])
        counts = np.zeros((1, 4), np.int64)
        q, prices = ticks.aggregate(codes, parts, counts=counts)
        np.testing.assert_array_equal(counts, [[800, 100, 400, 500]])
        with self.assertRaises(ValueError):
            ticks.aggregate(codes, parts, counts=counts)
        np.testing.assert_array_equal(q[0, :2], [[100, 100, 100], [103, 102, 200]])
        self.assertEqual(q[:, :, 2].sum(), 300)
        np.testing.assert_array_equal(prices[0, :2], [1, 2])
        np.testing.assert_array_equal(prices[0, 2:], 0)
        auction = ticks.calls.grouped(ticks.calls.blocks(parts[0][1], "00"))
        row = auction.set_index("stock_code").loc["000001"]
        self.assertEqual((row.open_size, row.close_size, row.total, row.outside), (100, 400, 1300, 500))
        with self.assertRaises(ValueError):
            ticks.aggregate(codes, [("60", parts[0][1])])

    def test_sparse_quote_replay(self):
        market = ticks.average.Pricing(self.table, np.full((12, 48), 3, np.uint16))
        self.table.lookup(1, np.array([1]))
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            ticks.pack(market, data/ticks.FILE)
            saved = ticks.read(data)
            self.assertEqual(len(saved.tape.index), 1)
            np.testing.assert_array_equal(saved.tape.lookup(1, np.array([0]))[2], self.q[[3]])
            with self.assertRaises(ValueError):
                saved.tape.lookup(2, np.array([0]))

    def test_switch_preserves_prior_cash_and_stops_mid_order(self):
        dates = pd.DatetimeIndex(["2026-09-22", "2026-09-23", "2026-09-24", "2026-09-30",
                                  "2026-10-08", "2026-10-09"])
        b = SimpleNamespace(dates=dates, codes=np.array([*self.names, "518880.SH", "511010.SH"]),
                            marks=np.ones((6, 4)), out=np.full(4, np.datetime64("NaT", "D")))
        signals = [SimpleNamespace(date=dates[i], index=i, execute_index=i+1, adv=np.full(4, 5000.),
                                   z=np.zeros((4, 2)), volatility=np.full(4, .02)) for i in (0, 3)]
        rates = {dates[i]: (np.ones(4), np.ones(4)) for i in (2, 5)}
        spec = dict(initial_capital=100000, cost_bps=15)
        cfg = dict(research.DEFAULT_CONFIG, backtest_start=dates[1], backtest_end=dates[-1],
                   capacity_participation=.05)
        first = (None, np.array([0]), np.array([.01]), None, None)
        second = (None, np.array([1]), np.array([.01]), None, None)
        def replay(venue):
            with patch("research.allocation", side_effect=[first, second]), patch(
                     "research.trade_masks", return_value=(np.ones(4, bool), np.ones(4, bool))):
                return settlement.replay(b, signals, None, spec, cfg, rates, "next_open", auction=venue)
        plain, _, _ = replay(None)
        session = ticks.Continuous(self.table, .05, last=False)
        actual, _, _ = replay(session)
        pd.testing.assert_frame_equal(plain.iloc[:3], actual.iloc[:3], check_exact=True)
        self.assertEqual(len(session.events), 2)
        # 前一轮已付手续费，净值的 1% 略少于千股，只能买 900 股。
        self.assertAlmostEqual(actual.bought.iat[3], .00918)
        self.assertAlmostEqual(actual.sold.iat[3], .0099)
        self.assertAlmostEqual(actual.intraday.iat[3], -.00028)
        with patch.object(ticks.study.snap, "END", dates[1]), self.assertRaises(ValueError):
            replay(ticks.Continuous(self.table, .05, last=False))
