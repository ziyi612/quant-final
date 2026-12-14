"""较早行情的时点一致性与无损复算。"""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import bar_average
import bar_inputs
import depth_inputs
import exit_depth
import net_portfolio
import past_inputs as inputs
import past_study


class PastTest(TestCase):
    def test_manifest_and_account_grid(self):
        names, archives = inputs.sources(ROOT/"data")
        self.assertEqual(len(archives), len(names))
        self.assertTrue(all(x.url.endswith(c[-2:]+"/"+c[:6]+".parquet") for c, x in zip(names, archives)))
        accounts = past_study.accounts()
        self.assertEqual(len(accounts), 6)
        self.assertEqual(len(set(accounts)), len(accounts))
        self.assertTrue(all(k[2] <= inputs.END for k in accounts))
        self.assertEqual(sum(k[-1] for k in accounts), 2)

    def test_raw_universe_is_a_superset_even_after_incumbent_bonuses(self):
        rng = np.random.default_rng(413)
        n = 800
        scores = rng.standard_normal(n)
        venue = np.arange(n) % 3
        active = np.ones(n, bool)
        names = np.array([str(j) for j in range(n+2)])
        signal = SimpleNamespace(index=0, execute_index=1, eligible=np.r_[active, False, False])
        market = SimpleNamespace(dates=pd.date_range("2019-02-12", periods=2), codes=names)
        forecasts = {0: SimpleNamespace(scores=dict(net=np.r_[scores, 0., 0.]))}
        book = (((market, [signal], [], forecasts, None), None), None, venue)
        possible = inputs.candidates(book)
        self.assertEqual(len(possible), 450)
        positions = np.zeros(n, bool)
        for size in (100, 300, 200, 110):
            selected = net_portfolio.select(scores, active, positions, size, venue, 1.)
            self.assertTrue(set(names[selected]).issubset(possible))
            positions[:] = False
            positions[selected] = True

    def test_crossing_lookback_uses_sessions_and_includes_the_last_needed_day(self):
        dates = pd.to_datetime(["2021-12-31", "2022-12-30", "2023-01-03", "2023-01-04"])
        market = SimpleNamespace(dates=dates, codes=np.array(["one", "two", "three", "G", "B"]))
        signals = [SimpleNamespace(index=i, execute_index=i+1, eligible=np.arange(5) == i)
                   for i in range(3)]
        forecasts = {i: SimpleNamespace(scores=dict(net=np.ones(5))) for i in range(3)}
        book = (((market, signals, [], forecasts, None), None), None, np.zeros(3, int))
        self.assertEqual(inputs.candidates(book, lookback=2), {"one", "two"})
        self.assertEqual(inputs.candidates(book), set())

    def test_early_growth_market_and_daily_ceiling_change_on_reform_day(self):
        days = pd.to_datetime(["2020-08-19", "2020-08-20", "2020-08-21", "2020-08-24"])
        names = np.array(["300001.SZ"])
        market = SimpleNamespace(codes=np.array([*names, "G", "B"]), dates=days)
        panel = SimpleNamespace(status=np.ones((4, 1)), capacity=np.full((4, 1), 22))
        prices = np.full(4, 1000, np.int32)
        bars = np.zeros((4, 48, 3), np.uint32)
        bars[:, :2] = [1160, 1150, 4_000_000]
        lots = depth_inputs.batches(prices, np.zeros(4, bool), bars, names, days)
        np.testing.assert_array_equal(lots[:, 0], [0, 0, 0, 400])
        table = depth_inputs.Capacity(days, names, prices, np.full((4, 2), 400, np.uint32))
        desk = exit_depth.Desk(table, market, panel, "one", False)
        room = desk.amounts(np.array([2, 3]), np.array([0, 0]), np.array([10., 10.]))
        np.testing.assert_array_equal(room, [10000., 9100.])
        self.assertGreater(room[0], room[1])

    def test_date_partitioning_and_price_sparsity(self):
        days = pd.to_datetime([str(year)+"-01-04" for year in range(2016, 2022)])
        names = np.array(["000013.SZ", "600000.SH"])
        prev = np.full(12, 120, np.int32)
        bars = np.zeros((12, 48, 3), np.uint32)
        bars[:, :4] = [128, 120, 490000]
        used = np.arange(12) != 1
        tape = bar_inputs.Tape(days, names, prev, np.zeros(12, bool), bars, used=used)
        pricing = bar_average.Pricing(tape, np.ones((12, 48), np.uint16))
        pricing.used[::2] = True
        with TemporaryDirectory() as dst:
            inputs.pack(pricing, Path(dst))
            replay = inputs.read(Path(dst))
            np.testing.assert_array_equal(replay.tape.index, np.flatnonzero(used))
            np.testing.assert_array_equal(replay.tape.bars, bars[used])
            valued = pricing.used[used]
            self.assertTrue((replay.values[valued] == 1).all())
            self.assertTrue((replay.values[~valued] == bar_average.UNAVAILABLE).all())
            with self.assertRaises(ValueError):
                replay.tape.lookup(0, np.array([1]))
