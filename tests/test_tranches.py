from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bar_inputs as bars
import staggered as original
import tranches as strategy


class TrancheTests(TestCase):
    def setUp(self):
        self.dates = pd.bdate_range("2023-02-01", periods=12, name="date")
        self.parts = [self.make(i, 100) for i in range(3)]

    def make(self, i, capital):
        days = self.dates[3*i:]
        trade = pd.DataFrame(dict(signal_date=[days[0]-pd.Timedelta(days=1)],
                                  date=[days[0]], completion=[days[1]], max_participation=[.05]))
        d = pd.DataFrame(0., index=days, columns=["bought", "sold", "trading_cost", "entitlement", "gold", "bond"])
        d.loc[days[0], "bought"] = .4
        d["stock"] = .4+.01*(i+1)*np.arange(len(days))
        d["cash"] = .6
        d["small"] = d.stock
        d["nav"] = d.cash+d.stock
        d["interest"] = 0.
        stocks = np.zeros((len(days), 2))
        stocks[:, int(i == 2)] = d.stock
        return strategy.Account(d, trade, csr_matrix(stocks), pd.DataFrame(), capital)

    def test_cash_waits_for_signal_weights_drift_and_overlap_merged(self):
        x = strategy.combine(self.parts, self.dates, 300)
        self.assertAlmostEqual(x.cash.iat[0], 1.-.4/3)
        self.assertAlmostEqual(x.cash.iat[-1], .6)
        self.assertAlmostEqual(x.nav.iat[-1], sum(a.path.nav.iat[-1] for a in self.parts)/3)
        self.assertAlmostEqual(x.effective_stocks.iat[4], 1.)
        self.assertGreater(x.effective_stocks.iat[-1], 1.)
        self.assertLess(x.effective_stocks.iat[-1], 2.)
        # 与较早双市场分批程序的独立账本比较。
        runs = [(a.path.assign(prior=a.path.nav.shift(fill_value=1.),
                               cash_before=a.path.cash.shift(fill_value=1.)).reset_index(), a.schedule)
                for a in self.parts]
        other, _ = original.combine(runs)
        np.testing.assert_allclose(x[["nav", "cash"]], other[["nav", "cash"]], atol=1.e-14, rtol=0.)

    def test_preserve_every_yuan_and_no_monthly_rebalancing(self):
        self.assertEqual(strategy.seed(100_000_000), (33333333, 33333333, 33333334))
        capital = strategy.seed(301)
        parts = [self.make(i, amount) for i, amount in enumerate(capital)]
        d = strategy.combine(parts, self.dates, 301)
        self.assertAlmostEqual(d.nav.iloc[-1]*301, sum(a.capital*a.path.nav.iat[-1] for a in parts))
        with self.assertRaises(ValueError):
            strategy.combine(parts, self.dates, 300)
        with self.assertRaises(ValueError):
            strategy.seed(2)

    def test_no_double_counting_capacity_and_no_misalignment(self):
        schedules = [a.schedule for a in self.parts]
        with self.assertRaises(ValueError):
            strategy.ensure_independent(schedules[:2])
        with self.assertRaises(ValueError):
            strategy.ensure_independent([schedules[0], *schedules[:2]])
        with self.assertRaises(ValueError):
            strategy.ensure_independent([schedules[0].assign(signal_date=schedules[0].date), *schedules[1:]])
        with self.assertRaises(ValueError):
            a = self.parts[1]
            strategy.combine([self.parts[0], replace(a, path=a.path.iloc[:-1]), self.parts[2]], self.dates, 300)
        a = self.parts[0]
        with self.assertRaises(AssertionError):
            strategy.audit(a.path, a.stocks*1.01)

    def test_sparse_valuation_supplement_only_contains_new_keys(self):
        days = self.dates[:3]
        tape = bars.Tape(days, np.array(["600010.SH", "000002.SZ"]), np.arange(100, 106, dtype=np.int32),
                         np.zeros(6, bool), np.ones((6, 48, 3), np.uint32), used=np.zeros(6, bool))
        tape.lookup(1, np.array([1]))
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            bars.pack(tape, folder/bars.FILE)
            base = bars.read(folder)
            tape.lookup(2, np.array([0, 1]))
            bars.supplement(tape, base, folder/strategy.FILE)
            new = bars.read(folder, strategy.FILE)
            self.assertEqual(len(new.index), 2)
            both = bars.combine(base, new)
            self.assertEqual(len(both.index), 3)
            columns = pd.Index(both.codes).get_indexer(tape.codes)
            np.testing.assert_array_equal(both.lookup(1, columns)[0], [104, 105])
            with self.assertRaises(ValueError):
                bars.combine(base, base)
            tape.previous[3] += 1
            with self.assertRaises(AssertionError):
                bars.supplement(tape, base, folder/strategy.FILE)
