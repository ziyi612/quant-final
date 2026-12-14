from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import auction_capacity as ac
import clearance


class SaleTrials(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2021-01-04", periods=9)
        self.codes = np.array(["600001.SH", "000001.SZ", "688001.SH"])
        self.n = len(self.days)
        self.b = SimpleNamespace(codes=np.r_[self.codes, ["gold", "bond"]], dates=self.days,
                                 marks=np.ones((self.n, 5)), out=np.full(5, np.datetime64("NaT", "D")))
        self.inputs = SimpleNamespace(status=np.ones((self.n, 3), dtype=np.uint8),
                                      capacity=np.full((self.n, 3), 1100, dtype=np.uint16))
        self.d = pd.DataFrame(dict(nav=1., interest=0., cash=.70, gold=0., bond=0., stock=.30), index=self.days)
        self.obs = pd.DataFrame(dict(left1=.06, left5=.003, age=np.arange(1, self.n+1)), index=self.days)
        self.ledger = SimpleNamespace(shares=[np.zeros(5)]+[np.array([.1, .1, .1, 0., 0.]) for _ in self.days])
        raw = np.zeros((4, self.n, 3), np.float32)
        raw[:] = np.array([10., 9., 11., 1000.])[:, None, None]
        self.tape = ac.Tape(self.days, self.codes, raw)

    def simulate(self, tape=None):
        return clearance.simulate(self.b, self.inputs, self.ledger, self.d, self.obs,
                                  1_000_000, False, self.tape if tape is None else tape)

    def test_actual_turnover_limits_use_each_day_and_unchanged_opening_price(self):
        x = self.simulate()
        self.assertEqual(len(x), 4)
        np.testing.assert_allclose(x.equity, .3)
        np.testing.assert_allclose(x.proxy1, 0.)
        np.testing.assert_allclose(x.five1, .15)
        np.testing.assert_allclose(x.one1, .27)
        np.testing.assert_allclose(x.one5, .15)
        np.testing.assert_allclose(x.five5, 0.)
        self.assertEqual(len(clearance.summarize(x)), 24)
        self.b.marks[5, 0] = .91
        self.tape.values[0, 5, 0] = 9.1
        self.assertAlmostEqual(self.simulate().one5.iat[0], .15, places=6)

    def test_no_sale_on_decision_day_no_information_after_day_five(self):
        base = self.simulate()
        self.tape.values[3, 0] = 0.
        self.tape.values[3, 6:] = 0.
        changed = self.simulate()
        pd.testing.assert_series_equal(base.iloc[0], changed.iloc[0], check_exact=True)
        self.assertGreater(changed.one5.iat[1], base.one5.iat[1])
        np.testing.assert_array_equal(self.ledger.shares[1], [.1, .1, .1, 0., 0.])

    def test_halt_missing_quote_down_limit_or_removal_does_not_generate_cash(self):
        self.tape.values[0, 1:6, 0] = 9.
        self.tape.values[3, 1:6, 1] = 0.
        self.inputs.status[1:6, 2] = 0
        x = self.simulate()
        self.assertAlmostEqual(x.proxy5.iat[0], .1)
        self.assertAlmostEqual(x.quoted5.iat[0], .3)
        self.assertAlmostEqual(x.one5.iat[0], .3)
        self.b.out[1] = self.days[1].to_datetime64()
        self.assertAlmostEqual(self.simulate().proxy5.iat[0], .2)

    def test_cross_sectional_mapping_and_exact_opening_reconciliation(self):
        self.tape.values[3, 1:6, 2] = 0.
        expected = self.simulate()
        perm = [1, 2, 0]
        other = replace(self.tape, codes=self.codes[perm], values=self.tape.values[:, :, perm])
        pd.testing.assert_frame_equal(expected, self.simulate(other), check_exact=True)
        with self.assertRaises(ValueError):
            self.simulate(replace(self.tape, days=self.days[2:], values=self.tape.values[:, 2:]))
        self.d.loc[self.days[1], "stock"] = .28
        with self.assertRaises(AssertionError):
            self.simulate()

    def test_spanning_multiple_liquidity_days_and_units(self):
        self.inputs.capacity[0, :] = 0
        self.inputs.capacity[1, :] = 11
        x = self.simulate()
        self.assertAlmostEqual(x.proxy1.iat[0], .30)
        # 估单上界按两个主板 1.1 和一个科创板 1.2 分别折算。
        self.assertAlmostEqual(x.proxy1.iat[1], .30-.055*(2/1.1+1/1.2))
        self.assertAlmostEqual(x.five5.iat[0], 0.)
        self.assertAlmostEqual(x.one5.iat[0], .18)
        self.assertEqual(x.shock.sum(), 1)

    def test_odd_lots_only_at_final_exit_and_invalid_share_budget(self):
        position = np.broadcast_to([.00073, .0045, .01234], (4, 3)).copy()
        order = np.array([.00073, .00298, .01234])
        full = np.ones(3)
        qty = np.array([100_000., 100_000., 20_000.])
        args = (full, full*10, qty, full.astype(bool), np.array([False, False, True]), 1_000_000)
        left = clearance.step(position, order, *args)
        np.testing.assert_allclose(left[:, 0], 0.)
        np.testing.assert_allclose(left[2], [0., .0025, .00234])
        np.testing.assert_allclose(left[3], [0., .0025, .01034])
        with self.assertRaises(ValueError):
            clearance.step(position, -order, *args)
        with self.assertRaises(ValueError):
            clearance.step(-position, order, *args)

    def test_bundled_supplement_is_disjoint_and_accounted_for(self):
        data = Path(__file__).resolve().parents[1]/"data"
        main, supplement = ac.read(data), ac.read(data, clearance.FILE)
        tape = clearance.combine(main, supplement)
        self.assertEqual(len(supplement.index), 464318)
        self.assertEqual((len(tape.days), len(tape.codes), len(tape.index)), (3623, 3626, 919859))
        self.assertEqual(len(tape.index), len(main.index)+len(supplement.index))
        self.assertEqual(tape.days[0], pd.Timestamp("2011-01-04"))
        self.assertEqual(tape.days[-1], pd.Timestamp("2025-12-31"))

    def test_sparse_supplement_does_not_duplicate_source_keys(self):
        t = replace(self.tape, used=np.zeros((self.n, 3), bool))
        t.values[0, :, 2] = 10.09
        t.values[3, :, 1] = 8576.37
        t.lookup(0, np.array([1, 2]))
        t.lookup(2, np.array([0]))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ac.pack(t, folder/ac.FILE)
            base = ac.read(folder)
            t.used[:] = False
            expected = self.simulate(t)
            n = t.used.sum()
            clearance.supplement(t, base, folder/clearance.FILE)
            addition = ac.read(folder, clearance.FILE)
            self.assertEqual(len(addition.index), n-1)
            table = clearance.combine(base, addition)
            pd.testing.assert_frame_equal(expected, self.simulate(table), check_exact=True)
            with self.assertRaises(ValueError):
                clearance.combine(base, base)
            with self.assertRaises(ValueError):
                table.lookup(np.array([0, 1]), np.array([2]))
            with self.assertRaises(ValueError):
                table.lookup(np.array([1., 2.]), np.array([1, 2]))
            t.values[3, 0, 1] = 9000.
            with self.assertRaises(AssertionError):
                clearance.supplement(t, base, folder/clearance.FILE)

    def test_monotonic_results_and_empty_groups_rejected(self):
        x = self.simulate()
        x.loc[0, "one1"] = 0.
        with self.assertRaises(ArithmeticError):
            clearance.summarize(x)
        with self.assertRaises(ValueError):
            clearance.summarize(x.assign(shock=False))
