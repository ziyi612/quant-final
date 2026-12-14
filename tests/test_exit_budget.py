from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import exit_budget as exit_test
from market_data import auction_bands
import net_portfolio as net


class LiquidationTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2022-02-01", periods=253)
        self.codes = np.asarray(["600001.SH", "300001.SZ"])
        self.bands = auction_bands(self.codes)
        self.status = np.ones((253, 2), dtype=np.uint8)
        self.amount = np.full((253, 2), 110, dtype=np.uint16)
        self.marks = np.full((253, 2), 10.)

    def paths(self):
        return exit_test.windows(self.marks, self.status, self.amount, self.bands, self.days, .05)

    def test_uses_previous_amount_and_next_close_status(self):
        self.amount[5] = 0
        x = self.paths()
        self.assertEqual(x.shape, (248, 2))
        self.assertAlmostEqual(x[0, 0], 5*500000.)
        self.assertAlmostEqual(x[1, 0], 4*500000.)
        self.assertAlmostEqual(x[0, 1], 5*550000./1.2)
        self.status[1] = 0
        self.assertAlmostEqual(self.paths()[0, 0], 4*500000.)
        self.marks[3:, :] *= .9
        x = self.paths()
        self.assertAlmostEqual(x[0, 0], (1.+2./.9)*500000.)
        self.assertAlmostEqual(x[0, 1], (2.+2./.9)*550000./1.2)

    def test_matches_stepwise_liquidation_of_fixed_shares(self):
        rng = np.random.default_rng(263)
        self.amount[:] = rng.integers(0, 51, self.amount.shape)
        self.status[:] = rng.choice([0, 1], self.status.shape)
        self.marks *= np.cumprod(1.+rng.normal(0., .025, self.marks.shape), 0)
        x = self.paths()
        for i in range(0, 248, 5):
            for j, upper in enumerate((1.1, 1.2)):
                total = 0.
                for t in range(i, i+5):
                    ratio = self.marks[t+1, j]/self.marks[t, j]
                    if self.status[t+1, j] and 2.002-upper < ratio <= upper:
                        total += float(self.amount[t, j])*100000.*.05/(upper*self.marks[t, j])
                self.assertAlmostEqual(x[i, j], total*self.marks[i, j])

    def test_historical_capacity_quantile_no_future_day(self):
        self.status[80:101, 0] = 0
        self.amount[50:61, 1] = 0
        result = exit_test.stress(self.marks, self.status, self.amount, self.bands, self.days, .05, conditional=False)
        self.assertEqual(result[0], 0.)
        self.assertGreater(result[1], 0.)
        self.assertTrue(((self.paths() < result).sum(0) <= 12).all())
        with self.assertRaises(ValueError):
            exit_test.stress(self.marks[:-1], self.status, self.amount, self.bands, self.days, .05)
        with self.assertRaises(ValueError):
            exit_test.windows(self.marks, self.status, self.amount, self.bands, self.days[::-1], .05)

    def test_condition_only_on_start_not_subsequent_halts(self):
        self.status[45, 0] = 0
        self.amount[45:65, 0] = 0
        args = self.marks, self.status, self.amount, self.bands, self.days, .05
        self.assertEqual(exit_test.stress(*args, conditional=False)[0], 0.)
        adjusted = exit_test.stress(*args)[0]
        eligible = (self.status[:-5, 0] == 1) & (self.amount[:-5, 0] > 0)
        empirical = self.paths()[eligible, 0]
        self.assertEqual(adjusted, np.sort(empirical)[len(empirical)//20])
        self.assertGreater(adjusted, 0.)
        self.assertEqual(empirical[44], 0.)
        self.amount[:-5, 0] = 0
        self.assertEqual(exit_test.stress(*args)[0], 0.)

    def test_clearance_when_trade_today_then_five_days_locked(self):
        self.amount[:] = 0
        self.amount[0] = 110
        self.status[1:6] = 0
        args = self.marks, self.status, self.amount, self.bands, self.days, .05
        np.testing.assert_array_equal(exit_test.stress(*args), [0., 0.])

    def test_cash_reallocation_respects_old_risk_reference(self):
        s = SimpleNamespace(date=self.days[-1], index=252, eligible=np.r_[True, True, False, False])
        panel = {s.index: SimpleNamespace(scores={"net": np.zeros(4)})}
        table = pd.DataFrame(dict(signal_date=[s.date], dispersion=[.1]))
        codes = np.r_[self.codes, np.array(["gold", "bond"])]
        inputs = SimpleNamespace(capacity=self.amount, status=self.status)
        current = exit_test.Equity(panel, table, 100000000, 15, inputs, codes, self.days, False, "exit_budget")
        old = net.Policy(panel, table, 100, .0015)
        qty = np.array([.001, 0., 0., 0.])
        history = np.column_stack([self.marks, np.ones_like(self.marks)])
        desired = np.r_[.015, .006, 0., 0.]
        limits, upper = np.r_[.0055, .03, .20, .20], np.r_[1.1, 1.2, 1.1, 1.1]
        args = s, history, qty, .99, desired, limits, upper
        before = old(*args)
        after = current(*args)
        self.assertGreater(before[0], after[0])
        self.assertAlmostEqual(after[0], .005)
        self.assertAlmostEqual(after.sum(), before.sum())
        np.testing.assert_array_equal(current.reference, old.reference)
        self.assertEqual(len(current.audit), 1)
        self.assertGreater(current.diagnostics[0]["redistributed"], .009)
        self.assertAlmostEqual(current.room, 1.-before.sum())

    def test_stranded_old_shares_are_not_treated_as_cash(self):
        policy = object.__new__(exit_test.Equity)
        policy.limit = np.array([.002, .01, .03])
        lower = np.array([.009, 0., 0.])
        actual = policy.upper_bounds(None, None, None, None, lower, np.full(3, .02))
        np.testing.assert_array_equal(actual, [.009, .01, .02])

    def test_effects_match_relative_wealth_and_stock_identity(self):
        def table(weights, rate):
            w = np.asarray(weights)
            return pd.DataFrame(dict(holding=w*rate, weight=w, gold=0., bond=0., opening=0.,
                                     income=0., cost=0., repo=0., net=w*rate))
        x = table([0., .5, .4, .6], np.array([0., -.1, .08, .02]))
        y = table([.8, .5, .2, .6], np.array([.01, -.1, .08, .02]))
        z = exit_test.effects(x, y).set_index("measure")
        self.assertAlmostEqual(z.composition.abs().max(), 0.)
        self.assertAlmostEqual(z.loc["annual_log", "exposure"], (np.log1p(y.net)-np.log1p(x.net)).sum()*63)
        v = table(x.weight, np.array([0., -.05, .06, .03]))
        split = exit_test.effects(x, v).set_index("measure")
        self.assertAlmostEqual(split.exposure.abs().max(), 0.)
        self.assertAlmostEqual(split.loc["original_drawdown_log", "composition"], np.log(.975/.95))
        self.assertAlmostEqual(split.loc["original_tail_mean", "composition"], .025)
        with self.assertRaises(ValueError):
            exit_test.effects(x, v.iloc[1:])

    def test_last_five_closes_only_used_for_post_settlement_diagnostics(self):
        b = SimpleNamespace(codes=np.r_[self.codes, np.asarray(["gold", "bond"])], dates=self.days,
                            marks=np.column_stack([self.marks, np.ones_like(self.marks)]))
        ledger = SimpleNamespace(tickets={2: None, 8: None}, shares=[np.r_[.01, .01, 0., 0.]]*11)
        inputs = SimpleNamespace(capacity=self.amount, status=self.status)
        d = pd.DataFrame(dict(cash=.8, stock=.2, gold=0., bond=0.), index=self.days[-10:])
        detail = exit_test.ex_post(b, inputs, ledger, d, 100000000, False)
        self.assertEqual(len(detail), 1)
        self.assertEqual(detail.date.iat[0], self.days[-9])
        self.status[-8:] = 0
        stopped = exit_test.ex_post(b, inputs, ledger, d, 100000000, False)
        self.assertAlmostEqual(stopped.remaining.iat[0], .2)
        self.assertLess(detail.remaining.iat[0], stopped.remaining.iat[0])
