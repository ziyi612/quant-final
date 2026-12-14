from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import elastic
import exit_budget


class ReserveRoster(TestCase):
    def test_greedy_allocation_matches_explicit_scan(self):
        rng = np.random.default_rng(811)
        for n in (0, 1, 5, 97, 185):
            for slots in (0, n//2, n, n+1):
                vol = rng.uniform(.01, .07, n)
                locked, day, week = rng.uniform(0., .03, (3, n))
                actual = elastic.distribute(.05, slots, .0003, vol, locked, day, week)
                left = .05
                expected = np.zeros(n)
                for i in range(min(n, slots)):
                    bound = min(.02, .0003/vol[i], day[i], week[i])
                    take = min(max(0., bound-locked[i]), left)
                    expected[i] = take
                    left -= take
                np.testing.assert_allclose(actual, expected, atol=1.e-14)

    def test_limits_and_stranded_shares(self):
        vol = np.array([.01, .06, .02, .02, .02])
        held = np.array([0., 0., .002, 0., .02])
        day = np.array([1., 1., .008, 1., .001])
        week = np.array([1., 1., 1., .009, 1.])
        result = elastic.distribute(.08, 5, .0006, vol, held, day, week)
        np.testing.assert_allclose(result, [.02, .01, .006, .009, 0.])
        for n, risk, gap in ((-1, .0006, .08), (5, 0., .08), (5, .0006, -.1)):
            with self.assertRaises(ValueError):
                elastic.distribute(gap, n, risk, vol, held, day, week)

    def setUp(self):
        n = 111
        self.days = pd.bdate_range("2020-02-03", periods=263)
        self.codes = np.array([f"{600001+j}.SH" for j in range(n)]+["gold", "bond"])
        self.group = np.arange(n)%3
        self.inputs = SimpleNamespace(status=np.ones((263, n), dtype=np.uint8),
                                      capacity=np.full((263, n), 1000, dtype=np.uint16))
        self.signal = SimpleNamespace(index=252, date=self.days[252], eligible=np.arange(n+2) < n,
                                      volatility=np.full(n+2, .025))
        self.scores = np.linspace(1., 0., n+2)
        self.forecast = {252: SimpleNamespace(scores={"net": self.scores})}
        self.table = pd.DataFrame(dict(signal_date=[self.signal.date], dispersion=[.1]))
        self.history = np.ones((253, n+2))
        self.held = np.r_[np.full(100, .012), np.zeros(13)]
        self.target = np.r_[np.full(100, .009), np.zeros(13)]
        self.limit = np.full(n+2, .011)
        self.upper = np.full(n+2, 1.1)

    def evaluate(self, *, cash=.8, expand=True, old=False):
        args = (self.forecast, self.table, 100_000_000, 15, self.inputs, self.codes, self.days, False)
        equity = (exit_budget.Equity(*args, "exit_budget") if old else
                  elastic.Equity(*args, self.group, expand=expand))
        plan = equity(self.signal, self.history, self.held, cash, self.target, self.limit, self.upper)
        return equity, plan

    def test_original_risk_reference_and_no_enlargement_of_etf_room(self):
        control, base = self.evaluate(old=True)
        fixed, same = self.evaluate(expand=False)
        active, current = self.evaluate()
        np.testing.assert_array_equal(same, base)
        np.testing.assert_array_equal(active.reference, control.reference)
        np.testing.assert_array_equal(current[:100], base[:100])
        np.testing.assert_allclose(current[100:-2], .005)
        self.assertAlmostEqual(current.sum(), base.sum()+.055)
        self.assertEqual(active.room, control.room)
        self.assertEqual(fixed.diagnostics[0]["routed"], 0.)
        self.assertEqual(active.diagnostics[0]["slots"], 200)
        self.assertEqual(active.diagnostics[0]["extra_names"], 11)
        self.assertFalse(current[-2:].any())

    def test_no_expansion_before_funding_or_when_original_list_suffices(self):
        self.held[:] = 0.
        unearned, original = self.evaluate(cash=1.)
        self.assertEqual(unearned.diagnostics[0]["slots"], 100)
        self.assertFalse(original[100:].any())
        self.limit[:] = 1.
        grown, adequate = self.evaluate(cash=3.1)
        self.assertEqual(grown.diagnostics[0]["slots"], 300)
        self.assertFalse(adequate[100:].any())
        self.assertAlmostEqual(adequate.sum(), .9)

    def test_future_quotes_not_used_and_ineligible_stocks_excluded(self):
        self.signal.eligible[101] = False
        self.inputs.status[:, 102] = 0
        active, before = self.evaluate()
        self.assertEqual(active.diagnostics[0]["extra_names"], 9)
        self.assertEqual(before[101]+before[102], 0.)
        self.inputs.status[253:] = 3
        self.inputs.capacity[253:] = 0
        _, after = self.evaluate()
        np.testing.assert_array_equal(before, after)

    def test_invalid_or_changed_roster_cannot_drop_original_targets(self):
        self.held[:] *= .5
        self.scores[100:-2] = 100.
        self.limit[:] *= .5
        self.forecast[252].scores["net"] = self.scores
        with self.assertRaises(ArithmeticError):
            self.evaluate(cash=.41)
