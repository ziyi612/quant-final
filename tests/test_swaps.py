from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import balanced_study as study
import losses
import matched
import swaps


class OptimizationTests(TestCase):
    def test_supporting_planes_including_ties_and_zero(self):
        rng = np.random.default_rng(33)
        for fixed in (np.zeros(252), rng.normal(0., .005, 252), np.tile([0., -.01, .02], 84)):
            x = rng.normal(0., .001, (252, 7))
            for point in (np.zeros(7), rng.uniform(size=7)):
                plane = swaps.supports(fixed, x, point)
                self.assertEqual(plane.shape, (319, 7))
                for _ in range(8):
                    end = rng.uniform(size=7)
                    predicted = losses.curve(fixed+x@point)+plane@(end-point)
                    self.assertLessEqual((predicted-losses.curve(fixed+x@end)).max(), 1.e-12)

    def test_global_optimum_among_assigned_pairs_against_exact_enumeration(self):
        rng = np.random.default_rng(741)
        for four in (False, True):
            for _ in range(5):
                x = rng.normal(0., .01, 252)
                change = rng.normal(0., .002, (252, 6))-.03*x[:, None]
                gain = rng.uniform(.001, .1, 6)
                cap = losses.curve(x, four=four)
                best = max(np.dot(mask, gain) for mask in product((0, 1), repeat=6)
                           if np.all(losses.curve(x+change@mask, four=four) <= cap+1.e-12))
                use, _, unresolved = swaps.subset(x, change, gain, four=four)
                self.assertFalse(unresolved)
                self.assertAlmostEqual(use@gain, best)
                self.assertTrue((losses.curve(x+change@use, four=four) <= cap+1.e-12).all())

    def test_offsetting_moves_can_be_accepted_together(self):
        x = np.zeros(252)
        r = np.linspace(-.01, .01, 252)
        gain = np.array([2., 1., .5])
        use, _, unresolved = swaps.subset(x, np.column_stack([r, -r, np.ones(252)*-.01]), gain)
        np.testing.assert_array_equal(use, [True, True, False])
        self.assertFalse(unresolved)

    def test_empty_and_invalid_proposals(self):
        use, _, _ = swaps.subset(np.zeros(252), np.zeros((252, 0)), np.empty(0))
        self.assertEqual(len(use), 0)
        for gain in ([0.], [np.nan], [-1.], [1., 2.]):
            with self.assertRaises(ValueError):
                swaps.subset(np.zeros(252), np.zeros((252, 1)), np.asarray(gain))

    def test_abandon_incomplete_milp(self):
        with patch.object(swaps, "milp", return_value=SimpleNamespace(status=1)):
            use, step, unresolved = swaps.subset(np.zeros(252), -np.ones((252, 1)), np.ones(1))
        self.assertFalse(use.any())
        self.assertEqual(step, 1)
        self.assertTrue(unresolved)

    def test_fixed_matching_skips_held_liquidity_impact_and_other_strata(self):
        groups = np.r_[np.zeros(10, dtype=int), 1]
        target = np.zeros(13)
        target[:3] = [.01, .02, .015]
        positions = np.zeros_like(target)
        positions[[2, 3]] = 1.
        score = np.array([1., 2., 0., 20., 21., 22., 23., 9., 8., 4., 100.])
        impact = np.zeros_like(target)
        impact[4] = .1
        upper, limits = np.ones_like(target)*1.1, np.full_like(target, .03)
        limits[5] = .025
        upper[6] = 1.2
        idx = np.array([0, 1, 2, 3, 11, 12])
        loc, dest, gain = swaps.pairs(groups, score, idx, positions, target, limits, upper, 1., impact)
        np.testing.assert_array_equal(loc, [0, 1])
        np.testing.assert_array_equal(dest, [8, 7])
        self.assertAlmostEqual(gain.sum(), .21)


class ExchangeTests(TestCase):
    def setUp(self):
        n = 100
        date = pd.Timestamp("2012-06-01")
        self.n = n
        self.s = SimpleNamespace(date=date, index=252, eligible=np.r_[np.ones(n, bool), False, False],
                                 volatility=np.full(n+2, .01), raw=np.zeros((n+2, 2)))
        self.s.raw[:, 1] = -np.arange(n+2)
        idx = np.array([0, 10, n, n+1])
        target = np.zeros(n+2)
        target[idx] = [.02, .01, .05, .10]
        self.target = target
        x = np.zeros((252, 4))
        x[:, 0] = np.tile([.015, -.015], 126)
        x[:, -1] = .001
        shocks = x.copy()
        shocks[:, -1] = 0.
        self.history = np.ones((253, n+2))
        self.history[1:, 0] = (1.+x[:, 0]).cumprod()
        self.units = np.zeros(n+2)
        self.units[10] = .01
        self.vol = np.full(n, .02)
        evidence = np.zeros(n)
        evidence[1] = 4.
        self.snapshot = matched.Snapshot(date, self.vol, evidence, np.zeros(n))
        score = np.r_[np.zeros(n), 0., 0.]
        score[0] = .05
        score[10] = 1.
        limits = np.full(4, .1)
        self.policy = SimpleNamespace(units=[], pending=(x, shocks, idx, limits, np.full(4, .002),
                                      self.units[idx], 1.), tickets={1: (252, idx, limits)}, rows=[{}],
                                      severe=False, equity=SimpleNamespace(fee=.002, forecasts={
                                          252: SimpleNamespace(scores={"net": score})}))
        self.ex = swaps.Exchange({252: self.snapshot}, np.zeros(n, dtype=int))

    def apply(self):
        return self.ex.apply(self.policy, self.s, self.history, self.units, self.target,
                             np.full(self.n+2, .4), np.full(self.n+2, 1.1))

    def test_new_names_preserve_inventory_funds_and_two_return_conventions(self):
        new = self.apply()
        self.assertEqual(new[1], self.target[0])
        self.assertEqual(new[0], 0.)
        self.assertEqual(new[10], self.target[10])
        np.testing.assert_array_equal(new[-2:], self.target[-2:])
        x, shocks, idx, cap, rate, held, nav = self.policy.pending
        np.testing.assert_array_equal(idx, [1, 10, self.n, self.n+1])
        np.testing.assert_array_equal(idx, self.policy.tickets[1][1])
        self.assertTrue((x[:, 0] == 0.).all())
        self.assertTrue((x[:, -1] == .001).all())
        self.assertTrue((shocks[:, -1] == 0.).all())
        self.assertEqual(self.ex.audit[0]["swapped"], 1)
        self.assertLessEqual(self.ex.audit[0]["curve_change"], 1.e-12)
        self.assertEqual(self.ex.audit[0]["checked"], 319)
        with self.assertRaises(ValueError):
            self.apply()

    def test_guard_rejects_less_safe_reservation(self):
        original = self.policy.pending
        with patch.object(swaps, "safety", side_effect=[(.9, 0), (.8, 0)]):
            new = self.apply()
        np.testing.assert_array_equal(new, self.target)
        self.assertIs(self.policy.pending, original)
        self.assertEqual(self.ex.audit[0]["discarded"], 1)
        self.assertEqual(self.ex.audit[0]["swapped"], 0)

    def test_neutral_when_evidence_removed(self):
        self.ex.include_cost = False
        np.testing.assert_array_equal(self.apply(), self.target)
        self.assertEqual(self.ex.audit[0]["moved_weight"], 0.)

    def test_severe_impact_cannot_increase(self):
        self.policy.severe = True
        self.s.volatility[1] = .03
        np.testing.assert_array_equal(self.apply(), self.target)

    def test_no_extra_day_or_misaligned_snapshot(self):
        self.history = np.vstack([self.history, self.history[-1]])
        with self.assertRaises(ValueError):
            self.apply()
        self.history = self.history[:-1]
        self.s.date = self.s.date+pd.Timedelta(days=1)
        with self.assertRaises(ValueError):
            self.apply()

    def test_controls_and_shifted_calendars(self):
        names = {j[0] for j in study.jobs("regular", rule="swaps")}
        self.assertTrue({"calibration_only", "four_limits", "no_basis", "no_gold", "no_etf"} <= names)
        self.assertEqual(study.calendars("swaps"), study.calendars("losses"))
