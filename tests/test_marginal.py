from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import marginal
import net_portfolio


class MarginalTests(TestCase):
    def rank(self, alpha, held, ceiling=1., fee=.01, **extra):
        x = np.asarray(held, float)
        return marginal.difference(np.broadcast_to(alpha, x.shape), x, 1., np.broadcast_to(ceiling, x.shape),
                                   np.ones_like(x), fee, np.full_like(x, .03), extra.get("impact", 0.))

    def test_liquid_limit_matches_old_selection_floor_and_cap(self):
        scores = np.array([.03, .01, .011, .06, .01, .04])
        held = np.array([0., 2., 1., 0., 0., 1.])
        rank, amount, credit = self.rank(scores, held, 3.)
        np.testing.assert_allclose(amount, 1.)
        np.testing.assert_allclose(rank+.01, scores+.02*(held > 0.))
        np.testing.assert_allclose(credit, .02*(held > 0.)-.01)

    def test_credit_continuous_in_remaining_shares(self):
        h = np.array([0., .00001, .2, .5, .6, 1., 2.])
        rank, amount, cost = self.rank(.02, h, 2.)
        np.testing.assert_allclose(rank, .01+.02*np.minimum(h, 1.))
        np.testing.assert_allclose(amount, 1.)
        self.assertAlmostEqual(cost[3], 0.)
        self.assertAlmostEqual(rank[1]-rank[0], .0000002)

    def test_stranded_inventory_cannot_create_alpha_or_avoided_cost(self):
        rank, amount, cost = self.rank(.10, [3., .8, .4, 0.], [.5, 0., .3, .3])
        np.testing.assert_allclose(amount, [0., 0., .6, .3])
        np.testing.assert_allclose(cost, [0., 0., 0., -.003])
        np.testing.assert_allclose(rank, [0., 0., .06, .027])

    def test_equivalence_to_two_independent_accounts_with_impact(self):
        rng = np.random.default_rng(13)
        alpha, held = rng.normal(.01, .04, 200), rng.uniform(0., 2., 200)
        size, upper = rng.uniform(.01, 3., 200), rng.uniform(1.1, 1.2, 200)
        sigma = rng.uniform(.01, .05, 200)
        rate = np.sqrt(.025)
        rank, exposure, saved = marginal.difference(alpha, held, 1., size, upper, .005, sigma, rate)

        def proxy(goal):
            buy = np.minimum(np.maximum(0., goal-held), size/upper)
            sell = np.minimum(np.maximum(0., held-goal), size/upper)
            amount = buy+sell
            cash = sell-buy-amount*(.005+sigma*np.sqrt(.025*amount/size))
            equity = held+buy-sell
            return cash+equity*(1.+alpha), equity

        kept, a = proxy(1.)
        removed, b = proxy(0.)
        np.testing.assert_allclose(rank, kept-removed, rtol=0., atol=2.e-15)
        np.testing.assert_allclose(exposure, a-b, rtol=0., atol=2.e-15)
        np.testing.assert_allclose(saved, kept-removed-(a-b)*alpha, rtol=0., atol=2.e-15)

    def test_selection_consumes_exactly_one_order_and_honors_venue_limits(self):
        names = 6
        group = np.array([0, 0, 1, 1, 2, 2])
        eligible = np.ones(names, bool)
        units = np.zeros(names+2)
        units[1] = .00001
        mark = np.ones_like(units)
        spec = {"risk_budget": "regime", "confirmed_exposure": {37: 1.}, "holdings": 4,
                "initial_capital": 100_000, "cost_bps": 100}
        cfg = {"capacity_participation": .05}
        signal = SimpleNamespace(index=37, date=pd.Timestamp("2020-01-23"), eligible=np.r_[eligible, False, False],
                                 adv=np.full(names+2, 2000.), volatility=np.full(names+2, .02))
        scores = np.array([.06, .011, .05, .04, .03, .02])
        held = units[:-2] > 0.
        reference = net_portfolio.select(scores, eligible, held, 4, group, .01)
        rule = marginal.Ranking()
        args = (scores, eligible, held, 4, group)
        with self.assertRaises(ValueError):
            rule.select(*args)
        rule.prepare(signal, units, 1.-units.sum(), mark, spec, cfg, mark)
        with self.assertRaises(ValueError):
            rule.prepare(signal, units, 1., mark, spec, cfg, mark)
        chosen = rule.select(*args)
        self.assertIn(1, reference)
        self.assertNotIn(1, chosen)
        self.assertEqual(rule.records[0]["changed_names"], 1)
        self.assertGreater(rule.records[0]["expected_gain"], 0.)
        self.assertTrue((np.bincount(group[chosen]) <= 2).all())
        with self.assertRaises(ValueError):
            rule.select(*args)

    def test_invalid_signal_rejected(self):
        with self.assertRaises(ValueError):
            self.rank(.1, [1., -1.])
        with self.assertRaises(ValueError):
            self.rank(.1, [1.], -1.)
        with self.assertRaises(ValueError):
            self.rank(np.nan, [1.])
        with self.assertRaises(ValueError):
            marginal.Ranking("unknown")
