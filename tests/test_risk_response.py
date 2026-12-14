from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))


import joint
import risk_response as rs


class ResponseTests(TestCase):
    def test_moving_reference_changes_only_with_history(self):
        x = np.random.default_rng(124).normal(size=(252, 3))*.01
        weights = np.array([[.2, .3], [.1, .3], [.2, .4]])
        limit = rs.reprice(x, weights)
        np.testing.assert_allclose(limit, np.maximum(joint.risk(x@weights[:, 0]), joint.risk(x@weights[:, 1])))
        np.testing.assert_allclose(rs.reprice(2.*x, weights), 2.*limit)
        with self.assertRaises(ValueError):
            rs.reprice(x, weights[:, ::-1])

    def test_exceedance_must_be_in_same_metric(self):
        fixed = np.array([.01, .02, .01, .02])
        updated = np.array([.015, .02, .01, .02])
        actual = np.array([.012, .019, .009, .02])
        self.assertTrue(rs.trigger(actual, fixed, updated, relative=False)[0])
        self.assertFalse(rs.trigger(actual, fixed, updated, relative=True)[0])
        actual[3] += .0002
        alert, cap = rs.trigger(actual, fixed, updated, relative=True)
        self.assertTrue(alert)
        np.testing.assert_array_equal(cap, np.maximum(fixed, updated))
        with self.assertRaises(ValueError):
            rs.trigger(actual, fixed, updated*np.nan, relative=False)

    def test_exact_fee_in_one_stock_constraint(self):
        x = np.full((252, 1), -.05)
        amount = np.array([.6])
        fee = np.array([.01])
        limits = np.array([.1, .02]*2)
        q, info = rs.projection(x, amount, amount, fee, limits)
        self.assertAlmostEqual(q[0], .01/(.05-.02*.01))
        self.assertAlmostEqual(info["projected"], 0.)
        self.assertAlmostEqual(info["objective"], info["lower"])

    def test_selective_sale_reduces_disturbance(self):
        x = np.tile([-.02, -.04], (252, 1))
        weights = np.array([.4, .4])
        limits = np.array([.1, .02]*2)
        q, info = rs.projection(x, weights, weights, np.zeros(2), limits)
        z, simple = rs.projection(x, weights, weights, np.zeros(2), limits, uniform=True)
        np.testing.assert_allclose(q, [.04, .08], atol=1.e-9)
        np.testing.assert_allclose(z, [.2/3]*2, atol=1.e-9)
        self.assertLess(info["objective"], simple["objective"])
        self.assertAlmostEqual(info["objective"], info["lower"])
        self.assertLess(q.sum(), z.sum())

    def test_suspension_and_unreachable_risk(self):
        x = np.tile([-.02, -.04], (252, 1))
        held = np.array([.5, .4])
        cap = np.array([0., .1])
        limits = np.array([.1, .01]*2)
        q, info = rs.projection(x, held, cap, np.zeros(2), limits)
        np.testing.assert_allclose(q, cap)
        self.assertGreater(info["projected"], .01)
        self.assertLess(info["projected"], info["initial"])
        self.assertAlmostEqual(info["full"], info["projected"])
        q, _ = rs.projection(x, held, cap*0., np.zeros(2), limits)
        self.assertFalse(q.any())

    def test_dont_sell_a_hedge_that_only_worsens_risk(self):
        x = np.tile([.01, -.10], (252, 1))
        held = np.array([.5, .4])
        q, info = rs.projection(x, held, np.array([.5, 0.]), np.zeros(2), np.array([.1, .01]*2))
        self.assertTrue(info["initial"] > 0.)
        self.assertFalse(q.any())

    def test_random_portfolios_partial_capacity_and_scaling(self):
        rng = np.random.default_rng(321)
        for n in (4, 13, 33):
            x = (rng.normal(size=(252, n))+rng.normal(size=(252, 1)))*.018
            w = rng.dirichlet(np.ones(n))*.85
            cap = rng.uniform(.4, 1., n)*w
            cap[-2:] = 0.
            fee = rng.uniform(.001, .02, n)
            bound = joint.risk(x@w)*.8
            q, info = rs.projection(x, w, cap, fee, bound)
            _, base = rs.projection(x, w, cap, fee, bound, uniform=True)
            self.assertTrue(((0. <= q) & (q <= cap+1.e-12)).all())
            self.assertLessEqual(info["objective"], base["objective"]+1.e-10)
            self.assertLessEqual(info["lower"], info["objective"]+1.e-8)
            after = joint.risk(x@(w-q))/(1.-fee@q)
            self.assertLessEqual((after-bound).max(), info["full"]+1.e-9)

    def test_invalid_portfolio_or_cost(self):
        x = np.zeros((252, 3))
        held = np.array([.5, .2, .1])
        bound = np.ones(4)
        for cap, fees in ((held+.001, held), (held, -held), (held, held*10.), (held, held*np.nan)):
            with self.assertRaises(ValueError):
                rs.projection(x, held, cap, fees, bound)
        q, _ = rs.projection(x, held, held, held, bound)
        self.assertFalse(q.any())
