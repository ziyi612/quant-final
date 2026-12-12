"""用合成持仓验证净交易方向和额度。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
from stock_budget import Budget, plan, rebudget


class BudgetTests(TestCase):
    def test_locked_positions(self):
        # 可卖 0.05，至少剩 0.35。买入两只新股票合计只能用 0.15。
        held = np.array([.40, 0., 0.])
        goal = np.array([0., .30, .20])
        limits = np.array([.05, .8, .8])
        order = plan(held, goal, limits, .5, 0)
        np.testing.assert_allclose(order, [0., .09, .06])
        np.testing.assert_allclose(np.maximum(order, held-limits), [.35, .09, .06])
        order = plan(held, goal/2, limits, .5, 0)
        self.assertFalse(order.any())

    def test_no_trade_when_holding_gap_disagrees(self):
        held = np.array([.41, .41, 0.])
        goal = np.array([.06, .30, .30])
        for direction, a, b in [(1, held, goal), (-1, goal, held)]:
            np.testing.assert_array_equal(plan(a, b, np.ones(3), .5, direction), a)
        # 卖出上限使第一只无法减仓，第二只最多减 0.1。
        sold = plan(held, goal, np.array([0., .1, 1.]), .5, -1)
        np.testing.assert_allclose(sold, [.41, .31, 0.])
        bought = plan(goal, held, np.array([.04, .1, 0.]), .5, 1)
        np.testing.assert_allclose(bought, [.10, .4, .30])

    def test_inventory_bounds(self):
        rng = np.random.default_rng(832)
        for _ in range(250):
            held, target = rng.dirichlet(np.ones(15), size=2)*rng.random((2, 1))
            target = np.minimum(target, .15)
            limit = rng.uniform(0, .05, len(held))*(rng.random(len(held)) > .2)
            for d in (0, 1, -1):
                w = plan(held, target, limit, .15, d)
                self.assertTrue((w >= 0).all())
                self.assertTrue((w <= np.maximum(.15, held)+1e-12).all())
                if d:
                    self.assertTrue(((w-held)*d >= -1e-12).all())
                    self.assertTrue((np.abs(w-held) <= limit+1e-12).all())
                    if d*(target.sum()-held.sum()) <= 0:
                        np.testing.assert_array_equal(w, held)
                    self.assertLessEqual(abs(w.sum()-held.sum()), abs(target.sum()-held.sum())+1e-12)
                else:
                    floors = np.maximum(held-limit, 0)
                    reserved = np.maximum(floors, np.minimum(target, held)).sum()
                    projected = np.clip(w, floors, held+limit)
                    self.assertLessEqual(projected.sum(), max(target.sum(), reserved)+1e-12)

    def test_sizing(self):
        t = np.full(4, .2)
        x = np.arange(4.)
        for coverage in (0., .25, 1.):
            limit = t*coverage
            weights, c = rebudget(t, limit, t, x, -x, .30)
            self.assertAlmostEqual(weights.sum(), t.sum())
            self.assertAlmostEqual(coverage, c)
            self.assertLessEqual(weights.max(), .30)
            self.assertTrue((np.diff(weights)*(2*coverage-1) >= -1e-14).all())
            self.assertGreater((weights[-1]-weights[0])*(2*coverage-1), 0.)
            order = np.array([2, 3, 1, 0])
            mix, _ = rebudget(t, limit, t, x[order], -x[order], .30)
            np.testing.assert_allclose(mix, weights[order])
        neutral, _ = rebudget(t, t, t, np.ones(4), -x, .30)
        np.testing.assert_allclose(neutral, t)
        with self.assertRaises(ValueError):
            rebudget(t, -t, t, x, x, .30)

    def test_order_cutoff_and_flags(self):
        prices = np.ones((6, 4))
        s = SimpleNamespace(index=5, raw=np.arange(8.).reshape(4, 2), volatility=np.ones(4), date=5)
        t = np.full(4, .2)
        args = (np.array([.4, .3, .2, 0.]), .1, t, np.ones(4), 1.1)
        for weight in (False, True):
            for trade in (False, True):
                policy = Budget({5: 1}, .35, use_weights=weight, use_plan=trade)
                w = policy(s, prices, *args)
                if trade:
                    np.testing.assert_allclose(w, args[0], rtol=0., atol=1e-15)
                elif weight:
                    self.assertGreater(w[-1], w[0])
                else:
                    np.testing.assert_array_equal(w, t)
                self.assertAlmostEqual(policy.log[0]["desired"], .8)
                with self.assertRaises(ValueError):
                    policy(s, np.vstack([prices, prices[-1]]), *args)
