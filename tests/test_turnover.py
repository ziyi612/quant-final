"""撤单优化、同风险对照和多期归因的独立检查。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

from capacity import guarded_turnover, minimum_turnover, project
from turnover import check_plan, effects, link_difference, market_returns, split_daily


class CancellationTests(unittest.TestCase):
    def test_turnover_matches_independent_linear_program(self):
        rng = np.random.default_rng(19)
        for _ in range(24):
            n = 12
            target = np.r_[rng.uniform(.02, .13, 6), np.zeros(6)]
            backup = np.r_[np.zeros(6), rng.uniform(.01, 1., 4), np.zeros(2)]
            held = rng.dirichlet(np.ones(n))*rng.uniform(.05, 1.)
            cap = rng.uniform(0., .14, n)
            plan, floor, ceiling = project(target, held, cap, .12, backup)
            actual, log = minimum_turnover(plan, held, floor, ceiling, target, backup)
            # 直接最小化每笔买卖金额的绝对值。不限制方向，验证解析公式确实达到全局下界。
            group = np.vstack([target > 0, backup > 0]).astype(float)
            identity = np.eye(n)
            bounds = list(zip(floor, np.where(group.sum(axis=0) > 0, ceiling, floor)))+[(0., None)]*n
            ref = linprog(np.r_[np.zeros(n), np.ones(n)],
                          A_ub=np.block([[identity, -identity], [-identity, -identity]]),
                          b_ub=np.r_[held, -held], A_eq=np.c_[group, np.zeros_like(group)],
                          b_eq=group@plan, bounds=bounds, method="highs")
            self.assertTrue(ref.success)
            self.assertAlmostEqual(log["minimum_plan_turnover"], ref.fun/2, places=10)
            self.assertAlmostEqual(np.abs(actual-held).sum(), ref.fun, places=10)
            np.testing.assert_allclose(group@actual, group@plan, atol=1e-10)
            self.assertTrue((np.abs(actual-held) <= np.abs(plan-held)+1e-10).all())

    def test_no_offset_between_priority_groups_and_forced_exits(self):
        plan = np.array([.2, .15, .05])
        held = np.array([.3, .05, .3])
        primary, backup = np.array([1., 0., 0.]), np.array([0., 1., 0.])
        lower, upper = np.array([.0, .0, .05]), np.full(3, .4)
        x, _ = minimum_turnover(plan, held, lower, upper, primary, backup)
        y, _ = guarded_turnover(plan, held, upper, primary, backup, np.ones(3), np.ones(3), np.arange(3))
        np.testing.assert_array_equal(x, plan)
        np.testing.assert_array_equal(y, plan)
        with self.assertRaises(ValueError):
            minimum_turnover(plan, held, lower, upper, primary, primary)

    def test_guarded_cancellation_rejects_score_and_risk_deterioration(self):
        held, plan = np.array([.4, 0.]), np.array([.2, .2])

        def cancel(score, vol, cap=.4):
            return guarded_turnover(plan, held, np.full(2, cap), np.ones(2), np.zeros(2),
                                    np.array(score, float), np.array(vol, float), np.arange(2))[0]
        np.testing.assert_array_equal(cancel([2, 1], [1, 2]), held)
        np.testing.assert_array_equal(cancel([1, 2], [1, 2]), plan)
        np.testing.assert_array_equal(cancel([2, 1], [2, 1]), plan)
        np.testing.assert_allclose(cancel([2, 1], [1, 2], .3), [.3, .1])
        with self.assertRaises(ValueError):
            cancel([np.nan, 1], [1, 2])

    def test_orders_match_the_fractional_bipartite_optimum(self):
        rng = np.random.default_rng(381)
        for _ in range(60):
            n = 14
            held, plan = rng.uniform(0., .04, (2, n))
            ceiling = np.maximum(plan, rng.uniform(.01, .045, n))
            primary = np.ones(n)
            backup = np.zeros(n)
            score, vol = rng.integers(0, 4, (2, n)).astype(float)
            keys = np.arange(n).astype(str)
            args = plan, held, ceiling, primary, backup, score, vol, keys
            actual, nmatch = guarded_turnover(*args)
            order = rng.permutation(n)
            other, count = guarded_turnover(*(a[order] for a in args))
            np.testing.assert_array_equal(other, actual[order])
            self.assertEqual(count, nmatch)
            # 逐条列出允许的边，独立求能抵消的买入总额。这里没有复用贪心顺序。
            room = np.minimum(held, ceiling)-plan
            edges = [(i, j) for i in range(n) for j in range(n)
                     if room[i] < 0 < room[j] and score[i] <= score[j] and vol[i] >= vol[j]]
            if not edges:
                np.testing.assert_array_equal(actual, plan)
                continue
            matrix = np.zeros((n, len(edges)))
            for k, (i, j) in enumerate(edges):
                matrix[[i, j], k] = 1.
            optimum = linprog(-np.ones(len(edges)), A_ub=matrix, b_ub=np.abs(room), method="highs")
            self.assertTrue(optimum.success)
            self.assertAlmostEqual(np.abs(actual-plan).sum()/2, -optimum.fun, places=10)
            self.assertLessEqual((actual-plan)@vol, 1e-10)
            self.assertGreaterEqual((actual-plan)@score, -1e-10)

    def test_one_pair_cannot_subsidize_another_and_codes_break_ties(self):
        held = np.array([.2, .2, 0.])
        plan = np.array([.1, .1, .2])
        fields = plan, held, np.ones(3), np.ones(3), np.zeros(3)
        codes = np.array(["b", "a", "c"])
        value, count = guarded_turnover(*fields, np.array([2., 0., 1.]), np.ones(3), codes)
        np.testing.assert_allclose(value, [.2, .1, .1], atol=1e-12)
        self.assertEqual(count, 1)
        fields = np.array([.1, .1, .1]), *fields[1:]
        value, _ = guarded_turnover(*fields, np.ones(3), np.ones(3), codes)
        np.testing.assert_allclose(value, [.1, .2, 0.], atol=1e-12)
        with self.assertRaises(ValueError):
            guarded_turnover(*fields, np.ones(3), np.ones(3), np.array(["a", "a", "c"]))

    def test_invalid_ledger_cannot_claim_savings(self):
        t = pd.DataFrame(dict(reserve_plan_turnover=[.3], minimum_plan_turnover=[.1],
                              plan_turnover=[.2], saved_plan_turnover=[.1], score_change=[0.],
                              weighted_vol_change=[-.02], matched_pairs=[2]))
        check_plan(t, "guarded")
        with self.assertRaises(ArithmeticError):
            check_plan(t.assign(score_change=-.1), "guarded")
        with self.assertRaises(ArithmeticError):
            check_plan(t.assign(plan_turnover=.09), "guarded")
        with self.assertRaises(AssertionError):
            check_plan(t.assign(saved_plan_turnover=.25), "guarded")


class DifferenceTests(unittest.TestCase):
    def test_prior_universe_includes_terminal_loss_only_once(self):
        dates = pd.date_range("2021-01-29", periods=4)
        b = SimpleNamespace(dates=dates, marks=np.array([[1., 1., 1.], [1., 1.1, 1.],
                                                         [1., 1.1, 10.], [1., 1.21, 100.]]),
                            out=np.array([dates[2].date(), None, None], dtype="datetime64[D]"))
        signal = SimpleNamespace(date=dates[0], index=0, execute_index=1, eligible=np.array([True, True, False]))
        result = market_returns([(b, [signal], {}, {})])
        np.testing.assert_allclose(result, [.05, -.5, .1], atol=1e-12)
        with self.assertRaises(ValueError):
            market_returns([(b, [signal], {}, {})]*2)

    def test_sleeve_exposure_selection_fills_and_charges_are_separate(self):
        dates = pd.date_range("2020-01-01", periods=3)
        market = pd.Series([.04, -.01, .02], index=dates)

        def path(w, stock, auction, fee):
            return pd.DataFrame(dict(date=dates, prior=1., cash_before=1-w, close_before_trades=1+w*stock,
                                     intraday=auction, trading_cost=fee, return_net=w*stock+auction-fee))

        a = path(np.array([.5, .7, 0.]), np.array([.06, .03, 0.]), 0., .001)
        b = path(np.array([.8, .7, .5]), np.array([.06, -.02, .04]), .002, .0015)
        parts = split_daily(a, b, market)
        np.testing.assert_allclose(parts, [[.012, .006, 0., .002, -.0005],
                                           [0., 0., -.035, .002, -.0005],
                                           [.01, .01, 0., .002, -.0005]], atol=1e-12)
        np.testing.assert_allclose(split_daily(b, a, market), -parts, atol=1e-12)
        row = effects(a, b, market, 252, short=True)
        self.assertAlmostEqual(row["difference"], np.prod(1+b.return_net)-np.prod(1+a.return_net))
        self.assertAlmostEqual(row["baseline_scale"]*a.return_net.std(), row["revised_scale"]*b.return_net.std())
        with self.assertRaises(ValueError):
            split_daily(a, b, market.iloc[::-1])

    def test_link_handles_equal_days_and_equal_ending_wealth(self):
        a, b = np.array([.1, -.1, .2]), np.array([-.1, .1, .2])
        parts = np.array([[-.2, 0.], [0., .2], [.03, -.03]])
        for exponent in (1., 2., .25):
            value = link_difference(a, b, parts, exponent)
            np.testing.assert_allclose(value.sum(), 0., atol=1e-12)
            np.testing.assert_allclose(value, -link_difference(b, a, -parts, exponent), atol=1e-12)
            constant = link_difference(a, a, np.zeros_like(parts), exponent)
            np.testing.assert_array_equal(constant, np.zeros(2))
        with self.assertRaises(ValueError):
            link_difference(a, np.array([-.1, -1., 0.]), parts, 1.)

    def test_link_matches_annualized_return_difference_for_near_ties(self):
        a = np.linspace(-.03, .031, 750)
        b = a+np.where(np.arange(len(a))%2, 1e-11, -.0002)
        parts = np.column_stack([.3*(b-a), .7*(b-a)])
        delta = np.prod(1+b)**(252/750)-np.prod(1+a)**(252/750)
        np.testing.assert_allclose(link_difference(a, b, parts, 252/750), np.array([.3, .7])*delta, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
