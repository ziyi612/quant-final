"""净超额收益与交易约束的独立小算例，测试不需要金融数据或额外优化器。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import net_portfolio as net
import net_study
import resilience_study


class AllocationTests(TestCase):
    def test_same_sized_replacement_includes_both_fees(self):
        scores = np.array([.007, .004, .012, .001])
        eligible = np.ones(4, bool)
        held = np.array([False, True, True, False])
        group = np.array([0, 0, 1, 1])
        pick = net.select(scores, eligible, held, 2, group, .002)
        self.assertEqual(set(pick), {1, 2})
        pick = net.select(scores, eligible, held, 2, group, .001)
        self.assertEqual(set(pick), {0, 2})

    def test_visibility_and_freeze(self):
        dates = pd.date_range("2016-01-01", periods=60, freq="MS")
        h = pd.DataFrame(dict(date=dates, maturity=dates+pd.Timedelta(days=27),
                              names=1000, slope=np.linspace(-.001, .014, len(dates))))
        before = net.coefficients(h, pd.Timestamp("2020-01-15"))
        h.loc[h.maturity.ge("2020-01-01"), "slope"] = 1.e4
        self.assertEqual(before, net.coefficients(h, pd.Timestamp("2025-11-29")))
        self.assertEqual(before["observations"], 48)
        h.loc[h.index == 47, "maturity"] = net.FREEZE
        self.assertEqual(net.coefficients(h, net.FREEZE)["observations"], 47)
        self.assertEqual(net.coefficients(h.assign(slope=-.5), net.FREEZE)["premium"], 0.)
        with self.assertRaises(ValueError):
            net.coefficients(h.iloc[:23], net.FREEZE)

    def test_bounded_allocation(self):
        lo, hi = np.array([0., .25, .1]), np.array([.1, .45, .3])
        w = net.bounded(np.array([.2, .2, .2]), lo, hi, .48)
        np.testing.assert_allclose(w, [.1, .25, .13])
        with self.assertRaises(ValueError):
            net.bounded(np.ones(3), lo, hi, .9)
        with self.assertRaises(ValueError):
            net.bounded(np.ones(3), lo, hi, .2)

    def test_exact_no_risk_solution(self):
        # 两股风险和交易成本相同，最优偏移量 = (a1-a2-2*fee)/(.1*(1/v1+1/v2))。
        v = np.array([.4, .4])
        alpha = np.array([.032, .004])
        lo, hi = np.zeros(2), np.full(2, .8)
        w, info = net.allocate(v, v, alpha, .1, .004, lo, hi, np.zeros((252, 2)), np.zeros(252))
        np.testing.assert_allclose(w, [.44, .36], atol=1e-10)
        self.assertLess(info["optimum_gap"], 1e-8)
        w, _ = net.allocate(v, v, alpha, .1, .015, lo, hi, np.zeros((252, 2)), np.zeros(252))
        np.testing.assert_allclose(w, v)

    def test_past_risk_binds(self):
        # 第一只收益预测更高，增持会同时扩大历史波动和平均尾部损失。
        v = np.full(2, .4)
        r = np.zeros((252, 2))
        r[::3, 0] = -.05
        r[1::3, 0] = .05
        w, info = net.allocate(v, v, np.array([.08, .01]), .025, .001, np.zeros(2), np.ones(2), r, np.zeros(252))
        np.testing.assert_allclose(w, v, atol=1e-7)
        self.assertGreater(info["planes"], 0)
        self.assertLess(info["daily_risk_excess"], 1.1e-9)

    def test_supporting_planes_are_lower_bounds(self):
        rng = np.random.default_rng(85)
        returns = rng.normal(0., .02, (252, 8))
        frozen = rng.normal(0., .003, 252)
        anchor = np.full(8, .10)
        f, df = net.risks(returns, anchor, frozen)
        for _ in range(25):
            w = rng.dirichlet(np.ones(8))*.8
            other, _ = net.risks(returns, w, frozen)
            self.assertTrue((other >= f+df@(w-anchor)-1e-12).all())

    def test_correct_risk_solver_residue_without_relaxing_bound(self):
        r = np.zeros((252, 3))
        r[::4, 0] = -.05
        r[1::4, 0] = .05
        benchmark = np.array([.40, .30, .10])
        bound = net.risks(r, benchmark, np.zeros(252))[0]
        proposed = benchmark+np.array([1.e-7, -1.e-7, 0.])
        lo, hi = np.array([0., 0., .10]), np.array([.5, .5, .10])
        fixed = net.polish(proposed, lo, hi, r, np.zeros(252), bound)
        self.assertAlmostEqual(fixed.sum(), benchmark.sum(), places=12)
        self.assertAlmostEqual(fixed[-1], .10)
        self.assertLessEqual((net.risks(r, fixed, np.zeros(252))[0]-bound).max(), 1.e-11)
        self.assertLess(np.abs(fixed-proposed).sum(), 1.e-6)

    def test_compare_to_enumerated_feasible_trades(self):
        rng = np.random.default_rng(70)
        v = np.array([.3, .4, .1])
        r = rng.normal(0., .015, (252, 3))
        fixed = rng.normal(0., .002, 252)
        h = np.array([.3, .2, .2])
        cap = np.full(3, .5)
        mu = np.array([.008, -.01, .012])
        w, info = net.allocate(v, h, mu, .02, .0015, np.zeros(3), cap, r, fixed)
        score = lambda x: net.benefit(x, v, h, mu/.02, .0015/.02)
        risk = net.risks(r, v, fixed)[0]
        self.assertAlmostEqual(w.sum(), .8, places=8)
        self.assertTrue((net.risks(r, w, fixed)[0] <= risk+1.1e-9).all())
        for i in range(26):
            for j in range(26):
                k = 40-i-j
                if 0 <= k <= 25:
                    p = np.array([i, j, k])*.02
                    if (net.risks(r, p, fixed)[0] <= risk+1.e-12).all():
                        self.assertGreaterEqual(score(w)+info["optimum_gap"]/.02+1e-7, score(p))

    def test_locked_old_name_and_trade_budget(self):
        n = 101
        signal = SimpleNamespace(index=252, date=pd.Timestamp("2022-05-09"), eligible=np.ones(n, bool))
        scores = {252: SimpleNamespace(scores={"net": np.zeros(n)})}
        costs = pd.DataFrame(dict(signal_date=[signal.date], dispersion=[.01]))
        policy = net.Policy(scores, costs, 100, .0015)
        holdings = np.r_[np.full(100, .002), .10]
        target = np.r_[np.full(100, .006), 0.]
        limits = np.r_[np.zeros(1), np.full(99, .03), .02]
        result = policy(signal, np.ones((253, n)), holdings, .7, target, limits, np.ones(n))
        self.assertAlmostEqual(result.sum(), .52, places=8)
        self.assertAlmostEqual(result[0], .002)
        self.assertAlmostEqual(result[-1], 0.)
        self.assertAlmostEqual(policy.audit[0]["stranded"], .08)
        self.assertLessEqual(result.max(), .02)

    def test_schedule(self):
        cases = [label for k in net_study.ORDER[1:]
                 for label, _, _ in resilience_study.scenarios(k, trial="net")
                 for _ in resilience_study.cases(label)]
        self.assertEqual(len(cases), 23)
        self.assertNotIn("crisis", cases)
