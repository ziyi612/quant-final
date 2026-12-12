"""换手率估计、旧筹码重估及账户独立回补。只用合成输入。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import ownership as own


class CostDistributionTests(TestCase):
    @staticmethod
    def example():
        prices = np.full((253, 1), 10.)
        turns = np.zeros_like(prices)
        # 每个有换手的交易日替换一半存量。按时间先后，四批的存量权重为 1/16、1/8、1/4、1/2。
        turns[[0, -23, -5, -1]] = 100*np.log(2.)
        prices[[0, -23, -22, -5], 0] = [8., 12., 13., 9.]
        return prices, turns, np.ones_like(prices, dtype=bool)

    def test_cohort_mass_and_tied_price(self):
        p, v, active = self.example()
        # 现价 10，旧筹码中仅第一批盈利，按 21 日前价格 13 重估则两批都盈利。
        # 新筹码中前一批盈利，最后一批持平计半票。
        np.testing.assert_allclose(own.estimate(p, v, active), [2/3, 1/3, 1.])
        np.testing.assert_allclose(own.estimate(p*32, v, active), [2/3, 1/3, 1.])
        np.testing.assert_allclose(own.estimate(np.ones_like(p), v, active), [.5, .5, .5])
        # 停牌日即便有很大的换手率记录也不替换筹码。
        active[-5] = False
        v[-5] = 900.
        np.testing.assert_allclose(own.estimate(p, v, active), [.5, 1/3, 1.])

    def test_missing_and_insufficient_observations(self):
        p, v, active = self.example()
        for value in (0., np.nan):
            with self.assertRaises(ValueError):
                own.estimate(p, np.full_like(v, value), active)
        with self.assertRaises(ValueError):
            own.estimate(p, v, ~active)
        few = active.copy()
        few[:128] = False
        with self.assertRaises(ValueError):
            own.estimate(p, v, few)
        # 有历史交易，但近五日没有筹码转手，近期比例应取中性值。
        v[-5:] = 0.
        np.testing.assert_allclose(own.estimate(p, v, active), [.5, 1/3, 1.])
        v[1] = -1.
        with self.assertRaises(ValueError):
            own.estimate(p, v, active)
        with self.assertRaises(ValueError):
            own.estimate(p[:-1], v[:-1], active[:-1])
        with self.assertRaises(ValueError):
            own.estimate(p, v, active[:-1])

    def test_records_cutoff_and_alignment(self):
        p, v, active = self.example()
        dates = pd.bdate_range("2020-01-02", periods=254)
        b = SimpleNamespace(dates=dates, marks=np.vstack([p, [[10.]]]))
        traded = np.vstack([active, [[True]]])
        turns = np.vstack([v, [[0.]]])
        def signal(i, day):
            return SimpleNamespace(index=i, date=day, eligible=np.ones(1, bool))
        a, z = signal(252, dates[252]), signal(253, dates[253])
        first, later = list(own.records(b, [a], [z], traded, turns))
        b.marks[253] = 1.
        turns[253] = 50.
        same, changed = list(own.records(b, [a], [z], traded, turns))
        self.assertEqual(first, same)
        self.assertNotEqual(later, changed)
        for bad in (signal(251, dates[251]), signal(252, dates[253])):
            with self.assertRaises(ValueError):
                list(own.records(b, [bad], [], traded, turns))
        with self.assertRaises(ValueError):
            list(own.records(b, [a], [], traded, turns[:-1]))


class OwnershipBudgetTests(TestCase):
    @staticmethod
    def setup_inputs():
        dates = pd.bdate_range("2020-01-02", periods=10)
        q = pd.DataFrame({"ordered": .6}, index=dates)
        x = pd.DataFrame(.5, index=dates, columns=own.FIELDS)
        return q, x

    def test_cut_requires_both_weakness_and_lost_profits(self):
        q, x = self.setup_inputs()
        x.iloc[:5] = [[.25, .2, .6], [.5, .2, .6], [.25, .6, .2], [0., 0., 1.], [1., 0., 0.]]
        result = own.budgets(q, x, q.index[0])
        # 首次降幅为 0.75 × 0.4 × 0.5。防守不低于 25%，回补不超过满仓。
        np.testing.assert_allclose(result.cut.iloc[:5], [.15, 0., 0., .35, 0.])
        np.testing.assert_allclose(result.ownership.iloc[:5], [.45, .6, .6, .25, 1.])
        np.testing.assert_allclose(result.limit.iloc[:5], [0., .15, .15, .15, .50])
        np.testing.assert_array_equal(result.neighbors, q.ordered)

    def test_six_observation_memory_and_cold_start(self):
        q, x = self.setup_inputs()
        x.iloc[0] = [.25, .2, .6]
        x.iloc[1:] = [1., 0., 0.]
        old = own.budgets(q, x, q.index[0])
        np.testing.assert_allclose(old.limit, [0.]+[.15]*6+[0.]*3)
        np.testing.assert_allclose(old.ownership, [.45]+[.75]*6+[.6]*3)
        fresh = own.budgets(q, x, q.index[1])
        np.testing.assert_allclose(fresh.ownership, .6)
        np.testing.assert_allclose(fresh.restored, 0.)
        x.iloc[5:] = [0., 0., 1.]
        q.iloc[5:] = .3
        amended = own.budgets(q, x, q.index[0])
        pd.testing.assert_frame_equal(old.iloc[:5], amended.iloc[:5], check_exact=True)

    def test_budget_alignment_and_ranges(self):
        q, x = self.setup_inputs()
        for bad in (x.iloc[::-1], x.iloc[:, ::-1], x.assign(old=-.1),
                    x.assign(recent=np.nan), x.assign(prior_old=1.1)):
            with self.assertRaises(ValueError):
                own.budgets(q, bad, q.index[0])
        with self.assertRaises(ValueError):
            own.budgets(q, x, q.index[-1]+pd.Timedelta(days=5))
        with self.assertRaises(ValueError):
            own.budgets(q.assign(ordered=.24), x, q.index[0])
