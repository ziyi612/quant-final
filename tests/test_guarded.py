"""成交前的风险余量、资金上限和历史信息隔离。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import guarded
import joint
import net_study
import resilience_study
from settlement import ReservedBuy


class GuardTests(TestCase):
    def test_parallel_risk_values(self):
        rng = np.random.default_rng(72)
        p = rng.normal(0., .014, size=(99, 252))
        np.testing.assert_allclose(guarded.risks(p), np.array([joint.risk(q) for q in p]), atol=1e-14)
        p[1, 3] = np.nan
        with self.assertRaises(ValueError):
            guarded.risks(p)

    def test_two_days_covers_all_first_day_fills(self):
        rng = np.random.default_rng(203)
        shocks = rng.uniform(-.1, .1, (252, 8))
        held = np.arange(8)/56
        locked = held*.3
        aim = locked[::-1]+locked
        growth, nav = guarded.two_days(shocks, held, locked, aim, .002)
        np.testing.assert_allclose(growth, (1.+shocks[:-1])*(1.+shocks[1:]))
        for _ in range(25):
            positions = rng.uniform(locked, np.maximum(held, aim), (251, len(held)))
            pnl = ((1.+shocks[:-1])*shocks[1:]*positions).sum(1)
            self.assertTrue((nav <= 1.+shocks[:-1]@held+pnl-.002+1e-12).all())

    def test_interpolation_limits_full_portfolio_in_at_least_95_percent_of_shocks(self):
        rng = np.random.default_rng(20)
        r = rng.normal(0., .01, size=(252, 18))
        aim = np.full(18, .05)
        floor = .2*aim
        ref = joint.risk(r@(.7*aim))
        movement = 1.+r
        nav = 1.+r@(.4*aim)-.001
        fraction, bad = guarded.fraction(r, floor, aim, movement, nav, ref)
        self.assertEqual(bad, 0)
        self.assertTrue(0. < fraction < 1.)
        candidate = floor+fraction*(aim-floor)
        risks = np.stack([joint.risk(r@(candidate*m/n)) for m, n in zip(movement, nav, strict=True)])
        self.assertLessEqual(int((risks > ref+1e-10).any(1).sum()), 12)

    def test_unsold_inventory_above_limit_blocks_more_risk(self):
        r = np.tile([-.02, .01], 126)[:, None]
        held, aim = np.array([.6]), np.array([.8])
        nav = np.ones(1)
        cap = joint.risk(r@np.array([.4]))
        f, bad = guarded.fraction(r, held, aim, np.ones((1, 1)), nav, cap)
        self.assertEqual((f, bad), (0., 1))
        hedge = np.column_stack((r, -r))
        f, _ = guarded.fraction(hedge, np.array([.6, 0.]), np.array([.6, .15]),
                                np.ones((1, 2)), nav, cap)
        self.assertEqual(f, 1.)

    def test_bad_shapes_and_underwater_shocks(self):
        x = np.zeros((252, 2))
        a = np.zeros(2)
        b = np.ones(2)/4
        g = np.ones((251, 2))
        limit = np.ones(4)
        self.assertEqual(guarded.fraction(x, a, b, g, -np.ones(251), limit), (0., 251))
        for z in (np.ones(252), np.full(251, np.nan)):
            with self.assertRaises(ValueError):
                guarded.fraction(x, a, b, g, z, limit)
        with self.assertRaises(ValueError):
            guarded.fraction(x, b, a, g, np.ones(251), limit)

    def test_cash_reserve_reduced_in_proportion(self):
        original = ReservedBuy(np.array([2., 3.]), np.array([3., 1.]), 10., 9.1)
        q = guarded.reduce_order(original, .3)
        self.assertEqual(original.reserve, 9.1)
        self.assertAlmostEqual(q.reserve, 2.73)
        self.assertEqual(q.cash_available, original.cash_available)
        np.testing.assert_allclose(q.units, [.6, .9])
        self.assertIs(q.ceiling, original.ceiling)
        with self.assertRaises(ValueError):
            guarded.reduce_order(original, 1.1)

    def test_two_reservations_use_only_known_marks(self):
        n = 100
        days = pd.bdate_range("2010-01-01", periods=255)
        signal = SimpleNamespace(index=252, date=days[252], eligible=np.r_[np.ones(n, bool), False, False],
                                 volatility=np.full(n+2, .02))
        table = pd.DataFrame(dict(signal_date=[days[252]], dispersion=[.012]))
        forecasts = {252: SimpleNamespace(scores={"net": np.zeros(n+2)})}
        s = SimpleNamespace(returns=np.zeros((len(days), 2)), dates=days, traded=np.ones((len(days), 2), bool))
        price = np.ones((len(days), n+2))
        price[:252:2, :n] = .98
        units, limits = np.zeros(n+2), np.ones(n+2)
        goal = np.r_[np.full(n, .005), 0., 0.]

        def reserve():
            c = guarded.Guard(s, forecasts, table, 1e8, 15, True, False)
            c.append(units)
            w = c(signal, price[:253], units, 1., goal, limits, np.ones(n+2))
            self.assertLessEqual(w.sum(), 1.)
            common = dict(mark=price[252], volatility=signal.volatility)
            first = c.reserve(w, price[252], 1., limits, .0015, None, second=False, **common)
            # 第一次买单全部失败，现金与持仓未动，第二次允许再试。
            order = c.reserve(w, price[252], 1., limits, .0015, None, second=True, **common)
            second = c.after_close(units, price[252], 1., order, .0015)
            self.assertIsNone(c.pending)
            self.assertTrue((second.units <= order.units+1e-12).all())
            self.assertTrue((first.units <= w+1e-12).all())
            self.assertLessEqual(second.reserve, order.reserve)
            return np.r_[w, first.units, second.units, second.reserve]

        a = reserve()
        price[253:] = np.nan
        s.returns[253:] = np.nan
        np.testing.assert_array_equal(a, reserve())

    def test_guarded_has_all_prior_test_windows(self):
        for key in net_study.ORDER[1:]:
            self.assertEqual(list(resilience_study.scenarios(key, trial="guarded")),
                             list(resilience_study.scenarios(key, trial="joint")))
