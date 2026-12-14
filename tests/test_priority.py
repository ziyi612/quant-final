"""合成交易测试。验证两轮买入的优先级、事前资金和可卖额度。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import priority
import research
from settlement import Impact, match_buy, replay


class PriorityTests(TestCase):
    def test_partial_cash_and_fees(self):
        want = np.array([2., 1., 2., 3.])
        ceiling = np.array([10., 20., 10., 10.])
        limits = np.array([15., 80., 20., 30.])
        originals = [a.copy() for a in (want, ceiling, limits)]
        for cash, expected in [(0., [0., 0., 0., 0.]), (17.675, [.75, .5, 0., 0.]),
                               (60.60, [1.5, 1., 1., 1.5]), (90., [1.5, 1., 2., 3.])]:
            order = priority.split_buy(want, ceiling, cash, limits, .01, None)
            np.testing.assert_allclose(order.units, expected, atol=1e-13)
            self.assertAlmostEqual(order.reserve, min(cash, 85*1.01))
            self.assertEqual(order.cash_available, cash)
        for v, v0 in zip((want, ceiling, limits), originals):
            np.testing.assert_array_equal(v, v0)
        for n in (0, len(want)):
            with self.assertRaises(ValueError):
                priority.split_buy(want, ceiling, 1., limits, .01, None, n)

    def test_impact_ceiling_and_no_recycling(self):
        limits = np.array([12., 40., 20.])
        impact = Impact.build(np.array([.05, .10, .04]), limits, .04, 2.)
        fee = .005
        cash = 12*1.025+7*1.045
        order = priority.split_buy(np.array([2., 1., 0.]), np.full(3, 10.), cash, limits, fee, impact)
        np.testing.assert_allclose(order.units, [1.2, .7, 0.])
        self.assertAlmostEqual(order.reserve, cash)
        for price, expected in [(10., [1.2, .7, 0.]), (10.001, [0., .7, 0.])]:
            qty, amount = match_buy(order, np.array([price, 10., 8.]), np.ones(3, bool), fee)
            np.testing.assert_allclose(qty, expected)
            self.assertLessEqual(amount.sum()*(1+fee)+impact.charge(amount), order.reserve+1e-12)

    def test_order_sequence_and_price_cap(self):
        bids = priority.Bids(with_funds=False)
        mark = np.array([1., 2., 3., 4.])
        upper = mark*1.1
        vol = np.array([.04, np.nan, .5, 0.])
        args = (np.ones(4), upper, 100., np.full(4, 50.), 0., None)
        with self.assertRaises(ValueError):
            bids(*args, mark=mark, volatility=vol, second=True)
        with self.assertRaises(ValueError):
            bids(*args, mark=mark*2, volatility=vol, second=False)
        first = bids(*args, mark=mark, volatility=vol, second=False)
        np.testing.assert_allclose(first.ceiling, [1.02, 2.2, 3.3, 4.])
        with self.assertRaises(ValueError):
            bids(*args, mark=mark, volatility=vol, second=False)
        with self.assertRaises(ValueError):
            bids.audit(pd.DataFrame({"date": [1]}))
        bids(*args, mark=mark, volatility=vol, second=True)
        self.assertEqual(bids.audit(pd.DataFrame({"date": [1]})).second_lower_quotes.iat[0], 2)
        np.testing.assert_array_equal(upper, mark*1.1)
        np.testing.assert_array_equal(vol, [.04, np.nan, .5, 0.])

    def test_exit_cap_limits_total_position(self):
        strength = {2: (np.ones(2), np.ones(2))}
        plan = priority.ExitCap(strength, "static")
        s = SimpleNamespace(index=2, date=pd.Timestamp("2024-04-30"))
        units = np.array([1., 0., .12, .04])
        target = np.array([.6, 0., 0., 0.])
        # 净值为 2。黄金原占 6%，单轮只能卖 3%，国债原占 2%，最多可卖 5%。
        limits = np.array([1., 1., .066, .11])
        weights = plan(s, np.ones((3, 4)), units, .84, target, limits, np.full(4, 1.1))
        np.testing.assert_allclose(weights, [.6, 0., .03, .05])
        self.assertAlmostEqual(plan.audit[0]["reduced_target"], .12)
        np.testing.assert_array_equal(units, [1., 0., .12, .04])
        np.testing.assert_array_equal(target, [.6, 0., 0., 0.])
        np.testing.assert_array_equal(limits, [1., 1., .066, .11])
        with self.assertRaises(ValueError):
            plan(s, np.ones((4, 4)), units, .84, target, limits, np.full(4, 1.1))


class ReplayPriorityTests(TestCase):
    def run_case(self, bids, *, first_price=1., relative=1., kappa=0.):
        dates = pd.bdate_range("2024-04-08", periods=3)
        marks = np.ones((3, 4))
        marks[1, 0] = first_price
        frames = {name: pd.DataFrame(x, index=dates) for name, x in
                  dict(close=marks, vol=np.ones_like(marks), adj_factor=np.ones_like(marks),
                       is_st=np.zeros_like(marks)).items()}
        b = SimpleNamespace(codes=np.array(["600001.SH", "600002.SH", "518880.SH", "511010.SH"]),
                            dates=dates, marks=marks, frames=frames, out=np.full(4, np.datetime64("NaT", "D")))
        s = research.Signal(0, dates[0], 1, np.array([True, False, False, False]), np.ones((4, 4)),
                            np.array([10., 20., 4., 4.]), np.ones((4, 4)), np.array([.04, .02, .03, .02]))
        spec = dict(model=None, weights=np.ones(4), holdings=1, buffer=1., allocation="equal",
                    risk_budget="confirmed", confirmed_exposure={0: .7}, cost_bps=5,
                    initial_capital=1000., impact_coefficient=kappa)
        cfg = dict(research.DEFAULT_CONFIG, backtest_start=str(dates[1].date()),
                   backtest_end=str(dates[2].date()), capacity_participation=.05)
        prices = {dates[2]: (np.array([relative, 1., 1., 1.]), None)}
        prior = np.array([0., .7, 0., 0.])
        target = priority.ExitCap({0: (np.ones(2), np.ones(2))}, "static")
        result = replay(b, [s], {}, spec, cfg, prices, "next_open", (prior, .3),
                        target_rule=target, buy_policy=bids)
        np.testing.assert_array_equal(prior, [0., .7, 0., 0.])
        return result

    def test_two_rounds_share_one_cap(self):
        bids = priority.Bids()
        d, t, (qty, cash) = self.run_case(bids, kappa=1.)
        a = bids.audit(t).iloc[0]
        # 首单不使用旧仓卖出所得。补单按第一轮实际成交后的剩余金额和上界计算。
        first = .3/(1.02*(1.0005+.04*np.sqrt(.05)))
        second = (.5-first)/1.02
        self.assertAlmostEqual(a.first_buys, first)
        self.assertAlmostEqual(a.first_sales, .7)
        self.assertAlmostEqual(a.first_buy_reserve, .3)
        self.assertAlmostEqual(a.first_fund_order, 0.)
        self.assertAlmostEqual(a.second_stock_order, second)
        self.assertAlmostEqual(a.second_fund_order, .2)
        np.testing.assert_allclose(qty, [first+second, 0., .1, .1])
        self.assertLessEqual(a.max_participation, .05)
        self.assertTrue((d.reserved <= d.cash_before+1e-12).all())
        self.assertTrue((d.bought*1.0005+d.buy_impact <= d.reserved+1e-12).all())
        np.testing.assert_allclose(d.trading_cost, (d.bought+d.sold)*.0005+d.buy_impact+d.sell_impact,
                                   rtol=0., atol=1e-12)
        self.assertAlmostEqual(cash, .3+.7-d.bought.sum()-d.trading_cost.sum())

    def test_rejected_buy_repriced_after_close(self):
        bids = priority.Bids()
        d, t, (qty, _) = self.run_case(bids, first_price=1.03, relative=1.021)
        self.assertAlmostEqual(t.first_buys.iat[0], 0.)
        self.assertAlmostEqual(qty[0], 0.)
        self.assertAlmostEqual(t.second_buys.iat[0], .2)
        _, _, (other, _) = self.run_case(priority.Bids(), first_price=1.03, relative=1.)
        self.assertAlmostEqual(other[0], .5/(1.03*1.02))

    def test_disable_both_matches_old_replay(self):
        old, events, (units, cash) = self.run_case(None)
        new, orders, (actual, left) = self.run_case(priority.Bids(priority=False, narrow=False))
        pd.testing.assert_frame_equal(old, new, check_exact=True)
        pd.testing.assert_frame_equal(events, orders, check_exact=True)
        np.testing.assert_array_equal(actual, units)
        self.assertEqual(cash, left)
