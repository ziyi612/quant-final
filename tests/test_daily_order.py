"""逐日风险委托的资金、容量、交易状态与时间顺序。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from daily_order import Dealer
import market_data
import research
from resilience_inputs import Inputs


class DailyOrderTests(TestCase):
    def setUp(self):
        self.flags = np.ones((66, 6), dtype=np.uint8)
        self.capacity = np.full((66, 6), 200, dtype=np.uint16)
        self.data = Inputs(self.flags, self.capacity, {}, pd.DataFrame())
        self.prices = np.ones((66, 8))
        self.prices[:63:2] = .98
        self.units = np.r_[np.full(6, .01), .15, .10]
        self.cfg = dict(research.DEFAULT_CONFIG, capacity_participation=.025)
        self.spec = dict(cost_bps=50, initial_capital=1e8, impact_coefficient=1.)
        self.codes = np.array(["600001.SH"]*5+["300001.SZ", "518880.SH", "511010.SH"])
        self.upper = np.r_[np.full(5, 1.1), 1.2, 1.1, 1.1]
        self.ended = np.zeros(8, dtype=bool)
        self.date = pd.Timestamp("2022-01-05")
        self.d = Dealer(self.data)

    def submit(self, scale, dealer=None):
        goal = self.units.copy()
        goal[:-2] *= scale
        return (dealer or self.d).prepare(63, self.units, .69, self.prices[:64], self.spec,
                                          self.cfg, self.upper, goal)

    def fill(self, order, dealer=None, i=64, fee=.005):
        return (dealer or self.d).execute(order, i, self.date, self.prices[i], self.prices[i-1],
                                          self.ended, market_data.auction_bands(self.codes), self.cfg, fee)

    def test_sale_limits_impact_and_funds_untouched(self):
        self.capacity[63, 0] = 0
        order = self.submit(0.)
        np.testing.assert_allclose(order.order.limits, [0., .005, .005, .005, .005, .005, 0., 0.])
        self.flags[64, 1:4] = [0, 3, 3]
        self.prices[64, 2:6] = [.95, .96, .90, .90]
        self.prices[64, -2:] = [.85, 1.21]
        fill = self.fill(order)
        np.testing.assert_allclose(fill.change, [0., 0., 0., -.005/1.1, 0., -.005/1.2, 0., 0.])
        proceeds = .005*np.array([.96/1.1, .90/1.2])
        self.assertAlmostEqual(fill.sold, proceeds.sum())
        self.assertEqual(fill.bought, 0.)
        p = self.prices[:64, 3]
        sd = np.std(p[1:]/p[:-1]-1, ddof=1)
        self.assertAlmostEqual(fill.sell_impact, sd*(proceeds @ np.sqrt(proceeds/.2)))
        self.assertAlmostEqual(self.d.log[0]["max_participation"], proceeds.max()/.2)
        self.assertAlmostEqual(self.d.log[0]["turnover"], fill.sold/2)
        self.assertEqual(self.d.log[0]["fills"], 2)

    def test_submission_independent_of_next_day(self):
        self.flags[63, 0] = 3
        order = self.submit(2.)
        self.flags[64, :3] = [1, 3, 0]
        self.capacity[64] = 0
        self.prices[64, 3] = 1.10
        self.ended[4] = True
        self.prices[64, 5] = 1.15
        repeat = self.submit(2., Dealer(self.data))
        np.testing.assert_array_equal(order.funded.units, repeat.funded.units)
        self.assertEqual(order.funded.reserve, repeat.funded.reserve)
        fill = self.fill(order)
        np.testing.assert_allclose(fill.change, [0., 0., 0., 0., 0., .005/1.2, 0., 0.])
        self.assertGreater(fill.buy_impact, 0.)
        self.assertLessEqual(fill.bought*1.005+fill.buy_impact, fill.reserved)
        self.assertEqual(fill.sold, 0.)

    def test_cash_earmarked_before_trading(self):
        self.units[-1] += .68
        goal = self.units.copy()
        goal[:6] += .01/6
        order = self.d.prepare(63, self.units, .01, self.prices[:64], self.spec, self.cfg, self.upper, goal)
        self.assertAlmostEqual(order.funded.reserve, .01)
        self.assertAlmostEqual(order.current, .06)
        self.assertAlmostEqual(order.target, .07)
        self.prices[64, :6] = 1.09
        fill = self.fill(order)
        self.assertLessEqual(fill.bought*1.005+fill.buy_impact, .01+1e-12)
        self.assertEqual(fill.sold, 0.)
        np.testing.assert_array_equal(fill.change[-2:], 0.)

    def test_restriction_can_only_cancel_including_entire_order(self):
        def mask(day, side, possible):
            self.assertEqual(day, self.date)
            self.assertEqual(possible.shape, self.units.shape)
            possible[:] = side == "sell"
            return possible
        a, b = Dealer(self.data, mask), Dealer(self.data, mask)
        fill = self.fill(self.submit(2., a), a)
        self.assertEqual(fill.bought, 0.)
        self.assertGreater(fill.reserved, 0.)
        self.assertEqual(a.log[-1]["fills"], 0)
        self.flags[64, 0] = 0
        sell = self.fill(self.submit(.5, b), b)
        self.assertEqual(sell.change[0], 0.)
        self.assertGreater(sell.sold, 0.)

    def test_no_cross_trades_or_fund_changes(self):
        for offsets in ([.001, -.001, 0.], [0., 0., .001]):
            goal = self.units.copy()
            goal[[0, 1, -2]] += offsets
            with self.assertRaises(ValueError):
                self.d.prepare(63, self.units, .69, self.prices[:64], self.spec, self.cfg, self.upper, goal)
        with self.assertRaises(ValueError):
            self.d.prepare(63, self.units, .69, self.prices[:65], self.spec, self.cfg, self.upper, self.units)

    def test_consecutive_days_with_partial_sale(self):
        first = self.fill(self.submit(0.))
        units = self.units+first.change
        cash = .69+first.sold*.995-first.sell_impact
        goal = units/(units.sum()+cash)
        goal[:6] = 0.
        next_order = self.d.prepare(64, units, cash, self.prices[:65], self.spec, self.cfg, self.upper, goal)
        self.date += pd.Timedelta(days=1)
        following = self.fill(next_order, i=65)
        self.assertGreater(following.sold, 0.)
        self.assertEqual(len(self.d.log), 2)
        self.assertTrue((units+following.change >= 0).all())

    def test_only_once_on_correct_day_and_account(self):
        self.spec.pop("impact_coefficient")
        order = self.submit(.5)
        for day in (63, 65):
            with self.assertRaises(ValueError):
                self.fill(order, i=day)
        with self.assertRaises(ValueError):
            self.submit(.5)
        with self.assertRaises(ValueError):
            self.fill(order, Dealer(self.data))
        with self.assertRaises(ValueError):
            self.fill(order, fee=0.)
        self.assertEqual(self.fill(order).sell_impact, 0.)
        with self.assertRaises(ValueError):
            self.fill(order)
        with self.assertRaises(ValueError):
            self.submit(.5)
