from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

from types import SimpleNamespace

import completion as cp
import joint
import market_data
import research
from resilience_inputs import Inputs
from working_orders import Sales
from execution_study import Completing, Tracker


class BoundsTests(TestCase):
    def test_partial_fill_envelope_exhaustive_and_continuous(self):
        from itertools import product
        rng = np.random.default_rng(109)
        x = rng.normal(0., .02, size=(252, 5))
        x[:, 2] += x[:, 0]
        x[:, 4] -= x[:, 0]
        held, buy, sell = np.array([[.11, .05, .13, .18, .07],
                                    [.10, .12, .03, 0., 0.],
                                    [0., 0., 0., .11, .07]])
        rows = cp.envelope(x, held, sell, buy)
        cases = np.vstack([list(product([0., 1.], repeat=5)), rng.uniform(size=(100, 5))])
        prior = np.zeros(4)
        for scale in [0., .4, 1.]:
            upper = cp.upper_risk(rows, scale)
            self.assertTrue((upper >= prior).all())
            for q in cases:
                exact = joint.risk(x@(held+q*(scale*buy-sell)))
                self.assertTrue((exact <= upper+1.e-12).all())
            prior = upper

    def test_joint_windows_cost_and_no_feasible_buy(self):
        x = np.zeros((252, 3))
        x[:, 0] = .02
        x[::2, 0] = -.02
        held = np.array([.2, 0., 0.])
        sell, buy = np.zeros(3), held.copy()
        cap = joint.risk(x@(.75*held))*2
        permitted, floor = cp.fraction([x*.8, x], held, sell, buy, cap, np.zeros(2))
        self.assertLess(floor, 0.)
        self.assertAlmostEqual(permitted, .5, places=6)
        adjusted, _ = cp.fraction([x*.8, x], held, sell, buy, cap, np.array([.001, .01]))
        self.assertLess(adjusted, permitted)
        self.assertTrue((joint.risk(x@(held+adjusted*buy))/(1.-.001-.01*adjusted) <= cap+1.e-12).all())
        blocked, risk = cp.fraction([x, x*.5], held, sell, buy, cap*.5, np.zeros(2))
        self.assertEqual(blocked, 0.)
        self.assertGreater(risk, 0.)
        self.assertEqual(cp.fraction([x], held, sell, buy, cap*3., np.zeros(2))[0], 1.)

    def test_reject_bad_signs_and_impossible_costs(self):
        w = np.ones(4)*.1
        r = np.zeros((252, 4))
        with self.assertRaises(ValueError):
            cp.envelope(r, w, w, w)
        with self.assertRaises(ValueError):
            cp.envelope(r, w, w*2., w*0.)
        with self.assertRaises(ValueError):
            cp.fraction([r], w, w, w*0., w, [.5, .5])
        with self.assertRaises(ValueError):
            cp.upper_risk([], -1.)


class OrderTests(TestCase):
    def setUp(self):
        self.status = np.ones((264, 4), dtype=np.uint8)
        self.adv = np.full((264, 4), 2000, dtype=np.uint16)
        self.inputs = Inputs(self.status, self.adv, {}, pd.DataFrame())
        self.days = pd.bdate_range("2021-01-04", periods=264)
        self.codes = np.array(["600001.SH", "600002.SH", "000001.SZ", "300001.SZ", "518880.SH", "511010.SH"])
        self.mark = np.ones((264, 6))
        self.hold = np.array([.03, .01, 0., 0., .1, .1])
        self.goal = np.array([.01, .02, .02, .02, 0., 0.])
        self.cash = 1.-self.hold.sum()
        self.upper = np.array([1.1]*3+[1.2, 1.1, 1.1])
        self.cfg = dict(research.DEFAULT_CONFIG, capacity_participation=.05)
        self.spec = dict(cost_bps=15, initial_capital=1.e8)
        self.sig = 252
        self.schedule = [SimpleNamespace(index=i) for i in (252, 259)]
        self.series = SimpleNamespace(returns=np.zeros((264, 2)))

    def init(self, account):
        account.start(self.schedule)
        i = self.sig
        account.observe(i, 1.)
        account.set_goal(i, self.hold, self.cash, self.mark[i], self.goal)
        if hasattr(account, "budget"):
            account.budget((i, np.arange(6), np.ones(4)), self.mark[:i+1], self.series)
        account.observe(i+1, 1.)
        if hasattr(account, "settled"):
            account.settled(i+2, np.full(6, .03), np.array([0., .025, 0., 0., 0., 0.]))
        account.observe(i+2, 1.)
        return account

    def prepare(self, q, i=254):
        return q.prepare(i, self.hold, self.cash, self.mark[:i+1], self.spec, self.cfg, self.upper)

    def execute(self, q, order):
        i = order.index+1
        return q.execute(order, i, self.days[i], self.mark[i], self.mark[i-1], np.zeros(6, bool),
                         market_data.auction_bands(self.codes), self.cfg, .0015)

    def test_sell_only_fixed_share_price_and_stale_orders(self):
        q = self.init(Sales(self.inputs))
        self.mark[254:, 0] = 1.5
        q.wealth = self.hold@self.mark[254]+self.cash
        with self.assertRaises(ValueError):
            q.observe(256, 1.)
        order = self.prepare(q)
        self.assertAlmostEqual(order.sell[0], .02)
        self.assertFalse(order.sell[1:].any())
        self.assertFalse(order.funded.units.any())
        self.status[255, 0] = 0
        fill = self.execute(q, order)
        self.assertEqual(fill.sold, 0.)
        q.observe(255, self.hold@self.mark[255]+self.cash)
        self.assertIsNone(self.prepare(q, 255))
        with self.assertRaises(ArithmeticError):
            q.set_goal(255, self.hold, self.cash, self.mark[255], self.goal)

    def test_retries_fully_funded_with_unsold_inventory(self):
        q = self.init(Completing(self.inputs, None, True))
        self.status[254, 2] = 3
        order = self.prepare(q)
        self.assertGreater(order.sell[0], 0.)
        self.assertGreater(order.funded.units[3], 0.)
        self.assertAlmostEqual(order.funded.units[1]*self.upper[1], .005)
        self.assertEqual(order.funded.units[2], 0.)
        self.assertLessEqual(order.funded.reserve, self.cash)
        self.assertLessEqual(self.hold[:-2].sum()+order.funded.reserve, self.goal[:-2].sum()+1.e-10)
        self.status[255, 0] = 0
        self.status[255, 3] = 3
        fill = self.execute(q, order)
        self.assertEqual(fill.sold, 0.)
        self.assertGreater(fill.bought, 0.)
        self.assertAlmostEqual(fill.bought, .005/1.1)
        self.assertAlmostEqual(q.remaining[1], .005-fill.bought)
        self.assertEqual(fill.change[3], 0.)
        self.assertFalse(fill.change[-2:].any())
        self.assertEqual(q.log[0]["age"], 3)

    def test_no_reuse_of_sale_proceeds_or_double_reservation(self):
        self.hold[-1] += self.cash
        self.cash = 0.
        q = self.init(cp.Completion(self.inputs))
        o = self.prepare(q)
        self.assertFalse(o.funded.units.any())
        with self.assertRaises(ArithmeticError):
            self.prepare(q)
        fill = self.execute(q, o)
        self.assertGreater(fill.sold, 0.)
        self.assertEqual(fill.bought, 0.)
        with self.assertRaises(ValueError):
            self.execute(q, o)
        with self.assertRaises(ValueError):
            q.settled(254, np.ones(6), np.ones(6))

    def test_buys_expire_and_new_signal_cancels_sells(self):
        q = self.init(cp.Completion(self.inputs))
        for i in range(255, 258):
            q.observe(i, 1.)
        order = self.prepare(q, 257)
        self.assertFalse(order.funded.units.any())
        self.assertGreater(order.sell[0], 0.)
        self.status[258, 0] = 0
        self.execute(q, order)
        q.observe(258, 1.)
        q.observe(259, 1.)
        q.set_goal(259, self.hold, self.cash, self.mark[259], self.hold.copy())
        self.assertTrue(np.isinf(q.goal).all())
        self.assertIsNone(q.remaining)

    def test_pairing_and_disabled_tracker(self):
        q = self.init(Tracker(self.inputs, None, False))
        self.assertIsNone(self.prepare(q))
        for i in range(255, 258):
            q.observe(i, 1.)
            self.assertIsNone(self.prepare(q, i))
        result = q.paired(self.days).iloc[0]
        self.assertAlmostEqual(result.pending2, .02)
        self.assertAlmostEqual(result.pending2, result.pending5)
        self.assertAlmostEqual(result.buy2, .05)
        self.assertAlmostEqual(result.buy2, result.buy5)

    def test_risk_cut_and_advance_information(self):
        a = self.init(cp.Completion(self.inputs))
        self.mark[::2, 0] = 1.
        self.mark[253, 0] = .9
        a.bound[:] = 0.
        self.assertFalse(self.prepare(a).funded.units.any())
        b = self.init(cp.Completion(self.inputs))
        ticket = self.prepare(b)
        self.mark[255:, :] += 5.
        self.status[255:, :] = 0
        c = self.init(cp.Completion(self.inputs))
        after = self.prepare(c)
        np.testing.assert_array_equal(ticket.funded.units, after.funded.units)
        np.testing.assert_array_equal(ticket.sell, after.sell)
        self.assertGreater(ticket.funded.units.sum(), 0.)

    def test_below_minimum_volume_and_invalid_schedule(self):
        q = Sales(self.inputs)
        with self.assertRaises(ValueError):
            q.start(self.schedule*2)
        self.goal[0] = .029999
        self.init(q)
        self.assertIsNone(self.prepare(q))
