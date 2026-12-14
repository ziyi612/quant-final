from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import capital_floor as floor
import floor_transfer as transfer
import guard_transfer as guard
import rotation_transfer as kr


class HistoricalAllowance(TestCase):
    def test_stress_matches_fixed_share_compounding(self):
        rng = np.random.default_rng(1783)
        changes = rng.uniform(-.16, .11, (252, 4))
        changes[110, 0] = -1.
        low = np.array([0., .04, .05, .06])
        high = low+.10
        actual = floor.stress(changes, low, high)
        rows = []
        for n in range(1, 6):
            for i in range(253-n):
                loss = 1.-np.prod(1.+changes[i:i+n], axis=0)
                rows.append([low@loss, high@loss])
        self.assertEqual(actual.shape, (1250, 2))
        np.testing.assert_allclose(actual, rows, atol=1.e-14)

    def test_maximal_admissible_scale_and_affine_fees(self):
        rng = np.random.default_rng(2536)
        for i in range(20):
            changes = rng.normal(.001, .055, (252, 5))
            low = np.full(5, .02 if i < 10 else .06)
            high = low+.12
            charges = (.001, .002) if i%2 else (.002, 0.)
            nav = rng.uniform(.86, 1.)
            scale, info = floor.permitted(changes, low, high, nav, 1., charges)
            limit = np.maximum(1.-.85/nav, floor.stress(changes, low, low)[:, 0]+charges[0])
            for z in (0., scale/2., scale, min(1., scale+.00001)):
                weight = low+z*(high-low)
                loss = floor.stress(changes, weight, weight)[:, 0]+np.interp(z, [0., 1.], charges)
                if z <= scale:
                    self.assertTrue(np.all(loss <= limit+1.e-12))
                else:
                    self.assertTrue((loss > limit+1.e-12).any())
            self.assertLessEqual(info["excess"], 1.e-12)

    def test_locked_deficit_forbids_worsening_but_allows_relief(self):
        x = np.zeros((252, 2))
        x[-1] = [-.4, .1]
        low, high = np.array([.6, 0.]), np.array([.6, .3])
        a, report = floor.permitted(x, low, high, 1., 1., (0., 0.))
        self.assertEqual(a, 1.)
        self.assertGreater(report["unavoidable"], report["available"])
        self.assertLess(report["accepted"], report["unavoidable"])
        x[-1, 1] = -.1
        self.assertEqual(floor.permitted(x, low, high, 1., 1., (0., 0.))[0], 0.)

    def test_floor_reached_no_purchases_even_after_quiet_market(self):
        x = np.zeros((252, 1))
        empty = np.zeros(1)
        for nav in (.85, .8):
            self.assertEqual(floor.permitted(x, empty, empty+1., nav, 1., (0., 0.))[0], 0.)
        self.assertEqual(floor.permitted(x, empty, empty+1., .9, 1., (0., 0.))[0], 1.)
        self.assertEqual(floor.stress(x[:, :0], empty[:0], empty[:0]).shape, (1250, 2))

    def test_liquidation_cannot_sell_frozen_shares_or_etfs(self):
        x = np.zeros((252, 4))
        x[-2] = -.30
        w = np.array([.3, .4, .2, .1])
        cap = np.array([.2, .0, .0, .0])
        rate = np.full(4, .0015)
        sell, report = floor.liquidation(x, w, cap, rate, 1., 1.)
        np.testing.assert_array_equal(sell, cap)
        self.assertGreater(report["accepted"], .15)
        cap[:2] = 1.
        sell, report = floor.liquidation(x, w, cap, rate, 1., 1.)
        self.assertTrue(np.all(sell <= w))
        np.testing.assert_array_equal(sell[2:], [0., 0.])
        self.assertAlmostEqual(.30*(w-sell).sum()+sell@rate, .15)
        self.assertAlmostEqual(report["accepted"], .15)

    def test_peak_and_order_timing(self):
        inputs = SimpleNamespace(status=np.ones((256, 2)), capacity=np.ones((256, 2)))
        obj = floor.Monitor(inputs, (), True)
        obj.observe(253, .98)
        self.assertEqual(obj.high, 1.)
        obj.observe(254, 1.15)
        obj.observe(255, .91)
        self.assertEqual(obj.high, 1.15)
        with self.assertRaises(ValueError):
            obj.observe(257, 1.)
        obj.signal = 254
        with self.assertRaises(ArithmeticError):
            obj.prepare(255, np.ones(4), 0., np.ones((256, 4)), {}, {}, None)

    def test_invalid_inputs(self):
        x = np.zeros((252, 1))
        lo, hi = np.zeros(1), np.ones(1)
        for changes in (x[1:], x-1.1, x+np.nan):
            with self.assertRaises(ValueError):
                floor.stress(changes, lo, hi)
        with self.assertRaises(ValueError):
            floor.stress(x, hi, lo)
        for nav, high, fee in ((1., .98, (0., 0.)), (0., 1., (0., 0.)), (1., 1., (0., -.1))):
            with self.assertRaises(ValueError):
                floor.permitted(x, lo, hi, nav, high, fee)
        with self.assertRaises(ValueError):
            floor.liquidation(x, hi, -hi, lo, 1., 1.)


class CrossMarketFloor(TestCase):
    def setUp(self):
        n, count = 270, 104
        self.ids = np.arange(count)
        self.x = np.zeros((n, count))
        self.x[100] = -.14
        self.x[255:257] = -.09
        self.market = SimpleNamespace(days=pd.bdate_range("2016-01-04", periods=n), codes=self.ids,
                                      available=np.ones_like(self.x, bool), lost=np.zeros_like(self.x, bool),
                                      data=np.full((4, n, count), 1.e10), change=self.x)
        self.samples = [kr.CrossSection(t, self.ids, np.zeros(count, bool), np.ones(count)*.03,
                                        np.full(count, 1.e7), {"rotation": self.ids*1.}, 0.)
                        for t in (252, 262)]

    def account(self, method):
        return transfer.analyze(self.market, "STK", self.samples, 15, "loss", method)

    def test_unchanged_foreign_reference(self):
        before = kr.account(self.market, self.samples, "rotation", 15, "loss",
                            controller=guard.Rebalance(15, True))
        pd.testing.assert_frame_equal(self.account("guarded"), before, check_exact=True)

    def test_future_prices_and_capacity_do_not_affect_prefix(self):
        a = self.account("daily")
        self.assertGreater(a.sold.sum(), 0.)
        self.x[259:] = .03
        self.market.data[3, 259:] = 0.
        b = self.account("daily")
        early = self.market.days[259]
        pd.testing.assert_frame_equal(a[a.index < early], b[b.index < early], check_exact=True)

    def test_suspended_names_cannot_fund_a_sale(self):
        self.market.available[256:262] = False
        d = self.account("daily")
        self.assertEqual(d.sold.loc[self.market.days[256:262]].sum(), 0.)
        self.assertTrue((d.cash >= -1.e-12).all())
        self.assertLessEqual(d.max_participation.max(), .05+1.e-12)

    def test_missing_activity_or_early_signal(self):
        policy = transfer.Policy(15, "daily")
        policy.observe(260, .80)
        held = np.full(104, .8/104)
        amount = self.market.data[3, 241:261]
        amount[-1, :] = np.nan
        self.assertIsNone(policy.sale(260, self.x[9:261], amount, held, .3))
        with self.assertRaises(ArithmeticError):
            policy.sale(259, self.x[8:260], amount, held, .3)
        with self.assertRaises(ValueError):
            policy.observe(262, 1.)
