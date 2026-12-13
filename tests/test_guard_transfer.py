"""检验异地账户只改变委托和成交风险环节。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import guard_transfer as gt
import rotation_transfer as kr


def toy():
    days = pd.bdate_range("2010-01-01", periods=275)
    n = 110
    change = np.random.default_rng(36).normal(0., .012, (len(days), n))
    market = SimpleNamespace(days=days, codes=np.arange(n), change=change, available=np.ones_like(change, bool),
                             lost=np.zeros_like(change, bool))
    period = []
    for i in (251, 270):
        adv = np.full(n, 1.e7)
        score = {"rotation": np.linspace(-1, 1, n)}
        period.append(kr.CrossSection(i, np.arange(n), np.ones(n), np.full(n, .012), adv, score, 1.))
    return market, period


class TransferGuardTests(TestCase):
    def test_measure_only_is_identical_to_original_execution(self):
        m, s = toy()
        for band in (.15, .30):
            controller = gt.Rebalance(15, False)
            ref = kr.account(m, s, "rotation", 15, "loss", band=band)
            actual = kr.account(m, s, "rotation", 15, "loss", band=band, controller=controller)
            pd.testing.assert_frame_equal(ref, actual, check_exact=True)
            self.assertEqual(len(controller.records), 2)
            self.assertIsNone(controller.pending)

    def test_old_and_new_limits_differ(self):
        m, s = toy()
        m.change[252:254] = .15
        a = kr.account(m, s, "rotation", 15, "loss", band=.15)
        b = kr.account(m, s, "rotation", 15, "loss", band=.30)
        self.assertEqual(a.bought.iloc[:2].sum(), 0.)
        self.assertGreater(b.bought.iloc[:2].sum(), 0.)
        with self.assertRaises(ValueError):
            kr.account(m, s, "rotation", 15, "loss", band=.20)

    def test_later_prices_cannot_change_completed_book(self):
        m, s = toy()
        def replay():
            controller = gt.Rebalance(50, True)
            d = kr.account(m, s, "rotation", 50, "loss", controller=controller, band=.15)
            self.assertGreaterEqual(d.cash.min(), -1e-12)
            self.assertLessEqual(d.max_participation.max(), .05+1e-12)
            return d, controller.records

        a, events = replay()
        m.change[254:] = -.05
        b, later = replay()
        pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2], check_exact=True)
        self.assertEqual(events[0], later[0])
        self.assertNotEqual(a.nav.iloc[-1], b.nav.iloc[-1])

    def test_guard_cannot_raise_order_or_create_holding(self):
        m, s = toy()
        ctrl = gt.Rebalance(15, True)
        n = len(m.codes)
        amounts, target = np.zeros(n), np.zeros(n)
        target[:50] = .015
        aim = ctrl.target(251, m.change[:252], amounts, 1., target, np.full(n, .02), np.full(n, 1.15))
        self.assertTrue(np.all((aim >= 0.) & (aim <= target)))
        with self.assertRaises(ArithmeticError):
            ctrl.measure(252, amounts, 1.)
        amounts[-1] = .3
        with self.assertRaises(ArithmeticError):
            ctrl.measure(253, amounts, .7)
