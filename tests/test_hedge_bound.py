from itertools import product
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bridge_hedge as market
import hedge_bound as bound


class BoundTests(TestCase):
    def test_ignores_friction_not_volume_and_settlement(self):
        q = market.Contract("IM2502", 1000., 5., 100., 100., 2)
        x = {q.code: q}
        old = {(q.code, 2): 10000.}
        live = bound.step(old, 3000., x, q, x, "")
        self.assertEqual(live[bound.EMPTY], 9810.)
        self.assertEqual(live[(q.code, 3)], 10110.)
        self.assertNotIn((q.code, 4), live)
        self.assertEqual(bound.step(old, 3000., x, q, x, "2502"), {bound.EMPTY: 10010.})
        closed = bound.step(old, 0., x, q, x, "")
        self.assertEqual(closed, {bound.EMPTY: 9810.})

    def test_cash_carry_is_admissible_and_initial_peak_counts(self):
        days = pd.date_range("2010-02-01", periods=3)
        prices = np.array([.85, .80, .95])
        wealth = pd.DataFrame(dict(guarded=prices, reserve=prices, fixed=prices, relative=prices, stress=prices),
                              index=days)
        blocked = pd.DataFrame(dict(blocked=0.), index=days)
        info = bound.evaluate(wealth, blocked, 100_000_000, ({}, {}, set()))
        self.assertEqual(info["peak"], "initial")
        self.assertTrue(info["drawdown_ruled_out"])
        self.assertAlmostEqual(info["minimum_drawdown"], .2)
        self.assertAlmostEqual(info["maximum_improvement"], 0.)
        self.assertAlmostEqual(info["unavoidable_shortfall"], 5_000_000.)
        self.assertFalse(info["return_ruled_out"])

    def test_zero_drawdown_is_possible(self):
        days = pd.date_range("2010-02-01", periods=3)
        w = pd.DataFrame(1., index=days, columns=["guarded", "reserve", *market.CASES])
        info = bound.evaluate(w, pd.DataFrame(dict(blocked=0.), index=days), 1.e8, ({}, {}, set()))
        self.assertEqual(info["minimum_drawdown"], 0.)
        self.assertFalse(info["drawdown_ruled_out"])

    def test_independent_enumeration_funding_capacity_and_peak(self):
        # 穷举所有目标手数，逐日更新现金。这里不调用 step、interval 或模拟成交代码。
        days = pd.bdate_range("2025-01-01", periods=6)
        path = np.array([1., 1.07, 1.20, 1.08, .84, 1.03])
        full = pd.DataFrame(dict(guarded=path, reserve=path, fixed=path, relative=path, stress=path), index=days)
        capital, code = 60_000., "IM2502"
        rng = np.random.default_rng(8128)
        for _ in range(7):
            fix = rng.integers(960, 1090, size=6)
            quote = fix+rng.integers(-20, 21, size=6)
            cap = rng.integers(0, 4, size=6)
            ceiling = rng.integers(0, 4, size=6)*1000.
            blocked = pd.DataFrame(dict(blocked=ceiling), index=days)
            prices = np.diff(fix, prepend=fix[0])
            tapes = {d: {code: market.Contract(code, fix[j], -prices[j], quote[j]-fix[j], 50., cap[j])}
                     for j, d in enumerate(days)}
            choices = {d: (tapes[d][code], None) for d in days}
            got = bound.evaluate(full, blocked, capital, (tapes, choices, set()))
            optimum = []
            for goals in product(range(4), repeat=5):
                cash, held = [capital*.05], 0
                for j, n in enumerate(goals):
                    if n*fix[j] > min(cash[-1]/1.2, ceiling[j])+.01:
                        break
                    trade = np.sign(n-held)*min(abs(n-held), cap[j], cap[j+1])
                    # 隔夜头寸和新成交分别记损益
                    cash.append(cash[-1]+held*(fix[j]-fix[j+1])+trade*(quote[j+1]-fix[j+1]))
                    held += trade
                else:
                    value = path*capital+np.asarray(cash)-cash[0]
                    optimum.append((value[-1], 1.-value[4]/value[2], value[4]-.775*value[2]))
            self.assertAlmostEqual(got["maximum_end"], max(x[0] for x in optimum))
            self.assertAlmostEqual(got["minimum_drawdown"], min(x[1] for x in optimum))
            self.assertAlmostEqual(got["unavoidable_shortfall"], max(0., -max(x[2] for x in optimum)))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            bound.step({bound.EMPTY: 100.}, -1., {}, None, {}, "")
        with self.assertRaises(ValueError):
            bound.peak_trough(np.array([1., np.nan]))
        with self.assertRaises(ValueError):
            bound.step({("IM2502", 1): 100.}, 0., {}, None, {}, "")
