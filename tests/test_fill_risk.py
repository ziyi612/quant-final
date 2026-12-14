"""检验部分成交的风险界、两次下单、跨库换基及成交后估值。"""
import sys
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import fill_risk as fr
from settlement import reserve_buy


class PartialFillTests(unittest.TestCase):
    def test_enumerate_all_buy_subsets_in_two_windows(self):
        rng = np.random.default_rng(3029)
        for _ in range(40):
            n = int(rng.integers(2, 8))
            prices = (1+rng.normal(0, .024, (23, n))).cumprod(axis=0)
            windows = (7, 22)
            x = fr.centered_returns(prices, windows)
            base, keep, buys = rng.uniform(0, .12, (3, n))
            base *= .25
            fee, slope = .002, rng.uniform(-.002, .003)
            gross, budget = rng.uniform(.3, .9), rng.uniform(.02, .15)
            a, valid, bound, weight = fr.fill_limit(x, base, keep, buys, gross, budget, fee, slope)
            corners = np.array(list(product((0., 1.), repeat=n)))

            def brute(s):
                portfolios = (base+s*(keep+corners*buys))/(1-fee-s*slope)
                ret = (prices[1:]/prices[:-1]-1) @ portfolios.T
                robust, actual = [], []
                for w in windows:
                    z = ret[-w:]-ret[-w:].mean(axis=0)
                    robust.append(np.sqrt((z**2).max(axis=1).sum()*fr.ANNUAL/(w-1)))
                    actual.append(ret[-w:].std(axis=0, ddof=1).max()*np.sqrt(fr.ANNUAL))
                self.assertLessEqual(max(actual), max(robust)+1e-12)
                return max(robust), portfolios.sum(axis=1).max()

            np.testing.assert_allclose(brute(a), [bound, weight], atol=1e-12, rtol=0)
            if valid:
                self.assertLessEqual(bound, budget+1e-10)
                self.assertLessEqual(weight, gross+1e-10)
                if a < 1:
                    q, w = brute(min(a+1e-8, 1.))
                    self.assertTrue(q > budget or w > gross)
            else:
                self.assertEqual(a, 0.)
                self.assertTrue(bound > budget or weight > gross)

    def test_known_hedge_differs_from_unfilled_buy(self):
        rows = (np.array([[.4, -.4], [-.4, .4]]),)
        floor, other, zero = np.array([.5, 0.]), np.array([0., .5]), np.zeros(2)
        self.assertEqual(fr.fill_limit(rows, floor, other, zero, 1., .1)[:2], (1., True))
        self.assertEqual(fr.fill_limit(rows, floor, zero, other, 1., .1)[:2], (0., False))

    def test_gross_limit_accounts_for_maximum_fee(self):
        z = np.zeros(1)
        a, ok, bound, weight = fr.fill_limit((z[None],), z+.2, z, z+.7, .6, .18, .001, .005)
        self.assertTrue(ok)
        self.assertAlmostEqual(a, (.6*.999-.2)/(.7+.6*.005))
        self.assertAlmostEqual(weight, .6)
        self.assertEqual(bound, 0.)

    def test_rejects_invalid_data_and_future_input(self):
        z = np.zeros(1)
        for v in (-.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                fr.fill_limit((z[None],), z, z+v, z, 1., .18)
        with self.assertRaises(ValueError):
            fr.centered_returns(np.ones((252, 1)))
        with self.assertRaises(ValueError):
            fr.centered_returns(np.zeros((253, 1)))
        with self.assertRaisesRegex(ValueError, "signal"):
            fr.Interval(0.)(SimpleNamespace(index=252), np.ones((254, 1)), z, 1., z, z, z+1)

    def test_blocked_sale_reduces_next_order_and_protects_cash(self):
        fee, cash = .0005, .55
        signal = SimpleNamespace(index=252, date=pd.Timestamp("2019-01-31"))
        history, qty, target = np.ones((253, 2)), np.array([0., .45]), np.array([.6, 0.])
        rule = fr.Interval(fee)
        proposed = rule(signal, history, qty, cash, target, np.ones(2), np.ones(2))
        self.assertLess(proposed.sum(), .6)
        order = reserve_buy(np.array([.4, 0.]), np.ones(2), cash, np.ones(2), fee)
        adjusted = rule.after_close(qty, history[-1], cash, order, fee)
        expected = (.6-.45)/(1+.6*fee)
        self.assertAlmostEqual(adjusted.units.sum(), expected)
        self.assertAlmostEqual(adjusted.reserve, expected*(1+fee))
        self.assertAlmostEqual(order.units.sum(), .4)
        with self.assertRaisesRegex(ValueError, "Unfunded"):
            rule.after_close(qty, history[-1], cash, replace(order, reserve=.7), fee)

    def test_mandatory_floor_does_not_create_buy_power(self):
        signal = SimpleNamespace(index=252, date=pd.Timestamp("2019-01-31"))
        rule = fr.Interval(.0005)
        result = rule(signal, np.ones((253, 2)), np.array([.9, 0.]), .1,
                      np.array([0., .4]), np.array([.11, .6]), np.full(2, 1.1))
        np.testing.assert_allclose(result, [.8, 0.])
        self.assertEqual(rule.log[0]["feasible"], 0)

    def test_risk_history_only_repairs_held_prefix_without_using_future(self):
        dates = pd.bdate_range("2014-01-01", periods=254)
        old = SimpleNamespace(dates=dates[:253], codes=np.array(["b", "a"]),
                              marks=np.tile(np.arange(1., 254.)[:, None], (1, 2)))
        quotes = np.ones((254, 2))*6.
        quotes[:2] = 0.
        quotes[-1] = 1200.
        new = SimpleNamespace(dates=dates, codes=np.array(["a", "c"]), marks=quotes)
        qty = np.array([.2, 0.])
        prices, symbols, gaps = fr.bridge_risk(old, new, 252, qty)
        self.assertEqual((symbols, gaps), (1, 2))
        np.testing.assert_array_equal(prices[:3, 0], [2., 4., 6.])
        np.testing.assert_array_equal(prices[:, 1], quotes[:, 1])
        np.testing.assert_array_equal(quotes[:2], 0.)
        np.testing.assert_array_equal(prices[2:], quotes[2:])
        with self.assertRaisesRegex(ValueError, "Missing security"):
            fr.bridge_risk(old, new, 252, qty[::-1])
        quotes[100, 0] = 0.
        with self.assertRaisesRegex(ValueError, "leading"):
            fr.bridge_risk(old, new, 252, qty)
        with self.assertRaisesRegex(ValueError, "overlap"):
            fr.bridge_risk(old, new, 253, qty)

    def test_final_trade_marks_actual_shares_in_original_windows(self):
        rng = np.random.default_rng(9)
        rows = rng.normal(0., .01, size=(252, 2))
        marks = np.vstack([np.ones(2), (1+rows).cumprod(axis=0), [1., 1.], [.9, 1.1]])
        b = SimpleNamespace(dates=pd.bdate_range("2019-01-01", periods=255), marks=marks)
        ss = [SimpleNamespace(index=252, execute_index=253)]
        qty = np.array([.3, .5])
        d = pd.DataFrame({"date": b.dates[-2:], "nav": [1., 1.2]})
        vol, stock = fr.post_fill(b, ss, fr.AfterFills(ss), (qty, .38), d, marks)
        weights = qty*marks[-1]/1.2
        expected = max((rows[-n:] @ weights).std(ddof=1) for n in (63, 252))*np.sqrt(fr.ANNUAL)
        self.assertAlmostEqual(vol[0], expected)
        self.assertAlmostEqual(stock[0], weights.sum())


if __name__ == "__main__":
    unittest.main()
