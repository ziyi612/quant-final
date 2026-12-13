"""独立评分、资金分配、仓位与跨市场复验的合成测试。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import fourth
import resilience
import resilience_inputs as inputs
import rotation
import rotation_transfer as kr


class RotationTests(TestCase):
    def test_rank_encoding_is_lossless_for_scores(self):
        x = np.array([[4., 4., 7., 10., np.nan], [0., 0., 1., np.nan, 2.],
                      [np.nan, np.nan, np.nan, np.nan, np.nan]])
        code = inputs.encode(x)
        np.testing.assert_array_equal(code[0], [3, 3, 6, 8, 0])
        self.assertEqual(code.dtype, np.uint16)
        decoded = np.where(code > 0, code, np.nan)
        np.testing.assert_array_equal(resilience.composite(x.T), resilience.composite(decoded.T))
        for a, b in zip(x, decoded, strict=True):
            np.testing.assert_array_equal(rotation.ranks(a), rotation.ranks(b))

    def test_price_reaction_reference(self):
        rng = np.random.default_rng(101)
        daily = rng.normal(0, .02, (63, 10))
        daily[-21:] *= 2
        prices = np.exp(np.vstack([np.zeros(10), daily.cumsum(axis=0)]))
        data = np.ones((7, 63, 10))
        data[0], data[1] = 1.03, .97
        data[3] = data[5] = np.exp(rng.normal(15, .5, (63, 10)))
        got = inputs.indicators(prices, data, np.zeros(10))
        excess = daily-np.median(daily, axis=1, keepdims=True)
        expected = -np.mean(np.diff(np.log(data[3][-22:]), axis=0)*excess[-21:], axis=0)/excess.std(axis=0)
        np.testing.assert_allclose(got[2], expected, atol=1e-7)
        np.testing.assert_allclose(got[3], 0., atol=1e-7)

    def test_leadership_skip_and_price_scale(self):
        x = np.arange(20, dtype=float)
        prices = np.exp(np.arange(253)[:, None]*x*.0001)
        self.assertEqual(rotation.leadership(prices, x), 2.)
        self.assertEqual(rotation.leadership(prices, -x), 0.)
        prices[-1] = .1/prices[-1]
        self.assertAlmostEqual(rotation.leadership(prices, x), 1.)
        self.assertAlmostEqual(rotation.leadership(prices*(1+x), x), 1.)
        with self.assertRaises(ValueError):
            rotation.leadership(prices[1:], x)

    def test_score_is_invariant_to_security_order(self):
        rng = np.random.default_rng(102)
        p = np.exp(np.cumsum(rng.normal(0., .01, (253, 60)), axis=0))
        features = rng.normal(size=(10, 60))
        order = rng.permutation(60)

        def evaluate(ix):
            x = features[:, ix]
            return rotation.score(p[:, ix], *x[:6], change=x[6], working=x[7], book=x[8], operating=x[9])
        a, load = evaluate(np.arange(60))
        b, load2 = evaluate(order)
        self.assertEqual(load, load2)
        np.testing.assert_allclose(a[order], b)
        self.assertAlmostEqual(a.std(), 1.)
        with self.assertRaises(ValueError):
            rotation.score(p, *features[:6], change=features[6])

    def test_calendar_variants(self):
        days = pd.bdate_range("2015-01-01", "2025-12-31")
        for key in ("eighth", "late"):
            index = fourth.months(days, variant=key)
            self.assertEqual(len(index), 119)
            for i in index:
                group = days[days.to_period("M") == days[i].to_period("M")]
                expected = group[7] if key == "eighth" else group[group.day > 15][2]
                self.assertEqual(days[i], expected)

    def test_locked_stocks_and_exit_liquidity(self):
        days = pd.bdate_range("2017-01-01", periods=253)
        series = SimpleNamespace(dates=days, traded=np.ones((len(days), 2), bool))
        rule = rotation.FundBudget(series, True)
        history = np.ones((len(days), 102))
        held = np.r_[np.full(40, .02), np.zeros(62)]
        unavailable = np.r_[np.zeros(40), np.ones(60), .03, .2]
        target = np.r_[np.zeros(40), np.full(60, .002), 0., 0.]
        s = SimpleNamespace(index=252, date=days[-1])
        combined = rule(s, history, held, .2, target, unavailable, np.ones_like(held))
        np.testing.assert_allclose(combined[-2:], [.03, .04])
        np.testing.assert_array_equal(combined[:-2], target[:-2])
        series.traded[0, 1] = False
        combined = rule(s, history, held, .2, target, unavailable, np.ones_like(held))
        np.testing.assert_allclose(combined[-2:], [.03, 0.])
        self.assertAlmostEqual(rule.rows[-1]["retained_excess"], .8)

    def test_disappearance_does_not_anticipate_exit(self):
        table = np.zeros((33, 3), dtype=bool)
        table[:10, 0] = table[:10, 1] = True
        table[25, 1] = True
        gone = kr.disappear(table)
        self.assertEqual(np.argwhere(gone).tolist(), [[29, 0]])
        np.testing.assert_array_equal(gone[:29], kr.disappear(table[:29]))
