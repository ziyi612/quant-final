"""韩股仓位复验使用合成报价测试，测试无需联网或读取行情。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import daily_transfer as dt


def fixture():
    days = pd.bdate_range("2010-01-01", periods=96)
    shape = (len(days), 12)
    market = SimpleNamespace(days=days, codes=np.arange(12), change=np.zeros(shape),
                             available=np.ones(shape, bool), lost=np.zeros(shape, bool),
                             data=np.full((7, *shape), 20.*dt.kr.CAPITAL))
    s = SimpleNamespace(i=63, ids=np.arange(1, 11), small=np.arange(10, dtype=float))
    tape = pd.DataFrame(dict(limit=.5, broad_week=.33, small_week=.4, rebound=False), index=range(63, len(days)))
    return market, dt.universes([s]), tape


class DailyTransferTests(TestCase):
    def test_order_and_membership(self):
        market, obs, limits = fixture()
        np.testing.assert_array_equal(obs[0][2], [10, 9])
        with self.assertRaises(ValueError):
            dt.account(market, obs, limits.drop(69), 15, band=.15)
        limits.loc[65, "limit"] = 1.1
        with self.assertRaises(ValueError):
            dt.account(market, obs, limits, 15, band=.15)

    def test_monthly_and_daily_direction(self):
        weights = np.array([.25, .2, .1, .05])
        ids = np.array([1, 2])
        self.assertIsNone(dt.target(weights, ids, .51, False))
        sell = dt.target(weights, ids, .5, False)
        np.testing.assert_allclose(sell, weights*5/6)
        buy = dt.target(weights, ids, .7, False)
        self.assertAlmostEqual(buy.sum(), .7)
        np.testing.assert_allclose(buy[[0, 3]], weights[[0, 3]])
        self.assertTrue((buy >= weights).all())
        np.testing.assert_allclose(dt.target(weights, ids, .7, True), [0., .35, .35, 0.])

    def test_sale_does_not_avoid_next_days_loss(self):
        market, obs, limits = fixture()
        limits.loc[64:, "limit"] = 0.
        market.change[65] = -.1
        d = dt.account(market, obs, limits, 0, band=.15)
        self.assertAlmostEqual(d.bought.iloc[0], .5)
        self.assertAlmostEqual(d.sold.iloc[1], .45)
        self.assertAlmostEqual(d.nav.iloc[-1], .95)
        np.testing.assert_array_equal(d.signal_date, market.days[63:-1])
        self.assertEqual(d.adjusted.sum(), 2)

    def test_funding_participation_and_halts(self):
        market, obs, limits = fixture()
        limits["limit"] = 1.
        market.data[3, :64, 1] = .23*dt.kr.CAPITAL
        market.data[3, 50, 2] = np.nan
        market.available[64, 3] = False
        market.change[64, 4] = .15
        d = dt.account(market, obs, limits, 15, band=.15)
        self.assertAlmostEqual(d.bought.iloc[0], .01+.6)
        self.assertAlmostEqual(d.max_participation.iloc[0], .05/1.15)
        self.assertGreaterEqual(d.cash.min(), -1e-12)
        self.assertLessEqual(d.max_participation.max(), .05+1e-12)
        np.testing.assert_allclose(d.trading_cost, .0015*(d.bought+d.sold))

    def test_old_holdings_can_be_blocked_and_written_off(self):
        market, obs, limits = fixture()
        limits.loc[64:, "limit"] = 0.
        market.available[65:, 1] = False
        market.data[3, 65:, 1] = np.nan
        market.lost[84, 1] = True
        market.change[65, 2] = -.15
        loss = dt.account(market, obs, limits, 0, band=.15)
        carry = dt.account(market, obs, limits, 0, band=.15, carry=True)
        self.assertAlmostEqual(loss.sold.iloc[1], .4)
        self.assertEqual(loss.write_off.gt(0).sum(), 1)
        self.assertAlmostEqual(carry.nav.iloc[-1]-loss.nav.iloc[-1], .05)

    def test_transfer_pipeline_uses_same_risk_path_and_universe(self):
        import balanced
        market, obs, _ = fixture()
        market.change[:] = np.random.default_rng(72).normal(.0001, .01, market.change.shape)
        market.marks = (1+market.change).cumprod(axis=0)
        i, ids, _ = obs[0]
        samples = [SimpleNamespace(i=i, ids=ids, small=np.arange(len(ids), dtype=float))]
        expected = balanced.market_path(market.marks, obs).limit.iloc[:-1]
        with patch.object(dt.kr, "load", return_value=market), patch.object(
                dt.kr, "observations", return_value=samples), patch.object(dt, "save") as save:
            dt.study(None, None)
        tables, _ = save.call_args.args
        self.assertEqual(len(tables["accounts"]), 24)
        self.assertTrue(tables["accounts"].cost_bps.eq(5).all())
        self.assertEqual(len(tables["comparisons"]), 16)
        self.assertEqual(tables["comparisons"].rule.value_counts().to_dict(), {"daily": 8, "cushion": 8})
        self.assertTrue(tables["comparisons"].reference.eq("full").all())
        paths = tables["daily"]
        np.testing.assert_allclose(paths.trading_cost, (paths.bought+paths.sold)*.0005, atol=1.e-12, rtol=0.)
        self.assertTrue(paths.loc[paths.rule == "full", "limit"].eq(1.).all())
        actual = paths.loc[paths.rule == "daily", "limit"].to_numpy()
        np.testing.assert_array_equal(actual, np.tile(expected.to_numpy(), 8))

    def test_cushion_uses_only_own_prior_net_asset_values(self):
        market, obs, tape = fixture()
        original = tape.copy()
        market.change[66] = -.12
        def replay(fee):
            return dt.account(market, obs, tape, fee, band=.15, rule="cushion")

        zero, charged = replay(0), replay(50)
        self.assertAlmostEqual(zero.limit.iloc[2], 1.)
        self.assertLess(zero.limit.iloc[3], zero.limit.iloc[2])
        for path in (zero, charged):
            prior = np.r_[1., path.nav.to_numpy()[:-1]]
            expected = np.clip((1.-.85*np.maximum.accumulate(prior)/prior)/.15, .1, 1.)
            np.testing.assert_allclose(path.limit, expected, atol=1e-12)
        self.assertLess(charged.limit.iloc[1], zero.limit.iloc[1])
        pd.testing.assert_frame_equal(zero, replay(0), check_exact=True)
        pd.testing.assert_frame_equal(tape, original, check_exact=True)
        tape.loc[69, "small_week"] = np.nan
        with self.assertRaises(ValueError):
            replay(0)

    def test_later_quotes_and_limits_do_not_rewrite_orders(self):
        market, obs, limits = fixture()
        def replay():
            return dt.account(market, obs, limits, 50, band=.30)
        original = replay()
        market.change[71:] = -.06
        limits.loc[70:, "limit"] = .05
        changed = replay()
        pd.testing.assert_frame_equal(original.loc[:market.days[70]], changed.loc[:market.days[70]], check_exact=True)
        self.assertLess(changed.nav.iloc[-1], original.nav.iloc[-1])
