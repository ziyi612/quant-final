"""两次集合竞价的订单因果性与共享额度。"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import research as r
from market_data import Bundle
from settlement import Impact, match_buy, replay, reserve_buy


class AttributionTests(unittest.TestCase):
    def test_peer_premium_is_incremental_to_original_factors(self):
        from attribution import FACTORS, factor_fit
        x = np.linalg.qr(np.column_stack((np.ones(14), np.random.default_rng(3).normal(size=(14, 6)))))[0]
        z, extra = x[:, 1:5], x[:, 5]
        weights = np.arange(14)/140.
        score = 5 + z @ [1., -2., .5, .1] + extra
        beta = np.array([.01, -.03, .04, .08, .05, .07])
        residual = .02*x[:, 6]
        realized = beta[0]+z @ beta[1:5]+extra*beta[5]+residual
        row = factor_fit(z, score, realized, weights)
        np.testing.assert_allclose([row["premium_"+k] for k in FACTORS], beta, atol=1e-12)
        self.assertAlmostEqual(row["stock_residual"], weights @ residual)
        self.assertAlmostEqual(row["peer_increment"], (weights @ extra)*beta[-1])
        with self.assertRaisesRegex(ValueError, "full-rank"):
            factor_fit(z, z[:, 0], realized, weights)

    def test_attribution_uses_prior_units_and_keeps_outside_writeoffs(self):
        from attribution import PARTS, attribute
        rng = np.random.default_rng(5)
        dates = pd.to_datetime(["2021-12-31", "2022-01-04"])
        ended = np.full(9, np.datetime64("NaT"), dtype="datetime64[D]")
        ended[-1] = np.datetime64("2022-01-04")
        marks = np.ones((2, 9))
        marks[1, 0] = 1.1
        b = SimpleNamespace(dates=dates, out=ended, marks=marks, codes=np.arange(9))
        s = SimpleNamespace(index=0, execute_index=1, date=dates[0], eligible=np.arange(9)<8,
                            z=rng.normal(size=(9, 4)), adv=np.r_[np.ones(8), np.nan])
        scores = {0: SimpleNamespace(scores={"peer5": rng.normal(size=9)})}
        held = np.r_[.5, np.zeros(7), .2]
        day = pd.DataFrame([dict(date=dates[1], prior=1., cash_before=.3, trading_cost=.001,
                                 intraday=0., return_net=-.151)])
        frame, details = attribute(b, [s], scores, [held], day)
        self.assertAlmostEqual(frame.iloc[0][list(PARTS)].sum(), -.151)
        self.assertAlmostEqual(frame.outside_universe.iat[0], -.2)
        self.assertAlmostEqual(details.pnl_on_initial_nav.iat[0], -.2)
        self.assertTrue(details.no_adv_capacity.iat[0])
        with self.assertRaisesRegex(ArithmeticError, "Attribution"):
            attribute(b, [s], scores, [held], day.assign(return_net=.049))

    def test_compound_attribution_and_drawdown_cover_correct_days(self):
        from attribution import intervals, link
        r = np.array([.1, -.2, -.1, .15])
        parts = np.column_stack((r+.01, np.full(4, -.01)))
        periods = dict(intervals(pd.bdate_range("2023-12-29", periods=4), r))
        np.testing.assert_array_equal(periods["maximum_drawdown"], [1, 2])
        np.testing.assert_array_equal(periods["2023"], [0])
        np.testing.assert_array_equal(periods["2024"], [1, 2, 3])
        linked = link(parts, r)
        self.assertAlmostEqual(linked.sum(), 1.1*.8*.9*1.15-1)
        self.assertAlmostEqual(linked[1], -.01*(1+1.1+1.1*.8+1.1*.8*.9))
        with self.assertRaises(ArithmeticError):
            link(parts[:, :1], r)
        flat = dict(intervals(pd.bdate_range("2023-12-29", periods=4), np.zeros(4)))
        self.assertNotIn("maximum_drawdown", flat)


class ExitTests(unittest.TestCase):
    def test_confirmed_halts_only_and_fixed_denominator(self):
        from liquidation import exit_mean
        traded, halt = (1, 300, 4_000.), (0, None, None)
        self.assertEqual(exit_mean([traded]*15+[halt]*5), 3.)
        self.assertEqual(exit_mean([traded]*18+[halt]), 0.)
        self.assertEqual(exit_mean([traded]*20), 0.)
        self.assertEqual(exit_mean([halt]*20), 0.)
        for missing in ((1, 1, None), (None, None, None), (0, 100, 50.), (1, 0, 50.)):
            self.assertEqual(exit_mean([traded]*18+[halt, missing]), 0.)

    def test_extra_limit_cannot_modify_eligible_stocks_or_an_existing_limit(self):
        from liquidation import alternative
        signal = r.Signal(0, pd.Timestamp("2021-12-31"), 1, np.array([True, False, False]),
                          np.ones((3, 4)), np.array([30000., 9000., np.nan]),
                          np.ones((3, 4)), np.ones(3))
        modified = alternative([signal], np.array([[0., 0., 6000.]]))[0]
        self.assertTrue(np.isnan(signal.adv[-1]))
        self.assertIs(signal.eligible, modified.eligible)
        np.testing.assert_array_equal(modified.adv, [30000., 9000., 6000.])
        for values in ([1., 0., 0.], [0., 1., 0.], [0., 0., -2.], [0., 0., np.nan]):
            with self.assertRaises(ValueError):
                alternative([signal], np.array([values]))

    def test_no_repurchase_and_no_exit_proceeds_on_terminal_date(self):
        from liquidation import exit_sales
        dates = pd.to_datetime(["2021-12-31", "2022-01-04", "2022-01-05"])
        b = SimpleNamespace(dates=dates, marks=np.ones((3, 2)), codes=np.arange(2),
                            out=np.array(["NaT", "2022-01-04"], dtype="datetime64[D]"))
        s = SimpleNamespace(date=dates[0], execute_index=1)
        positions = [np.ones(2), np.array([.5, 0.])]
        run = lambda final: exit_sales(b, [s], np.full((1, 2), 10.), positions, (final, 0.), 1, 1000., .05)
        orders = run(positions[-1])
        np.testing.assert_array_equal(orders.sale, [.5, 0.])
        with self.assertRaisesRegex(ArithmeticError, "buying"):
            run(np.array([.55, 0.]))
        positions[-1][0] = .45
        with self.assertRaisesRegex(ArithmeticError, "limit"):
            run(positions[-1])


class SettlementTests(unittest.TestCase):
    def test_reservation_fixes_quantities_and_never_recycles_a_rejection(self):
        want = np.array([2., 1.])
        ceiling = np.array([11., 12.])
        reserved = reserve_buy(want, ceiling, 17., np.array([44., 24.]), 0.)
        np.testing.assert_allclose(reserved.units, [1., .5])
        self.assertAlmostEqual(reserved.reserve, 17.)
        filled, cost = match_buy(reserved, np.array([8., 12.1]), np.ones(2, bool), 0.)
        np.testing.assert_allclose(filled, [1., 0.])
        self.assertEqual(cost.sum(), 8.)
        with self.assertRaises(ArithmeticError):
            match_buy(replace(reserved, cash_available=1.), ceiling, np.ones(2, bool), 0.)

    def test_square_root_charge_uses_fill_size_on_each_side(self):
        # 100 万/400 万元成交量，对应 ADV 的 1%/4%。冲击总金额相差八倍。
        model = Impact.build(np.array([.02, .02]), np.full(2, .05), .05, .5)
        small = model.charge(np.array([.01, 0.]))
        large = model.charge(np.array([0., .04]))
        self.assertAlmostEqual(small, .5*.02*.01*np.sqrt(.01))
        self.assertAlmostEqual(large, 8*small)
        self.assertAlmostEqual(model.charge(np.array([.01, .04])), small+large)
        with self.assertRaises(ArithmeticError):
            model.charge(np.array([.051, 0.]))
        with self.assertRaises(ValueError):
            Impact.build(np.array([np.nan, .02]), np.full(2, .05), .05, 1.)

    def test_impact_bound_is_reserved_even_at_first_auction(self):
        model = Impact.build(np.full(2, .04), np.full(2, .1), .05, 1.)
        cash, fee = .1, .0015
        order = reserve_buy(np.ones(2), np.full(2, 1.1), cash, model.limit, fee, model)
        _, paid = match_buy(order, np.array([1.1, 1.1]), np.ones(2, bool), fee)
        self.assertAlmostEqual(order.reserve, cash)
        self.assertLessEqual(paid.sum()*(1+fee)+model.charge(paid), cash+1e-12)
        self.assertLess(paid.sum(), cash/(1+fee))

    def test_missing_volatility_with_no_capacity_costs_nothing(self):
        model = Impact.build(np.array([np.nan]), np.zeros(1), .05, 1.)
        self.assertEqual(model.charge(np.zeros(1)), 0.)

    def flip(self, *, cash=0., sale=True, day2_open=1., day2_close=1., mode="next_open", limit=1.5):
        dates = pd.DatetimeIndex(["2025-12-31", "2026-01-05", "2026-01-06"])
        codes = np.array(["600001.SH", "600002.SH"])
        marks = np.array([[1., 1.], [1., 1.], [1., day2_close]])
        frames = {"close": pd.DataFrame(marks), "adj_factor": pd.DataFrame(np.ones_like(marks)),
                  "vol": pd.DataFrame([[1, 1], [int(sale), 1], [1, 1]]),
                  "is_st": pd.DataFrame(np.zeros_like(marks))}
        b = Bundle(frames, dates, codes, pd.DataFrame(marks), marks,
                   np.full(2, np.datetime64("2000-01-01")), np.full(2, np.datetime64("NaT")),
                   {}, pd.Series(np.ones(3), index=dates), [])
        signal = SimpleNamespace(index=0, execute_index=1, date=dates[0], eligible=np.ones(2, bool),
                                 adv=np.full(2, limit/0.05*100000), z=np.zeros((2, 4)))
        cfg = dict(r.DEFAULT_CONFIG, backtest_start="2026-01-01", backtest_end="2026-01-06")
        quote = {dates[-1]: (np.array([1., day2_open]), None)}
        target = (None, np.array([1]), np.array([1.]), None, None)
        with patch.object(r, "allocation", return_value=target):
            return replay(b, [signal], {}, dict(initial_capital=1e8, cost_bps=15), cfg, quote,
                          mode, initial=(np.array([1.-cash, 0.]), cash))

    def test_no_same_close_netting(self):
        daily, orders, _ = self.flip()
        self.assertEqual(orders.first_buys.iloc[0], 0.)
        self.assertAlmostEqual(orders.first_sales.iloc[0], 1.)
        self.assertAlmostEqual(daily.cash.iloc[0], .9985)
        self.assertAlmostEqual(daily.reserved.iloc[1], .9985)
        self.assertGreater(orders.second_buys.iloc[0], 0.)
        self.assertAlmostEqual(daily.nav.iloc[-1], 1.-daily.trading_cost.sum())

    def test_blocked_first_sale_cannot_finance_second_day(self):
        daily, trades, state = self.flip(sale=False)
        np.testing.assert_array_equal(state[0], [1., 0.])
        self.assertEqual(trades.second_buys.iloc[0], 0.)
        np.testing.assert_array_equal(daily.cash, [0., 0.])

    def test_second_close_does_not_set_open_quantity(self):
        a, _, state = self.flip(day2_close=.93)
        b, _, other = self.flip(day2_close=1.09)
        pd.testing.assert_series_equal(a.iloc[0], b.iloc[0])
        np.testing.assert_array_equal(state[0], other[0])
        self.assertAlmostEqual(a.cash.iloc[-1], b.cash.iloc[-1])
        self.assertAlmostEqual(b.nav.iloc[-1]-a.nav.iloc[-1], .16*state[0][1])
        c, _, blocked = self.flip(day2_open=1.10)
        self.assertEqual(blocked[0].sum(), 0.)
        self.assertAlmostEqual(c.cash.iloc[-1], .9985)

    def test_both_buys_share_one_participation_budget(self):
        daily, trades, _ = self.flip(cash=.30, limit=.35, mode="next_close")
        self.assertGreater(daily.bought.min(), 0.)
        self.assertLessEqual(daily.bought.sum(), .35)
        self.assertLessEqual(trades.max_participation.max(), .05+1e-12)
        np.testing.assert_allclose(daily.intraday, 0., atol=1e-12)


if __name__ == "__main__":
    unittest.main()
