"""跨数据源换算、容量约束、信号时序与连续账户核对。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import research as r
from capacity import Adjust, check_inactive, distribute, project, segment_dates
from continuity import CASES, check_positions, decompose, handoff, metrics, scenarios


class BoundaryTests(unittest.TestCase):
    @staticmethod
    def market(codes, marks, date="2016-01-29"):
        return SimpleNamespace(codes=np.asarray(codes), marks=np.asarray([marks], float),
                               dates=pd.to_datetime([date]), out=np.full(len(codes), np.datetime64("NaT", "D")))

    def test_rescale_by_value_including_suspended_names(self):
        old = self.market(["a", "b", "c"], [10., 7., 12.])
        new = self.market(["c", "d", "a"], [1.5, 0., 2.])
        qty, table = handoff(old, new, 0, np.array([.1, 0., .25]))
        np.testing.assert_allclose(qty, [2., 0., .5])
        previous = pd.Series(dict(date=old.dates[-1], holdings=2, cash=.2, nav=4.2))
        frame = table.assign(signal_date=old.dates[-1])
        check_positions(frame, previous, "earlier")
        # 总额不变，单股之间调换金额也必须被拒绝。
        frame["units"] = [1., 2./1.5]
        with self.assertRaises(AssertionError):
            check_positions(frame, previous, "earlier")

    def test_missing_expired_duplicate_unpriced_and_misaligned_are_not_cash(self):
        old = self.market(["a"], [1.])
        expired = self.market(["a"], [1.])
        expired.out[0] = np.datetime64("2016-01-29")
        for new in (self.market(["b"], [1.]), self.market(["a", "a"], [1., 2.]),
                    self.market(["a"], [0.]), self.market(["a"], [np.nan]), expired,
                    self.market(["a"], [1.], "2016-02-01")):
            with self.assertRaises(ValueError):
                handoff(old, new, 0, np.ones(1))
        qty, table = handoff(old, self.market(["b"], [0.]), 0, np.zeros(1))
        self.assertTrue(table.empty)
        self.assertEqual(qty.sum(), 0.)

    def test_crossed_opening_balances_include_cash(self):
        units, marks = np.array([.5, .5]), np.array([2., 4.])
        states = scenarios(units, 1., marks)
        expected = [(1., 1.), (4., 4.), (1., .25), (4., 1.)]
        for case, (nav, balance) in zip(CASES, expected):
            qty, cash = states[case]
            self.assertEqual(cash, balance)
            self.assertAlmostEqual(cash+qty@marks, nav)
        with self.assertRaises(ValueError):
            scenarios(np.zeros(2), 0., marks)

    def test_split_interaction_is_only_counted_once(self):
        rows = pd.DataFrame(dict(scenario=CASES, sample="course", annualized_return=[0., .1, .2, .5],
                                 max_drawdown=0., mean_turnover=0., sum_daily_cost_rates=0.))
        parts = decompose(rows.iloc[::-1])
        self.assertAlmostEqual(parts["return_size"], .2)
        self.assertAlmostEqual(parts["return_inventory"], .3)
        self.assertAlmostEqual(parts["return_interaction"], .2)
        self.assertAlmostEqual(parts["return_difference"], .5)
        with self.assertRaises(ValueError):
            decompose(rows.iloc[:3])

    def test_compound_from_initial_mark_includes_first_day_drawdown(self):
        d = pd.DataFrame(dict(prior=[4., 3.], nav=[3., 4.5], cash=[1., 1.], cash_before=[2., 1.],
                              date=pd.date_range("2017-01-02", periods=2), holdings=2,
                              return_net=[-.25, .5], trading_cost=0.))
        t = pd.DataFrame(dict(turnover=[.3], max_participation=[.04]))
        stats = metrics(d, t, r.DEFAULT_CONFIG, short=True)
        self.assertAlmostEqual(stats["max_drawdown"], -.25)
        self.assertAlmostEqual(stats["total_return"], .125)
        self.assertTrue(np.isnan(stats["annualized_return"]))

    def test_boundary_dates_count_each_session_once(self):
        dates = pd.Series(pd.to_datetime(["2014-12-31", "2015-01-05", "2016-01-29", "2016-02-01",
                                          "2018-01-02", "2025-12-31", "2026-01-05"]))
        np.testing.assert_array_equal(segment_dates(dates),
                                      ["archive", "bridge", "bridge", "earlier", "course", "course", "recent"])


class CapacityTests(unittest.TestCase):
    def test_projection_matches_independent_bisection_with_tied_breakpoints(self):
        rng = np.random.default_rng(9)
        for n in (1, 3, 50, 150):
            for _ in range(25):
                w = rng.integers(1, 10, n)/10
                lo = rng.integers(0, 5, n)/1000
                hi = lo+rng.integers(0, 7, n)/1000
                total = rng.uniform(lo.sum(), hi.sum())
                a, b = 0., max(hi/w)
                for _ in range(52):
                    mid = (a+b)/2
                    if np.clip(w*mid, lo, hi).sum() < total:
                        a = mid
                    else:
                        b = mid
                np.testing.assert_allclose(distribute(w, lo, hi, total), np.clip(w*b, lo, hi), atol=1e-12)
        with self.assertRaises(ValueError):
            distribute(np.ones(1), np.ones(1), np.zeros(1), .5)

    def test_reserve_waits_for_all_primary_names_to_reach_capacity(self):
        target = np.array([.25, .25, 0., 0.])
        held, extra = np.zeros(4), np.array([0., 0., 1., 2.])
        p, _, _ = project(target, held, np.array([.1, .5, .2, .2]), .5, extra)
        np.testing.assert_allclose(p, [.1, .4, 0., 0.])
        q, _, _ = project(target, held, np.array([.1, .1, .2, .2]), .5, extra)
        np.testing.assert_allclose(q, [.1, .1, .1, .2])
        with self.assertRaises(ValueError):
            project(target, held, np.ones(4), .5, np.ones(4))

    def test_roundoff_cannot_establish_a_buffer_position(self):
        # 相差一个浮点单位，备选股也不得因舍入获得正股数。
        target, extra = np.array([.25, .25, 0.]), np.array([0., 0., 1.])
        capacity = np.array([.25, np.nextafter(.25, 0.)-1e-16, 1.])
        p, _, _ = project(target, np.zeros(3), capacity, .5, extra)
        self.assertEqual(p[-1], 0.)
        t = pd.DataFrame(dict(date=pd.to_datetime(["2025-01-02"]), reserve_added=[0.], target=[.5]))
        d = pd.DataFrame(dict(date=t.date, holdings=[2]))
        with self.assertRaises(AssertionError):
            check_inactive(d, t, d.assign(holdings=3), t)

    def test_cannot_sell_frozen_stock_to_fund_new_names(self):
        p, floor, _ = project(np.array([0., .2, 0.]), np.array([.7, 0., 0.]),
                              np.array([.05, .4, .4]), .2, np.array([0., 0., 1.]))
        np.testing.assert_allclose(p, [.65, 0., 0.])
        np.testing.assert_array_equal(p, floor)

    def test_only_eligible_buffer_names_and_signal_history_allowed(self):
        signal = SimpleNamespace(index=0, date=pd.Timestamp("2016-01-29"), volatility=np.ones(5),
                                 eligible=np.array([True, True, True, False, True]))
        spec = dict(holdings=2, buffer=1.5, model="peer5")
        forecast = {0: SimpleNamespace(scores={"peer5": np.array([4., 3., 2., 10., 1.])})}
        rule = Adjust(spec, dict(inverse_volatility_weight_cap=.5), forecast, "reserve")
        args = np.zeros(5), 1., np.array([.3, .3, 0., 0., 0.]), np.array([.1, .1, .5, .5, .5]), np.ones(5)
        plan = rule(signal, np.ones((1, 5)), *args)
        np.testing.assert_allclose(plan, [.1, .1, .4, 0., 0.])
        with self.assertRaises(ValueError):
            rule(signal, np.ones((2, 5)), *args)

    def test_synchronised_months_are_not_pooled_or_compounded(self):
        from capacity import paired_uncertainty
        rows = []
        for date in [*pd.date_range("2011-01-01", periods=36, freq="MS"),
                     *pd.date_range("2018-01-01", periods=36, freq="MS")]:
            for market in ("sh", "sz"):
                for policy in ("original", "reserve"):
                    changed = policy == "reserve"
                    rows.append(dict(market=market, strategy="peer_breadth", cost_bps=15, date=date,
                                     policy=policy, realized=.6+.1*changed, desired=.8,
                                     turnover=.1, net_return=.01*date.month*changed))
        data = pd.DataFrame(rows)
        result = paired_uncertainty(data)
        gap = result[result.metric.eq("gap_reduction")]
        np.testing.assert_allclose(gap[["mean", "low_95", "high_95", "omit_year_min", "omit_year_max"]], .1)
        self.assertTrue(result.months.eq(36).all())
        fields = ["mean", "low_95", "high_95"]
        np.testing.assert_array_equal(result[result.market.eq("sh")][fields], result[result.market.eq("sz")][fields])
        with self.assertRaises(ValueError):
            paired_uncertainty(data.iloc[1:])


class ImpactAccountingTests(unittest.TestCase):
    def test_auditor_checks_reservations_and_zero_impact(self):
        from capacity_stress import check_costs
        trade = pd.DataFrame(dict(bought=[.5], sold=[0.], cash_before=[1.], reserved=[.51],
                                  cash=[.49825], buy_impact=[.001], sell_impact=[0.], prior=[1.],
                                  intraday=[0.], close_before_trades=[1.], trading_cost=[.00175],
                                  return_net=[-.00175], nav=[.99825]))
        np.testing.assert_allclose(check_costs(trade, 15, 1.), [.5, .001])
        with self.assertRaises(ArithmeticError):
            check_costs(trade, 15, 0.)
        with self.assertRaises(ArithmeticError):
            check_costs(trade.assign(reserved=.501), 15, 1.)
        with self.assertRaises(AssertionError):
            check_costs(trade.assign(trading_cost=.00075), 15, 1.)

    def test_more_capital_tightens_per_security_weight_change(self):
        from adaptive import trade_limits
        limits = [trade_limits(np.array([20_000.]), size, .05) for size in (1e8, 1e9, 3e9)]
        weight = [project(np.array([.02]), np.zeros(1), limit/1.1, .02, np.zeros(1))[0][0]
                  for limit in limits]
        np.testing.assert_allclose(weight, np.array([.01, .001, .001/3])/1.1)


class CohortTests(unittest.TestCase):
    def test_launch_pairs_must_start_with_the_same_capital_and_dates(self):
        from cohorts import compare
        item = dict(market="sh", capital_rmb=1e8, cost_bps=15, year=2018, observations=729,
                    rebalances=36, starting_assets_rmb=1e8, start="2018-01-02", end="2020-12-31",
                    annualized_return=.1, sharpe_rf0=.6, max_drawdown=-.25, annualized_volatility=.2,
                    mean_abs_gap=.08, mean_turnover=.1, mean_stock_weight=.7)
        base = dict(item, policy="original")
        new = dict(item, policy="reserve", mean_abs_gap=.02, max_drawdown=-.2)
        pairs = compare(pd.DataFrame([new, base]))
        self.assertAlmostEqual(pairs.max_drawdown_change.iat[0], .05)
        self.assertAlmostEqual(pairs.mean_abs_gap_change.iat[0], -.06)
        for bad in (dict(new, rebalances=35), dict(new, starting_assets_rmb=1e9),
                    dict(new, start="2018-02-01"), dict(new, year=2019)):
            with self.assertRaises(ValueError):
                compare(pd.DataFrame([base, bad]))

    def test_post_crisis_subset_uses_launch_year_and_preserves_ties(self):
        from cohorts import summarize_pairs
        row = dict(market="sz", capital_rmb=1e8, cost_bps=15, mean_abs_gap_change=-.02,
                   max_drawdown_change=.01, annualized_return_change=0., sharpe_rf0_change=0.)
        table = pd.DataFrame([dict(row, year=2008, annualized_return_change=.2),
                              dict(row, year=2009), dict(row, year=2010, annualized_return_change=-.1)])
        a, b = summarize_pairs(table).to_dict("records")
        self.assertEqual((a["pairs"], a["return_higher"], a["return_lower"]), (3, 1, 1))
        self.assertEqual((b["pairs"], b["return_higher"], b["return_lower"]), (2, 0, 1))
        self.assertAlmostEqual(b["median_return_change"], -.05)

    def test_omissions_drop_only_returns_and_recompute_the_exponent(self):
        from cohorts import omit_year
        days = pd.to_datetime(["2008-01-02", "2008-03-31", "2009-01-05"])
        a, b = pd.Series([-.5, .1, .1], index=days), pd.Series([-.1, .1, .0], index=days)
        all_days, left, right = omit_year(a, b, 2)
        self.assertAlmostEqual(all_days["original"], (.5*1.1*1.1)**(2/3)-1)
        self.assertEqual(left["omitted"], "2008")
        self.assertAlmostEqual(left["difference"], 1.-1.1**2)
        self.assertAlmostEqual(right["reserve"], -.01)
        with self.assertRaises(ValueError):
            omit_year(a, b.iloc[1:], 2)


if __name__ == "__main__":
    unittest.main()
