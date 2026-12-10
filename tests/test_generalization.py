"""核验建仓试验的日历、因子贡献、跨库日期与实际成本。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import generalization as g
import cohorts


class GeneralizationTests(unittest.TestCase):
    def test_six_arms_and_symmetric_decomposition(self):
        values = dict(zip(g.ARMS, (.10, .11, .09, .15, .13, .14)))
        z = g.decompose(values)
        self.assertAlmostEqual(z["selection_effect"], .05)
        self.assertAlmostEqual(z["exposure_effect"], -.01)
        self.assertAlmostEqual(z["vs_four_factor"], .04)
        self.assertAlmostEqual(z["vs_original"], .01)
        self.assertAlmostEqual(z["breadth_change_four_factor"], -.02)
        values[g.REVISED] += .04
        new = g.decompose(values)
        self.assertAlmostEqual(new["selection_effect"]-z["selection_effect"], .02)
        self.assertAlmostEqual(new["exposure_effect"]-z["exposure_effect"], .02)
        del values[g.ORIGINAL]
        with self.assertRaises(ValueError):
            g.decompose(values)

    def test_unlevered_match_and_short_return(self):
        a = pd.Series([.01, -.02, .01, .03])
        self.assertAlmostEqual(g.matched(a, 2*a, True), 0.)
        b = a+.01
        self.assertAlmostEqual(g.matched(a, b, True), (1+b).prod()-(1+a).prod())
        with self.assertRaises(ValueError):
            g.matched(a, a[::-1], True)
        with self.assertRaises(ValueError):
            g.matched(a, a*0, False)

    def test_launch_years_are_complete_and_nonoverlapping_by_phase(self):
        rows = []
        for market in g.p.MARKETS:
            windows = [p for p in g.schedules(market) if p[0] == "launch"]
            first = 2017 if market == "chinext" else 2006
            self.assertEqual([int(start[:4]) for _, start, _ in windows], list(range(first, 2024)))
            for _, start, end in windows:
                self.assertEqual(len(pd.period_range(start, end, freq="M")), 36)
                rows.append(dict(market=market, start_year=int(start[:4]), sample="launch",
                                 cost_bps=15, vs_four_factor=.01, vs_original=.02, matched_vs_original=-.01,
                                 drawdown_change=0., selection_effect=.02, exposure_effect=-.01,
                                 turnover_change=.001))
        summary = g.launch_summary(pd.DataFrame(rows))
        self.assertEqual(summary.loc[summary.phase == "all", "windows"].sum(), 43)
        self.assertEqual(summary.loc[summary.phase != "all", "windows"].sum(), 43)
        self.assertTrue((summary.vs_original_positive == summary.windows).all())
        self.assertFalse(summary.drawdown_change_positive.any())
        self.assertFalse(summary.matched_vs_original_positive.any())

    def test_equal_signal_indices_from_two_databases_keep_distinct_budgets(self):
        def panel(days):
            dates = pd.to_datetime(days)
            b = SimpleNamespace(dates=dates, marks=np.ones((len(days), 1)),
                                codes=np.array(["A"]), out=np.array(["NaT"], dtype="datetime64[D]"))
            s = SimpleNamespace(index=0, execute_index=1, date=dates[0])
            return b, [s], {}, {}

        blocks = [panel(["2015-12-31", "2016-01-04", "2016-01-05", "2016-01-29"]),
                  panel(["2016-01-29", "2016-02-01", "2016-02-02"])]
        dates = {b.dates[0]: v for (b, *_), v in zip(blocks, [.55, .95])}
        seen = []

        def window(b, ss, forecasts, prices, spec, cfg, policy, initial):
            seen.append(spec["confirmed_exposure"][ss[0].index])
            d = pd.DataFrame(dict(date=b.dates[1:], prior=1., nav=1., cash=1., cash_before=1.,
                                  reserved=0., bought=0., sold=0., intraday=0., holdings=0, return_net=0.,
                                  trading_cost=0., close_before_trades=1.))
            t = pd.DataFrame([dict(signal_date=b.dates[0], date=b.dates[1], completion=b.dates[2],
                                   first_buys=0., second_buys=0., first_sales=0., turnover=0.)])
            return d, t, (np.zeros(1), 1.)

        spec = dict(initial_capital=100_000_000, cost_bps=15, risk_budget="confirmed")
        with patch.object(cohorts, "run_window", side_effect=window), patch.object(cohorts, "check_bounds"):
            cohorts.replay_period(blocks, spec, "original", "2016-01-01", "2016-02-02", exposure_by_date=dates)
        self.assertEqual(seen, [.55, .95])
        self.assertNotIn("confirmed_exposure", spec)

    def test_monthly_ledger_counts_both_purchases_and_sales(self):
        d = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]),
                          "prior": [1., .99, .98], "nav": [.99, .98, 1.02],
                          "cash_before": [.6, .6, .5], "cash": [.6, .5, .5],
                          "trading_cost": [.0003, .00015, 0.]})
        t = pd.DataFrame([dict(signal_date=pd.Timestamp("2019-12-31"), date=d.date.iat[0],
                               completion=d.date.iat[1], first_buys=.1, first_sales=.1,
                               second_buys=.1, turnover=.15, selected=5, desired=.55, realized=.5,
                               max_participation=.02)])
        row = g.monthly(d, t, 15).iloc[0]
        self.assertAlmostEqual(row.trading_cost, .00045)
        self.assertAlmostEqual(row.net_return, .02)
        self.assertEqual(row.days, 3)
        with self.assertRaises(AssertionError):
            g.monthly(d, t.assign(second_buys=0.), 15)


if __name__ == "__main__":
    unittest.main()
