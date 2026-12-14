"""配对净值、分块抽样及多方案统计的回归检验。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import family_review as review


class ReviewTests(TestCase):
    def test_same_replicates_for_paired_strategies(self):
        rng = np.random.default_rng(98)
        x = rng.normal(.0005, .005, 72)
        days = rng.integers(15, 23, size=len(x))
        pairs = np.column_stack((x, 2*x, -x, np.zeros(len(x))))
        p, low, high = review.simultaneous(pairs, days, repetitions=1000)
        np.testing.assert_allclose(p, pairs.sum(0)*252/days.sum())
        self.assertAlmostEqual(low[0]*2, low[1])
        self.assertAlmostEqual(high[0], -low[2])
        self.assertEqual(high[3], 0.)
        self.assertEqual(low[3], 0.)
        self.assertTrue(np.all((low <= p) & (p <= high)))

    def test_constant_returns_per_trading_day(self):
        days = np.tile([19, 20, 21, 22], 6)
        daily = np.array([0., .001, -.002])
        p, low, high = review.simultaneous(days[:, None]*daily, days, repetitions=500)
        for row in (p, low, high):
            np.testing.assert_allclose(row, daily*252)

    def test_missing_month_or_funding_case_rejected(self):
        with self.assertRaises(ValueError):
            review.simultaneous(np.ones((13, 3)), np.ones(13))
        with self.assertRaises(ValueError):
            review.simultaneous(np.ones((24, 3)), np.zeros(24))
        with self.assertRaises(ValueError):
            review.simultaneous(np.full((24, 1), np.nan), np.ones(24))
        path = pd.DataFrame(dict(date=pd.date_range("2020-01-01", periods=24, freq="MS"), rule="joint",
                                 sample="bridge", cost_bps=5, severe=False, trading_cost=0., nav=1.,
                                 cash=.2, interest=.01, capital=100_000_000))
        x = review.wealth(path, "joint", "bridge", 5, False)
        self.assertEqual(len(x), 24)
        self.assertAlmostEqual(x.iloc[0], 1.01)
        with self.assertRaises(ValueError):
            review.wealth(path.iloc[1:], "joint", "bridge", 5, False)
        with self.assertRaises(ValueError):
            review.wealth(path, "joint", "bridge", 5, True)
        with self.assertRaises(ValueError):
            review.wealth(path.assign(cost_bps=15), "joint", "bridge", 15, False)

    def test_paired_candidate_paths_share_the_guarded_ledger(self):
        dates = pd.date_range("2020-01-01", periods=24, freq="MS")
        paths = {}
        for name in review.CANDIDATES:
            rows = []
            for tag in ("guarded", name):
                for cost, severe in review.COSTS:
                    amount = 300_000_000 if severe else 100_000_000
                    x = np.sin(np.arange(len(dates)))/100.+1.
                    rows.append(pd.DataFrame(dict(date=dates, rule=tag, sample="bridge", cost_bps=cost,
                                                  severe=severe, capital=amount, cash=.1, interest=0.,
                                                  nav=x, trading_cost=0.)))
            paths[name] = pd.concat(rows, ignore_index=True)
        result, years, sensitivity = review.compare(paths, "bridge", candidates=True)
        n = len(review.CANDIDATES)*len(review.COSTS)
        self.assertEqual(len(result), n)
        self.assertEqual(len(years), n*2)
        self.assertEqual(len(sensitivity), n)
        self.assertTrue(result.reference.eq("guarded").all())
        self.assertTrue(result.family_low.eq(0.).all())
        paths["earnings"].loc[1, "interest"] = .005
        with self.assertRaises(AssertionError):
            review.compare(paths, "bridge", candidates=True)

    def test_inconsistent_reference_fails(self):
        items = []
        for rule in ("unified", *review.RULES):
            for fee, stress in review.COSTS:
                dates = pd.date_range("2020-01-01", periods=24, freq="MS")
                nav = 1+.01*np.sin(np.arange(len(dates)))
                items.append(pd.DataFrame(dict(date=dates, rule=rule, sample="bridge", cost_bps=fee,
                                               severe=stress, capital=300_000_000 if stress else 100_000_000,
                                               cash=.05, interest=0., nav=nav, trading_cost=0.)))
        paths = {r: pd.concat(items, ignore_index=True) for r in review.RULES}
        summary, years, sensitivity = review.compare(paths, "bridge")
        self.assertEqual(review.COSTS, ((5, False), (5, True)))
        self.assertEqual(len(summary), 14)
        self.assertEqual(summary.reference.eq('joint').sum(), 2)
        self.assertEqual(len(years), 28)
        self.assertTrue(summary.annual_log_gap.eq(0.).all())
        self.assertTrue(sensitivity.log_gap_without_best_year.eq(0.).all())
        paths["joint"].loc[0, "nav"] = 1.01
        with self.assertRaises(AssertionError):
            review.compare(paths, "bridge")
