from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import order_review as review


class OrderReviewTests(TestCase):
    def test_monthly_includes_initial_order_and_uses_actual_day_counts(self):
        days = pd.bdate_range("2022-01-04", "2025-12-31")
        x = pd.Series(1., index=days)
        y = pd.Series(1.02, index=days)
        gap, sizes = review.monthly(x, y)
        self.assertAlmostEqual(gap[0], np.log(1.02))
        self.assertAlmostEqual(gap.sum(), np.log(1.02))
        self.assertEqual(sizes.sum(), len(days))
        for invalid in (y.iloc[1:], y.iloc[::-1], y*0., y*np.nan):
            with self.assertRaises(ValueError):
                review.monthly(x, invalid)
        with self.assertRaises(ValueError):
            review.monthly(x.iloc[:-31], y.iloc[:-31])

    def test_simultaneous_sampling_preserves_different_calendars(self):
        rng = np.random.default_rng(7)
        n = rng.integers(15, 24, 48)
        z = rng.normal(size=(48, 3))
        ref = review.simultaneous(z, n, families=1, repetitions=500)
        same = review.simultaneous(z, np.tile(n[:, None], (1, 3)), families=1, repetitions=500)
        np.testing.assert_allclose(ref, same)
        sizes = np.column_stack((n, n[::-1], n))
        rates = np.array([.002, -.001, 0.])
        constant = review.simultaneous(sizes*rates, sizes, families=1, repetitions=500)
        for estimate in constant:
            np.testing.assert_allclose(estimate, 252*rates)
        for args in ({"lengths": sizes[:, :2]}, {"lengths": sizes, "families": 0}):
            with self.assertRaises(ValueError):
                review.simultaneous(z, **args)

    def test_omission_can_remove_all_of_the_gain(self):
        gap = np.zeros((48, 2))
        gap[10, 0] = .12
        days = np.full_like(gap, 20)
        labels = pd.DataFrame(dict(name=["lumpy", "flat"]))
        results = review.sensitivity(labels, gap, days, repetitions=500)
        a, b = results["intervals"], results["omissions"]
        self.assertEqual(len(b), 8)
        self.assertEqual(a.omit_wins.to_list(), [3, 0])
        self.assertLessEqual(a.lower.iat[0], 0.)
        self.assertEqual(a.upper.iat[1], 0.)
        self.assertEqual(a.worst_omission.iat[0], 0.)
        self.assertEqual(b[b.removed == 2022].annual_log_gap.sum(), 0.)
        with self.assertRaises(ValueError):
            review.sensitivity(labels, gap[:-1], days[:-1], repetitions=500)

    def test_funding_and_pending_metrics_are_checked_independently(self):
        path = pd.DataFrame(dict(cash=[.2, .2], bought=[.8, 0.], sold=0., trading_cost=[0., 0.],
                                 stock=[.79, .81], bond=0., gold=0., entitlement=0., interest=[0., .001],
                                 nav=[.99, 1.01]), index=pd.bdate_range("2022-01-04", periods=2))
        p = pd.DataFrame(dict(signal_date=["2021-12-31"], pending2=.2, pending5=.1, buy2=.1, buy5=.03,
                              fixed2=0., fixed5=.00015, recent2=.00015, recent5=0.))
        a = pd.Series(dict(**review.ledger.describe(path, 1.e8), capital=1.e8, paired=1, pending2=.2, pending5=.1,
                           buy2=.1, buy5=.03, fixed2_over=0, fixed5_over=1, recent2_over=1, recent5_over=0))
        np.testing.assert_allclose(review.verify(a, path, p), [.99, 1.011])
        with self.assertRaises(AssertionError):
            review.verify(a, path.assign(trading_cost=.002), p)
        with self.assertRaises(AssertionError):
            review.verify(a, path, p.assign(buy5=.04))
        with self.assertRaises(AssertionError):
            review.verify(a, path, p.assign(fixed5=.0001))

    def test_distinguishes_joint_outcome_from_smaller_inventory_gaps(self):
        changes = pd.DataFrame(dict(sample=["review", "extension"], reference="guarded", alternative="week",
                                    level="one", total_return=[.2, -.1], sharpe_rf0=.1, max_drawdown=[0., -.1],
                                    worst_5pct_loss=0., joint=[True, False], pending5=-.1, buy5=-.2,
                                    fixed5_over=[0, 1], recent5_over=[1, 0]))
        table = review.summary(changes)
        self.assertEqual(table.joint.tolist(), [1, 0])
        self.assertEqual(table.lower_drawdown.sum(), 0)
        self.assertEqual(table.less_unsold.sum(), 2)
        self.assertEqual(table.more_recent.sum(), 1)
        extended = review.summary(changes.assign(financial=[True, True], liquidity=[True, False]))
        self.assertEqual(extended.financial.sum(), 2)
        self.assertEqual(extended.liquidity.sum(), 1)
