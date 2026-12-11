"""验证长短期仓位、样本口径和回放日历，不要求联网。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import regime as z
from settlement import available_for_buys, reserve_buy


class SignalTests(TestCase):
    def test_bounded_trend_and_countertrend(self):
        self.assertEqual(z.exposure(1., 0.), .5)
        self.assertEqual(z.exposure(1., .5), 1.)
        self.assertEqual(z.exposure(.5, 0.), .75)
        self.assertEqual(z.exposure(.5, 1.), .25)
        self.assertAlmostEqual(z.exposure(.75, .25), .625)
        for fast in np.linspace(0., 1., 21):
            self.assertAlmostEqual(z.exposure(.75, fast), .625)
        for b in np.linspace(.5, 1., 13):
            for f in np.linspace(0., 1., 23):
                self.assertTrue(.25 <= z.exposure(b, f) <= 1.)
        for b, f in ((np.nan, .5), (.49, 0.), (1., 1.01), (.6, -1.)):
            with self.assertRaises(ValueError):
                z.exposure(b, f)

    def test_single_jump_only_counts_half(self):
        prices = np.ones((22, 6))
        prices[-1, :] = 2.
        scores = z.short_votes(prices, np.arange(1., 7.))
        self.assertEqual(scores["raw_all"], 1.)
        self.assertEqual(scores["confirmed_all"], .5)
        self.assertEqual(scores["confirmed_small"], .5)
        self.assertEqual(scores["uncertain"], 1.)

    def test_omission_against_exhaustive_calculation(self):
        rng = np.random.default_rng(834)
        for n in (10, 21, 42):
            x = rng.normal(0., .02, (n, 47))
            prices = np.exp(np.vstack([np.zeros(47), x.cumsum(axis=0)]))
            mv = rng.permutation(np.arange(1., 48.))
            score = z.short_votes(prices, mv)
            sums = np.stack([np.delete(x, i, axis=0).sum(axis=0) for i in range(n)])
            positive = (sums > 0).all(axis=0)
            negative = (sums < 0).all(axis=0)
            votes = positive + .5*(~positive & ~negative)
            self.assertAlmostEqual(score["confirmed_all"], votes.mean())
            self.assertAlmostEqual(score["confirmed_small"], votes[mv <= 10].mean())

    def test_future_quotes_and_ineligible_stocks_are_ignored(self):
        dates = pd.date_range("2020-01-01", periods=260)
        i = 252
        marks = np.exp(np.arange(len(dates))[:, None]*np.array([.002, -.003, .001, .002]))
        b = SimpleNamespace(dates=dates, marks=marks,
                            frames={"total_mv": pd.DataFrame(np.tile([1., 2., 3., 4.], (len(dates), 1)))})
        s = SimpleNamespace(index=i, date=dates[i], eligible=np.array([True, True, True, False]))
        stats = pd.DataFrame([dict(signal_date=s.date, dual=.8, tilt=.6, broad=.4, narrow=.5,
                                   small=1, eligible=3)])
        orig = z.augment(b, [s], stats)
        marks[i+1:] = np.nan
        marks[:, -1] = np.nan
        b.frames["total_mv"].iloc[i+1:] = np.nan
        pd.testing.assert_frame_equal(orig, z.augment(b, [s], stats))
        with self.assertRaises(ValueError):
            z.augment(b, [s], stats.assign(signal_date=dates[i+1]))

    def test_incomplete_price_or_cap_is_rejected(self):
        for value in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                z.short_votes(np.ones((22, 1)), np.array([value]))
            path = np.ones((22, 1))
            path[7] = value
            with self.assertRaises(ValueError):
                z.short_votes(path, np.ones(1))

    def test_old_floor_and_new_floor_do_not_mix(self):
        s = SimpleNamespace(index=0, eligible=np.ones(100, bool), volatility=np.ones(100))
        scores = {0: SimpleNamespace(scores={"tilt": np.arange(100.)})}
        for rule in z.RULES:
            spec, policy = z.settings(rule, 15)
            self.assertEqual(policy, "original")
            spec.update(confirmed_exposure={0: .25})
            args = (s, np.zeros(100, bool), spec, z.r.DEFAULT_CONFIG, None, scores)
            if rule == "dual":
                with self.assertRaises(ValueError):
                    z.r.allocation(*args)
            else:
                self.assertAlmostEqual(z.r.allocation(*args)[2].sum(), .25)
                spec["square_breadth"] = True
                with self.assertRaises(ValueError):
                    z.r.allocation(*args)
                spec.update(confirmed_exposure={0: .249}, square_breadth=False)
                with self.assertRaises(ValueError):
                    z.r.allocation(*args)


class EvaluationTests(TestCase):
    def test_partial_month_retains_its_return_but_not_a_month_vote(self):
        dates = pd.to_datetime(["2026-04-01", "2026-05-06", "2026-06-01", "2026-06-02"])
        prior = np.array([1., .95, 1., 1.1])
        nav = np.array([.95, 1., 1.1, 1.21])
        d = pd.DataFrame(dict(date=dates, prior=prior, nav=nav, return_net=nav/prior-1,
                              holdings=1, cash_before=0., cash=0., trading_cost=0.))
        t = pd.DataFrame(dict(turnover=[.3, .2, .1], max_participation=.02))
        row = z.st.account(d, t, True)
        self.assertAlmostEqual(row["positive_month_share"], .5)
        self.assertAlmostEqual(row["total_return"], .21)
        self.assertTrue(np.isnan(row["sharpe_rf0"]))
        self.assertEqual(row["observations"], 4)
        self.assertTrue(np.isnan(row["annualized_return"]))

    def test_archive_alignment_and_coverage(self):
        data = Path(__file__).resolve().parents[1]/"data"
        b, signals, prices = z.ec.early_inputs(data)
        self.assertEqual(len(signals), 60)
        self.assertEqual(len(set(b.codes)), 487)
        self.assertNotIn("300114.SZ", b.codes)
        self.assertIn("302132.SZ", b.codes)
        self.assertEqual(sum(s.eligible.sum() < 100 for s in signals), 22)
        self.assertEqual(min(s.eligible.sum() for s in signals), 10)
        self.assertEqual({b.dates[s.index+2] for s in signals}, set(prices))
        self.assertEqual(b.dates[signals[0].execute_index], pd.Timestamp("2011-01-04"))

    def test_matched_omissions_drop_two_months_or_one_year(self):
        dates = pd.date_range("2018-01-01", periods=96, freq="MS")
        q = pd.DataFrame(dict(date=dates, sample="course", days=20, cost_bps=15, market="sh",
                              exposure="dual", net_return=.01))
        alt = q.assign(exposure="confirmed")
        alt.loc[alt.date.isin(pd.to_datetime(["2022-04-01", "2024-01-01"])), "net_return"] = .15
        values = z.omissions(pd.concat([q, alt])).set_index("omitted")
        self.assertEqual(values.loc["two_shocks", "months"], 94)
        self.assertAlmostEqual(values.loc["two_shocks", "change"], 0.)
        self.assertTrue((values.drop("two_shocks").months == 84).all())
        self.assertGreater(values.loc["2022", "change"], 0.)
        with self.assertRaises(ValueError):
            z.omissions(pd.concat([q, alt.iloc[1:]]))

    def test_joint_wins_require_the_same_start_year(self):
        cases, rows = [], []
        for y in range(2018, 2024):
            key = dict(market="sh", cost_bps=15, start_year=y, sample="launch")
            cases.append(dict(key, net_change=(-1)**y, drawdown_change=(-1)**(y+1), tail_change=-.1,
                              matched_change=.1, turnover_change=-.1, cost_rate_change=-.1))
            rows.extend(dict(key, exposure=arm, sharpe_rf0=i) for i, arm in enumerate(z.RULES))
        summary = z.launches(pd.DataFrame(cases), pd.DataFrame(rows)).set_index("phase")
        self.assertEqual(summary.loc["all", "net_change_wins"], 3)
        self.assertEqual(summary.loc["all", "drawdown_change_wins"], 3)
        self.assertEqual(summary.loc["all", "net_drawdown_turnover_wins"], 0)
        self.assertEqual(summary.loc["all", "all_seven_wins"], 0)
        self.assertEqual(summary.loc[["0", "1", "2"], "windows"].sum(), 6)


class CashLimitTests(TestCase):
    def test_old_holdings_consume_the_available_buy_budget(self):
        shares, marks = np.array([2., 1.]), np.array([.2, .3])
        self.assertEqual(available_for_buys(shares, marks, .3, .5), 0.)
        self.assertAlmostEqual(available_for_buys(shares, marks, .3, .8), .1)
        self.assertAlmostEqual(available_for_buys(shares, marks, .3, 1.), .3)
        remaining = available_for_buys(np.array([1., 1.]), marks, .2, .8)
        self.assertAlmostEqual(remaining, .06)

    def test_paid_orders_cannot_use_unrealized_sales(self):
        rng = np.random.default_rng(61)
        for _ in range(100):
            x = rng.uniform(.01, .1, size=8)
            marks = rng.uniform(.7, 1., size=8)
            cash, target, fee = .6, rng.uniform(.25, 1.), .005
            value = x @ marks
            room = available_for_buys(x, marks, cash, target)
            buy = reserve_buy(np.ones(8), 1.2*marks, room, np.ones(8), fee)
            amount = buy.units @ buy.ceiling
            self.assertLessEqual(amount*(1+fee), room+1e-12)
            if value > target*(cash+value):
                self.assertEqual(amount, 0.)
            else:
                self.assertLessEqual((value+amount)/(value+cash-fee*amount), target+1e-12)

    def test_invalid_valuation_fails_closed(self):
        for price in [0., -1., np.nan, np.inf]:
            with self.assertRaises(ValueError):
                available_for_buys(np.ones(1), np.array([price]), 1., .7)
        for target in [-.01, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                available_for_buys(np.ones(1), np.ones(1), .5, target)
