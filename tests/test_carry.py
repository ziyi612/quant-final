"""不拼接两段净值，分时数据源切换的边界检查。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

from bar_average import Pricing
from bar_inputs import Tape
import carry_inputs as source
import carry_study as carry
from depth_inputs import Capacity
import portfolio_attribution as pnl


def pricing(days, symbols, values):
    n = len(days)*len(symbols)
    bars = np.zeros((n, 48, 3), np.uint32)
    bars[:, :, 0] = 1100
    bars[:, :, 1] = 1000
    bars[:, :, 2] = 500
    tape = Tape(days, np.array(symbols), np.array(values, np.int32), np.zeros(n, bool), bars)
    return Pricing(tape, np.tile(np.array(values, np.uint16)[:, None], (1, 48)))


def limits(days, symbols, values):
    a = np.array(values, np.uint32)
    return Capacity(days, np.array(symbols), np.ones(len(values), np.int32), np.column_stack([a, a*5]))


class Switch(TestCase):
    def test_sparse_calendar_does_not_fabricate_quotes(self):
        days = pd.bdate_range("2020-01-02", periods=3)
        sparse = pricing(days[[0, 2]], ["a"], [11, 12])
        from dataclasses import replace
        sparse.tape = replace(sparse.tape, index=np.array([0, 1], dtype=np.uint32))
        aligned = source.align_prices(sparse, days)
        self.assertTrue(aligned.tape.dates.equals(days))
        self.assertEqual(aligned.tape.lookup(2, np.array([0]))[0].item(), 12)
        with self.assertRaisesRegex(ValueError, "Uncovered orders"):
            aligned.tape.lookup(1, np.array([0]))
        with self.assertRaises(ValueError):
            source.align_prices(sparse, days[:2])

    def test_boundary_and_different_ordering(self):
        first = pd.DatetimeIndex(["2021-12-31"])
        second = pd.DatetimeIndex(["2022-01-04"])
        q = source.Prices(pricing(first, ["c", "a"], [11, 12]), pricing(second, ["b", "a"], [14, 13]))
        np.testing.assert_array_equal(q.codes, ["a", "b", "c"])
        np.testing.assert_array_equal(q.lookup(0, np.array([0, 2]))[0], [12, 11])
        p, _, bars = q.lookup(1, np.array([0, 1]))
        np.testing.assert_array_equal(p, [13, 14])
        quotes = q(1, np.array([0, 1]), np.array([True, False]), bars,
                   np.ones((2, 48)), np.zeros((2, 48)))
        np.testing.assert_array_equal(quotes[:, 0], [1006, 1007])
        self.assertEqual(q.summary()["filled_intervals"], 96)
        q.reset()
        self.assertEqual(q.count, 0)
        for day, column in [(0, 1), (1, 2), (-1, 2), (2, 0), (0, -1)]:
            with self.assertRaises(ValueError):
                q.lookup(day, np.array([column]))
        with self.assertRaises(ValueError):
            source.calendar(first, first)

    def test_cross_year_exit_and_warm_up(self):
        days = pd.bdate_range("2021-12-29", periods=6)
        before = limits(days[:3], ["b"], [4, 5, 6])
        prior = limits(days[1:3], ["a"], [7, 8])
        later = limits(days[3:], ["a", "b"], [11, 12, 13, 14, 15, 16])
        history = source.Limits(before, prior, later)
        rows = np.arange(1, 6)[:, None]
        _, qty = history.lookup(rows, np.array([1, 0]), "one")
        np.testing.assert_array_equal(qty, [[5, 7], [6, 8], [12, 11], [14, 13], [16, 15]])
        np.testing.assert_array_equal(history.lookup(rows, np.array([1, 0]), "five")[1], qty*5)
        with self.assertRaises(ValueError):
            history.lookup(np.array([0]), np.array([0]), "one")
        with self.assertRaises(ValueError):
            source.Limits(before, before, later)
        with self.assertRaises(ValueError):
            source.Limits(before, limits(days[:2], ["a"], [1, 2]), later)

    def test_market_coverage_and_experiments(self):
        prior, files = source.sources(ROOT/"data")
        self.assertEqual(len(prior), len(files))
        self.assertEqual(len(prior), 304)
        jobs = [job for k in carry.past_study.accounts() if k[0].endswith("bridge") for job in carry.jobs(k)]
        self.assertEqual([j[0] for j in jobs].count("no_gold"), 1)
        self.assertEqual(sum(len(list(carry.scenarios(j))) for j in jobs), 88)
        self.assertEqual(sum(len(list(carry.scenarios(j, True))) for j in jobs), 6)
        with self.assertRaises(ValueError):
            list(carry.jobs(("review", "2022-01-01", "2025-12-31", 100_000_000, 15, False)))
        with self.assertRaises(ValueError):
            carry.run(ROOT/"data", None, primary=True, pack=True)


class MatchedAccounts(TestCase):
    def test_funding_only_changes_cash_pnl(self):
        days = pd.bdate_range("2020-01-01", periods=4)
        legs = pd.DataFrame(0., index=days, columns=pnl.LEGS)
        legs["market"] = [.01, .005, -.03, .02]
        legs["net"] = legs.market
        base = pd.DataFrame(dict(nav=(1.+legs.net).cumprod(), interest=0.), index=days)
        paid = base.assign(interest=[0., -.0001, .0001, .0001])
        result = carry.contributions(legs, base, paid)
        prior = (paid.nav+paid.interest).shift(fill_value=1.)
        np.testing.assert_allclose(result.repo*prior, [0., -.0001, .0002, 0.], atol=1.e-14)
        np.testing.assert_allclose(result.market*prior, legs.market*base.nav.shift(fill_value=1.))
        np.testing.assert_allclose((1.+result.net).cumprod(), paid.nav+paid.interest)
        with self.assertRaises(ValueError):
            carry.contributions(legs, base, paid.assign(nav=0.))

    def test_paired_growth_uses_continuous_capital(self):
        days = pd.bdate_range("2020-01-02", "2025-12-31")
        meta = dict(zip(carry.BASE, carry.PRIMARY, strict=True))
        paths, exits, scores = [], [], []
        for rule, rate, left in (("guarded", .0001, .1), ("depth", .0002, .05)):
            key = dict(meta, rule=rule)
            nav = np.exp(np.arange(1, len(days)+1)*rate)
            paths.append(pd.DataFrame(dict(date=days, nav=nav, interest=0., surplus=0., **key)))
            exits.append(pd.DataFrame(dict(date=days[:-5], day5=left, **key)))
            scores.append(dict(**key, observations=len(days), total_return=nav[-1]-1., unsold=left,
                               unsold_peak=left, unsold_share=left, annualized_return=np.expm1(252*rate),
                               sharpe_rf0=1., max_drawdown=0., worst_5pct_loss=0., mean_turnover=.1,
                               gold_weight=.1, two_fraction=1., small_fraction=.8))
        daily = pd.concat(paths, ignore_index=True)
        stock = pd.concat(exits, ignore_index=True)
        accounts = pd.DataFrame(scores)
        stats, years = carry.comparison(daily, stock, accounts, repetitions=100)
        self.assertEqual(len(stats), 1)
        self.assertEqual(len(years), 12)
        self.assertAlmostEqual(stats.annual_log.iat[0], .0252)
        self.assertAlmostEqual(stats.liquidity.iat[0], .05)
        self.assertEqual(stats.positive_years.iat[0], 6)
        with self.assertRaises(ValueError):
            carry.comparison(daily, stock.iloc[1:], accounts, repetitions=100)
