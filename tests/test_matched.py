"""同类替换、相对风险收缩及错日日历的独立小算例。"""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import balanced_study as study
import fourth
import matched


class SubstitutionTests(TestCase):
    def test_same_board_size_and_volatility(self):
        rng = np.random.default_rng(5401)
        n = 1200
        live = rng.random(n) < .8
        market = rng.integers(0, 3, n)
        size, vol = rng.random((2, n))
        groups = matched.strata(live, market, size, vol)
        self.assertTrue((groups[~live] == -1).all())
        order = np.flatnonzero(live)[np.argsort(-size[live])]
        np.testing.assert_array_equal((groups[order]//2) % 20, np.arange(len(order))*20//len(order))
        np.testing.assert_array_equal(groups[live]//40, market[live])
        for j in np.unique(groups[live]//2):
            members = np.flatnonzero((groups//2) == j)
            self.assertLessEqual(abs((groups[members] % 2).sum()*2-len(members)), 1)
            by_vol = members[np.argsort(vol[members])]
            self.assertTrue((np.diff(groups[by_vol]) >= 0).all())
        original = rng.choice(order, 100, replace=False)
        score, evidence = rng.normal(size=(2, n))
        held = rng.random(n) < .1
        choice = matched.choose(original, groups, score, held, .0015, evidence)
        priority = score+score[live].std()*evidence+.003*held
        self.assertEqual(len(set(choice)), 100)
        np.testing.assert_array_equal(groups[choice], groups[original])
        self.assertGreater(priority[choice].sum(), priority[original].sum())
        for k in np.unique(groups[choice]):
            names = np.flatnonzero(groups == k)
            ranked = names[np.argsort(-priority[names])]
            inside = choice[groups[choice] == k]
            np.testing.assert_array_equal(inside, ranked[:len(inside)])

    def test_fee_is_counted_once(self):
        groups = np.array([3, 3, -1])
        score = np.array([0., .01, .1])
        held = np.array([True, False, False])
        # 辅助信号令第二只比第一只多 1.5%，买卖两端合计费用决定是否替换。
        info = np.array([0., 1., np.nan])
        for fee, expected in ((.0074, 1), (.0076, 0)):
            pick = matched.choose(np.array([0]), groups, score, held, fee, info)
            np.testing.assert_array_equal(pick, [expected])

    def test_no_signal_preserves_choice_and_rejects_ineligible(self):
        held = np.zeros(4, bool)
        score = np.arange(4.)
        groups = np.array([1, 1, -1, 1])
        start = np.array([1])
        for a, b in ((score, score*0), (score*0, score)):
            choice = matched.choose(start, groups, a, held, 0., b)
            np.testing.assert_array_equal(choice, start)
        for bad in ([2], [1, 1], [-1], [4]):
            with self.assertRaises(ValueError):
                matched.choose(np.array(bad), groups, score, held, 0., score)

    def test_duplicate_scores_do_not_depend_on_storage_order(self):
        symbols = np.array(list("ABCDEFGH"))
        scores = np.zeros(8)
        live = np.ones(8, bool)
        held = np.array([False]*7+[True])
        market = np.array([0]*4+[1]*4)
        risk = np.array([.5, .4, .1, .1, .2, .1, .3, .8])
        for order in (np.arange(8), np.arange(8)[::-1], np.array([2, 5, 0, 6, 7, 1, 3, 4])):
            selected = matched.break_ties(scores[order], live[order], held[order], 4, market[order], .0015,
                                          risk[order], symbols[order])
            self.assertEqual(set(symbols[order[selected]]), set("HCDF"))

    def test_unseen_issuers_and_future_prices_do_not_enter(self):
        rng = np.random.default_rng(982)
        marks = np.exp(np.cumsum(rng.normal(0., .01, (265, 8)), axis=0))
        b = SimpleNamespace(marks=marks, dates=pd.bdate_range("2010-01-01", periods=len(marks)))
        s = SimpleNamespace(index=255, date=b.dates[255], eligible=np.arange(8) < 7)
        inputs = SimpleNamespace(features={255: rng.normal(size=(7, 3))},
                                 secondary={255: rng.normal(size=(7, 5))})
        costs = {255: rng.normal(size=(7, 2))}
        panel = b, [s], []
        got = matched.observations(panel, inputs, costs)[255]
        b.marks[256:] = np.nan
        b.marks[:, -1] = np.nan
        alt = matched.observations(panel, inputs, costs)[255]
        np.testing.assert_array_equal(got.volatility, alt.volatility)
        np.testing.assert_array_equal(got.evidence, alt.evidence)
        self.assertTrue(np.isnan(got.evidence[-1]))
        costs[255] *= -1.
        changed = matched.observations(panel, inputs, costs)[255]
        np.testing.assert_array_equal(got.without_cost, changed.without_cost)
        self.assertFalse(np.allclose(got.evidence[:-1], changed.evidence[:-1]))


class DrawdownTests(TestCase):
    def test_initial_and_compound_loss(self):
        self.assertAlmostEqual(matched.drawdown(np.array([-.2, .3, -.1])), .2)
        self.assertAlmostEqual(matched.drawdown(np.array([.5, -.2, -.1, .3])), .28)
        for x in ([-1.], [], [np.nan]):
            with self.assertRaises(ValueError):
                matched.drawdown(np.array(x))

    def test_two_distinct_horizons(self):
        p, q = np.zeros((2, 252))
        p[[0, 1, -1]] = [-.3, 1., -.2]
        q[[0, 1, -1]] = [-.15, 1., -.05]
        stats = matched.relative_loss(p, q)
        self.assertAlmostEqual(stats["relative_scale"], 1./3.)
        self.assertAlmostEqual(matched.relative_loss(q, p)["relative_scale"], 1.)
        self.assertEqual(matched.relative_loss(p*0., q*0.)["relative_scale"], 1.)
        self.assertTrue(0 < matched.relative_loss(p, q*0.)["relative_scale"] < 1)
        with self.assertRaises(ValueError):
            matched.relative_loss(p[1:], q)

    def test_target_uses_only_as_of_stocks(self):
        p = np.ones((253, 5))
        p[-1] = [.8, 1., .2, .7, .3]
        s = SimpleNamespace(index=252, eligible=np.array([True, True, False, False, False]))
        target = np.array([.5, 0., 0., 0., 0.])
        new, info = matched.limit(s, p, target)
        np.testing.assert_allclose(new, [.25, 0., 0., 0., 0.])
        self.assertAlmostEqual(info["market_loss63"], .1)
        self.assertAlmostEqual(info["portfolio_loss252"], .2)
        self.assertAlmostEqual(target.sum(), .5)
        with self.assertRaises(ValueError):
            matched.limit(s, p[:-1], target)
        with self.assertRaises(ValueError):
            matched.limit(s, p, np.roll(target, 2))


class CalendarTests(TestCase):
    def test_jitter_is_known_before_trading(self):
        days = pd.bdate_range("2014-01-01", "2025-12-31")
        dates = days[fourth.months(days, variant="jitter")]
        self.assertEqual(len(dates), 119)
        for d in dates:
            key = sha256(d.strftime("%Y-%m").encode("ascii")).hexdigest()
            expected = (2, 3, 5, 7, 9, 10)[int(key, 16) % 6]
            self.assertEqual(d, days[days.to_period("M") == d.to_period("M")][expected-1])
        for name in ("sixth", "eighth", "late"):
            self.assertFalse(set(dates) & set(days[fourth.months(days, variant=name)]))

    def test_scenarios_and_ablation_coverage(self):
        jobs = [j for sample in study.calendars("matched") for j in study.jobs(sample, rule="matched")]
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual(sum(j[0].startswith("jitter") for j in jobs), 3)
        self.assertTrue(all(j[2] < "2026" for j in jobs))
        for name in ("no_basis", "unsplit", "ten_bins", "forty_bins", "no_relative_limit",
                     "no_substitution", "calibration_only", "prior", "no_gold", "no_etf"):
            self.assertEqual(sum(j[0] == name for j in jobs), 2)
