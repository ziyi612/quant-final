"""持仓价值估计的可见时间、信号分解、费用和配额。"""
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import flow_study
import horizon as h
import horizon_study as study


def history():
    rows = []
    for year in range(2010, 2022):
        if year == 2015:
            continue
        for k in range(3):
            date = pd.Timestamp(year, 1+4*k, 2)
            gram = np.array([.4, .2, .4])
            effect = np.array([[.003, .006, .0001], [.015, .006, -.005], [.018, .006, .002]])
            gain = (effect+(year % 3-1)*.0003)*gram[:, None]
            rows.append(h.Moment(date, date+pd.Timedelta(days=85), ("main", "mid", "main")[k], 50, gram, gain))
    return rows


class Decomposition(TestCase):
    def test_sum_variance_orthogonality_and_units(self):
        rng = np.random.default_rng(112)
        size, adv, vol, score = rng.normal(size=(4, 800))
        group = np.arange(800) % 3
        x = h.separate(score, size, group, np.exp(adv), np.exp(vol))
        np.testing.assert_allclose(x.sum(1), (score-score.mean())/score.std(), atol=1.e-10)
        np.testing.assert_allclose(x.T@x, np.diag((x*x).sum(0)), atol=1.e-8)
        np.testing.assert_allclose(x[:, 2]@np.stack((adv, vol, size)).T, 0., atol=1.e-8)
        y = h.separate(2+score*6, size+15, group, 100*np.exp(adv), np.exp(vol)*.01)
        np.testing.assert_allclose(x, y, atol=1.e-9)
        np.testing.assert_allclose(x[:, 1:].T@(group == 1), 0., atol=1.e-8)

    def test_ties_and_single_board(self):
        n = 120
        fixed = np.ones(n)
        z = np.arange(n)
        x = h.separate(z, fixed, fixed, fixed, fixed)
        np.testing.assert_allclose(x[:, :2], 0., atol=1.e-10)
        self.assertAlmostEqual(x[:, 2].std(), 1.)
        with self.assertRaises(ValueError):
            h.separate(z, fixed, fixed, fixed*0., fixed)
        with self.assertRaises(ValueError):
            h.separate(z, fixed, fixed+3, fixed, fixed)

    def test_forward_segments_rebase_and_single_delisting(self):
        days = pd.bdate_range("2009-01-01", periods=80)
        p = np.ones((80, 5))
        p[1:, 0] = 2.
        p[22:, 0] = 2.2
        p[43:, 0] = 2.42
        p[64:, 0] = 2.2
        p[65:, :] = np.nan
        out = np.full(5, np.datetime64("NaT"), dtype="datetime64[D]")
        out[1] = days[35].date()
        b = SimpleNamespace(marks=p, out=out, dates=days)
        s = SimpleNamespace(index=0, date=days[0], execute_index=1)
        y = h.outcomes(b, s, np.arange(5))
        np.testing.assert_allclose(y[0], [.1, .1, -1/11], atol=1.e-9)
        np.testing.assert_allclose(y[1], [0., -.25, 0.])
        s.execute_index = 0
        with self.assertRaises(ValueError):
            h.outcomes(b, s, np.arange(5))


class HoldingTime(TestCase):
    def test_no_lookahead_or_overlap(self):
        items = history()
        boundary = pd.Timestamp("2019-01-01")
        pending = replace(items[0], date=boundary-pd.Timedelta(days=40), maturity=boundary, gain=np.ones((3, 3)))
        a, audit = h.fit(items, boundary)
        b, records = h.fit([*items, pending], boundary)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(records, audit)
        self.assertTrue(all(row["last_label"] < boundary for row in records))
        with self.assertRaises(ValueError):
            h.fit(items, pd.Timestamp(2021, 1, 1))
        early = replace(items[0], date=pd.Timestamp("2017-12-01"), maturity=pd.Timestamp("2018-02-01"))
        late = replace(items[1], date=pd.Timestamp("2018-12-01"), maturity=pd.Timestamp("2019-02-01"))
        train, held = h.training([*items, early, late], 2018)
        self.assertFalse(any(t.date.year == 2019 for t in held))
        self.assertFalse(any(t.date.year == 2019 and t.date.month == 1 for t in train))
        self.assertFalse(any(t.date == early.date for t in train))

    def test_years_and_calendars_get_equal_weight(self):
        src = history()
        a = src[0]
        b = replace(src[1], gain=a.gain*2)
        c = replace(src[3], gain=a.gain*4)
        x = h.average([a, b, c, replace(c, count=50_000), replace(b, count=20_000)])
        np.testing.assert_allclose(x[1], 2.75*a.gain)
        with self.assertRaises(ValueError):
            h.fit([a, b, c, c], pd.Timestamp(2019, 1, 1))

    def test_calibration_improves_held_year_mean_loss(self):
        rows = [r for r in history() if r.maturity.year < 2020]
        _, data = h.fit(rows, pd.Timestamp("2020-01-01"))
        weights = np.array([d["weight"] for d in data])
        self.assertTrue((weights >= 0.).all() and (weights <= 1.).all())
        self.assertGreater(weights[0], .9)
        losses = []
        for year in sorted({r.date.year for r in rows}):
            train, held = h.training(rows, year)
            base, full = h.coefficients(train)
            gram, gain = h.average(held)
            values = [base, full, base+(full-base)*weights]
            losses.append([np.sum(v**2*gram-2*v*gain, axis=0) for v in values])
        average = np.mean(losses, axis=0)
        self.assertTrue((average[2] <= np.minimum(*average[:2])+1.e-12).all())
        np.testing.assert_allclose(average[0]-average[2], [d["loss_reduction"] for d in data], atol=1.e-12)
        self.assertEqual(len(study.describe(rows)), 3*len(rows))

    def test_training_skips_excluded_labels(self):
        days = pd.bdate_range("2014-11-03", periods=90)
        s = SimpleNamespace(index=0, date=days[0], execute_index=1)
        b = SimpleNamespace(dates=days)
        self.assertEqual(list(h.historical((b, [s], [], {}, None), np.array([]))), [])

    def test_board_quota_and_next_alternative(self):
        means = np.array([14., 13., 9., 5., 4., 1., 0.])
        g = np.array([0, 0, 0, 1, 1, 2, 2])
        # 第一市场用满两个名额，其余市场的边际竞争者收益为 4 和 1。
        np.testing.assert_allclose(h.boundary_value(means, g, 4), [11., 11., 11., 2.5, 2.5, 2.5, 2.5])
        with self.assertRaises(ValueError):
            h.boundary_value(means, g, 1)

    def test_value_depends_on_later_months_and_is_bounded_by_fee(self):
        rng = np.random.default_rng(3)
        group = np.arange(90) % 3
        x = rng.normal(0., .003, (len(group), 3))
        value = h.continuation(x, group, 24, .001)
        self.assertGreater(value.max(), 0.)
        self.assertLess(value.min(), 0.)
        self.assertLessEqual(np.abs(value).max(), .001)
        x[:, 0] = 1.e6
        np.testing.assert_array_equal(value, h.continuation(x, group, 24, .001))
        np.testing.assert_array_equal(h.continuation(x, group, 24, 0.), 0.)
        with self.assertRaises(ValueError):
            h.continuation(x, group, 24, -.01)


@dataclass(frozen=True)
class Prediction:
    scores: dict


class Decisions(TestCase):
    def test_original_and_no_component_counterfactuals(self):
        ids = np.arange(108)
        group = ids % 3
        raw = np.column_stack((ids*1., -ids*.5, ids*.1))
        means = np.array([[.01, .002, .001], [0., .005, .008], [.005, .005, .005]])
        items = {1: (ids, raw, means)}
        b = SimpleNamespace(codes=np.arange(len(ids)+2))
        old = {1: Prediction({"net": np.zeros(len(b.codes))})}
        panel = (b, [], [], old, None)
        self.assertIs(h.update(panel, group, items, "guarded", 100000000, 15), panel)
        first = h.update(panel, group, items, "first", 100000000, 15)
        adjusted = h.update(panel, group, items, "horizon", 100000000, 0)
        np.testing.assert_array_equal(adjusted[3][1].scores["net"], first[3][1].scores["net"])
        restricted = h.update(panel, group, items, "without_size", 100000000, 0)
        np.testing.assert_allclose(restricted[3][1].scores["net"][ids], raw[:, 1:]@means[1:, 0])
        np.testing.assert_array_equal(old[1].scores["net"], 0.)
        np.testing.assert_array_equal(restricted[3][1].scores["net"][-2:], 0.)

    def test_simultaneous_pairs_and_missing_baseline(self):
        days = pd.date_range("2020-01-31", periods=12, freq="ME")
        rows = []
        for j, rule in enumerate(h.RULES):
            rows.append(pd.DataFrame(dict(date=days, sample="review", rule=rule, cost_bps=15, severe=False,
                                          nav=np.exp(np.arange(1, 13)*(.001*j)), interest=0., capital=100000000,
                                          start="2020-01-01", end="2020-12-31")))
        a = flow_study.intervals(pd.concat(rows), rules=h.RULES[1:], repetitions=200)
        self.assertEqual(list(a.rule), list(h.RULES[1:]))
        np.testing.assert_allclose(a.annual_log_gap, np.arange(1, 4)*.252, atol=1.e-12)
        with self.assertRaises(ArithmeticError):
            flow_study.intervals(pd.concat(rows[1:]), rules=h.RULES[1:], repetitions=200)
