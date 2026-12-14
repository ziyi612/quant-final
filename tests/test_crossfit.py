"""用合成面板检验跨公司和时间隔离，不读取市场回测结果。"""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import crossfit as cf
import crossfit_effects as effects
import crossfit_study as study
import resilience_study as base


def months(n=26):
    rng = np.random.default_rng(205)
    history = []
    for i in range(n):
        t = pd.Timestamp("2015-01-01")+pd.DateOffset(months=i)
        groups = np.arange(180+3*i) % 3
        x = rng.uniform(-.5, .5, (len(groups), len(cf.FEATURES))).astype(np.float32)
        case = cf.Sample(t, groups, x)
        r = .04*x[:, 0]+rng.normal(0, .03, len(groups))
        history.append(cf.Label(case, t+pd.Timedelta(days=28), r, np.minimum(0, r)-.015))
    return history


class CrossfitTests(TestCase):
    def test_assignment_stable(self):
        codes = np.array(["600011.SH", "003010.SZ", "300805.SZ", "688001.SH"])
        groups = cf.group_codes(codes)
        np.testing.assert_array_equal(cf.group_codes(codes[::-1]), groups[::-1])
        self.assertTrue(np.isin(groups, [0, 1, 2]).all())
        self.assertGreater(len(np.unique(groups)), 1)

    def test_exclude_before_ranking_or_centering(self):
        h = months()
        baseline = cf.design(h, 1, cf.FREEZE)
        for a in h:
            drop = a.case.groups == 1
            a.case.x[drop] = np.nan
            a.returns[drop] = np.nan
            a.worst[drop] = np.nan
        altered = cf.design(h, 1, cf.FREEZE)
        for x, y in zip(baseline, altered, strict=True):
            np.testing.assert_array_equal(x, y)
        with self.assertRaises(ValueError):
            cf.design(h, 0, cf.FREEZE)

    def test_monthly_mass_and_no_extra_weight_for_larger_universe(self):
        h = months()
        x, y, w, days = cf.design(h, 0, cf.FREEZE)
        self.assertEqual(len(x), len(y))
        self.assertAlmostEqual(w.mean(), 1.)
        sizes = [np.count_nonzero(a.case.groups != 0) for a in h]
        self.assertEqual(len(days), len(h))
        mass = np.add.reduceat(w, np.r_[0, np.cumsum(sizes)[:-1]])
        np.testing.assert_allclose(mass, w.sum()/len(h))
        self.assertAlmostEqual(w@y, 0., places=9)

    def test_maturing_today_excluded(self):
        h = months()
        x, y, w, days = cf.design(h, 2, cf.FREEZE)
        for k in (0, 1, 1200):
            future = replace(h[-1], known=cf.FREEZE+pd.Timedelta(days=k))
            xx, yy, ww, dd = cf.design(h+[future], 2, cf.FREEZE)
            np.testing.assert_array_equal(xx, x)
            np.testing.assert_array_equal(yy, y)
            np.testing.assert_array_equal(ww, w)
            self.assertEqual(dd, days)
        for invalid in (cf.FREEZE+pd.DateOffset(years=1), cf.FREEZE-pd.Timedelta(days=1)):
            with self.assertRaises(ValueError):
                cf.design(h, 2, invalid)
        with self.assertRaises(ValueError):
            cf.design(h+h[:1], 2, cf.FREEZE)
        with self.assertRaises(ValueError):
            cf.design(h[:23], 2, cf.FREEZE)

    def test_frozen_model_does_not_refit_or_see_later_cases(self):
        learner = cf.Learner()
        learner.history = months()
        a = replace(learner.history[-1].case, date=pd.Timestamp("2020-01-02"))
        b = replace(a, date=pd.Timestamp("2025-12-12"))
        one = learner.predict([a])[a.date]
        learner.history.clear()
        two = learner.predict([b, a])
        self.assertEqual(len(learner.fits), 3)
        np.testing.assert_array_equal(one, two[b.date])
        np.testing.assert_array_equal(one, two[a.date])
        self.assertGreater(one.std(), 0)
        with self.assertRaises(ValueError):
            learner.predict([a, a])

    def test_entry_close_label_and_delisting(self):
        dates = pd.bdate_range("2019-02-01", periods=24)
        b = SimpleNamespace(dates=dates, marks=np.ones((24, 3)),
                            out=np.array(["NaT", "2019-02-11", "NaT"], dtype="datetime64[D]"))
        s = SimpleNamespace(index=0, date=dates[0], eligible=np.ones(3, bool))
        a = cf.Sample(dates[0], np.arange(3), np.zeros((3, len(cf.FEATURES))))
        b.marks[0] = 2.
        b.marks[7, 0] = .9
        b.marks[22, 0] = 1.1
        b.marks[23] = 10.
        result = cf.label(b, s, a)
        self.assertEqual(result.known, dates[22])
        np.testing.assert_allclose(result.returns, [.1, -1., 0.])
        np.testing.assert_allclose(result.worst, [-.1, -1., 0.])
        b.dates = pd.bdate_range("2019-12-20", periods=24)
        self.assertIsNone(cf.label(b, s, a))

    def test_later_price_cannot_change_features(self):
        rng = np.random.default_rng(909)
        n = 100
        days = pd.bdate_range("2018-01-01", periods=260)
        b = SimpleNamespace(marks=np.exp(rng.normal(0, .03, (260, n))), dates=days)
        s = SimpleNamespace(eligible=np.ones(n, bool), date=days[252], index=252, execute_index=253,
                            raw=rng.normal(size=(n, 4)), adv=np.ones(n))
        source = SimpleNamespace(features={252: np.full((n, 3), np.nan)},
                                 secondary={252: rng.normal(size=(n, 5))})
        one = cf.sample(b, s, source, np.arange(n) % 3)
        b.marks[253:] = np.nan
        two = cf.sample(b, s, source, np.arange(n) % 3)
        np.testing.assert_array_equal(one.x, two.x)
        self.assertTrue(np.isfinite(one.x).all())
        self.assertEqual(one.x.shape, (n, 27))
        np.testing.assert_array_equal(one.x[:, 6:9], 0.)

    def test_audit_dates_and_issuer_counts(self):
        x = pd.DataFrame(dict(signal_date=pd.to_datetime(["2023-06-05"]), year=2020,
                              calendar="regular", eligible=6, group0=1, group1=3, group2=2))
        m = pd.DataFrame(dict(year=2020, excluded=[0, 1, 2], first_known=pd.Timestamp("2005-05-01"),
                              last_known=cf.FREEZE-pd.Timedelta(days=1), boundary=cf.FREEZE, months=100))
        self.assertEqual(study.audit_models(x, m)["models"], 3)
        with self.assertRaises(ValueError):
            study.audit_models(x.assign(group1=2), m)
        with self.assertRaises(ValueError):
            study.audit_models(x, m.assign(last_known=cf.FREEZE))
        with self.assertRaises(ValueError):
            study.audit_models(x, m.iloc[:2])

    def test_interaction_attribution(self):
        values = {(a, b, c): 3*a+2*b+10*a*b+6*a*b*c for a, b, c in effects.COMBINATIONS}
        actual = effects.shapley(values)
        np.testing.assert_allclose([actual[k] for k in effects.LEGS], [10., 9., 2.])
        del values[True, True, True]
        with self.assertRaises(ValueError):
            effects.shapley(values)

    def test_predeclared_partitions(self):
        cases = [(title, fee, severe) for sample in study.ORDER[1:]
                 for title, _, _ in base.scenarios(sample, trial="crossfit")
                 for _, fee, severe in base.cases(title)]
        self.assertEqual(len(cases), 23)
        self.assertEqual({fee for _, fee, _ in cases}, {5})
        self.assertEqual(sum(title == "frozen" for title, _, _ in cases), 2)
        self.assertNotIn("crisis", {title for title, _, _ in cases})
