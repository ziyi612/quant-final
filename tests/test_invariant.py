from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))


from types import SimpleNamespace
import invariant as inv


class InvariantTests(TestCase):
    def test_worst_state_solution_and_opposite_sign(self):
        cov = np.tile(np.eye(inv.DIM), (4, 1, 1))
        gain = np.zeros((4, inv.DIM))
        gain[:, 0] = [.01, .02, .03, .04]
        w, p, lower, upper = inv.solve(cov, gain)
        self.assertAlmostEqual(w[0], .005, places=9)
        np.testing.assert_allclose(w[1:], 0.)
        self.assertAlmostEqual(p[0], 1.)
        self.assertAlmostEqual(lower, upper, places=10)
        gain[2, 0] = -.1
        self.assertLess(np.linalg.norm(inv.solve(cov, gain)[0]), 1.e-9)
        cov[0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            inv.solve(cov, gain)

    def test_dual_bounds_and_permuted_states(self):
        rng = np.random.default_rng(346)
        x = rng.normal(size=(4, 31, inv.DIM))
        cov = x.transpose(0, 2, 1)@x/31.
        g = rng.normal(.003, .002, size=(4, inv.DIM))
        w, mix, worst, best = inv.solve(cov, g)
        value = g@w-.5*((cov+np.eye(inv.DIM))@w)@w
        self.assertAlmostEqual(value.min(), worst)
        self.assertTrue((mix >= 0.).all() and worst > 0.)
        self.assertLess(best-worst, 1.e-9)
        self.assertAlmostEqual(mix.sum(), 1.)
        perm = [1, 3, 0, 2]
        np.testing.assert_allclose(w, inv.solve(cov[perm], g[perm])[0], atol=1.e-8)

    def test_orthogonal_with_unequal_venue_counts(self):
        rng = np.random.default_rng(44)
        groups = np.repeat([0, 1, 2], [5, 2, 132])
        n = len(groups)
        z = rng.normal(size=(n, inv.DIM))
        score, size = rng.normal(size=(2, n))
        x, w, scale = inv.orthogonal(z, score, size, groups)
        np.testing.assert_allclose((np.vstack([score, size])*w)@x, 0., atol=1.e-10)
        ids = 5*groups+scale
        for i in np.unique(ids):
            take = ids == i
            np.testing.assert_allclose(x[take].mean(0), 0., atol=1.e-10)
            self.assertAlmostEqual(w[take].sum(), 1./len(set(ids)))

    def test_frozen_cutoff_and_unsettled_month(self):
        days = pd.date_range("2016-01-01", periods=48, freq="MS")
        x = [inv.Moment(d, d+pd.Timedelta(days=31), i % 4, np.eye(inv.DIM),
                        np.full(inv.DIM, .01)) for i, d in enumerate(days)]
        fit, info = inv.fit(x, pd.Timestamp("2019-09-30"))
        self.assertLess(info["last_label"], pd.Timestamp("2019-01-01"))
        self.assertEqual(info["months"], 35)
        extra = inv.Moment(days[-1], pd.Timestamp("2020-01-02"), 3, np.eye(inv.DIM), np.full(inv.DIM, 1.))
        a, b = (inv.fit(q, day) for q, day in [(x, pd.Timestamp("2020-02-01")),
                                              (x+[extra], pd.Timestamp("2026-06-01"))])
        self.assertEqual(a[1], b[1])
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_allclose(fit, .005, atol=1.e-10)
        with self.assertRaises(ValueError):
            inv.fit(x[:15], pd.Timestamp("2019-05-31"))
        with self.assertRaises(ValueError):
            inv.fit([x[0]]+x, pd.Timestamp("2021-02-28"))
        with self.assertRaises(ValueError):
            inv.fit([inv.replace(x[0], date=pd.Timestamp("2015-12-31"))]+x[1:], pd.Timestamp("2021-01-01"))

    def test_empty_state_neutral_forecast(self):
        days = pd.date_range("2016-01-01", periods=40, freq="MS")
        x = [inv.Moment(d, d+pd.Timedelta(days=20), i % 3, np.eye(inv.DIM),
                        np.full(inv.DIM, .01)) for i, d in enumerate(days)]
        today = pd.Timestamp("2021-06-30")
        np.testing.assert_array_equal(inv.fit(x, today)[0], 0.)
        np.testing.assert_allclose(inv.fit(x, today, pooled=True)[0], .005)

    def test_future_prices_never_enter_design(self):
        rng = np.random.default_rng(44)
        n = 80
        dates = pd.bdate_range("2017-01-01", periods=280)
        prices = np.exp(rng.normal(0., .01, size=(280, n)).cumsum(0))
        b = SimpleNamespace(dates=dates, marks=prices)
        s = SimpleNamespace(eligible=np.ones(n, bool), raw=rng.normal(size=(n, 4)),
                            adv=rng.uniform(5000., 30000., size=n), index=252, execute_index=253, date=dates[252])
        panel = (b, [s], [], {252: SimpleNamespace(scores={"net": rng.normal(size=n)})}, {})
        group = rng.integers(0, 3, size=n)
        fiscal = rng.normal(size=(n, 3))
        a = inv.design(panel, group, s, fiscal)
        prices[253:] = np.nan
        for first, second in zip(a, inv.design(panel, group, s, fiscal), strict=True):
            np.testing.assert_array_equal(first, second)
