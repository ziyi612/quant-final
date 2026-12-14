"""历史联动、持有期和触发计划的独立对照。"""
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
from adaptive import centered_rank
import links
import peer_panels as pp


class NetworkTests(TestCase):
    def test_neighbor_matrix(self):
        r = np.random.default_rng(11).normal(size=(231, 23))
        w = links.links(r).toarray()
        z = np.clip((r-r.mean(0))/(r.std(0)+1e-10), -3., 3.)
        corr = np.corrcoef(z.T)
        for i in range(r.shape[1]):
            v = np.zeros(len(corr))
            idx = [j for j in np.argsort(-corr[i]) if j != i and corr[i, j] > 0][:5]
            v[idx] = corr[i, idx]
            if idx:
                v /= v.sum()
            np.testing.assert_allclose(v, w[i], atol=1e-13)

    def test_zero_and_tied_neighbors(self):
        r = np.tile(np.arange(231)[:, None], (1, 10))
        a = links.links(r).toarray()
        np.testing.assert_allclose(a, (1-np.eye(10))/9)
        self.assertEqual(links.links(np.zeros((231, 6))).nnz, 0)
        for v in links.features(np.ones((253, 1))):
            np.testing.assert_array_equal(v, np.zeros(1))
        with self.assertRaises(ValueError):
            links.features(np.ones((252, 3)))

    def test_graph_estimation_excludes_recent_month(self):
        p = np.exp(np.random.default_rng(99).normal(0, .01, (253, 15)).cumsum(0))
        q = p.copy()
        q[-21:, 0] *= .1
        with patch.object(links, "links", wraps=links.links) as fit:
            original = links.overlay(p)
            changed = links.overlay(q)
            a, b = [args[0][0] for args in fit.call_args_list]
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(original, changed))
        np.testing.assert_allclose(original, links.overlay(p[:, ::-1])[::-1], atol=1e-11)

    def test_spreads(self):
        p = np.exp(np.random.default_rng(22).normal(0, .01, (253, 16)).cumsum(0))
        r = np.diff(np.log(p), axis=0)
        r -= np.median(r, axis=1)[:, None]
        w = links.links(r[:-21]).toarray()
        v = np.array([r[:, i]-r@row for i, row in enumerate(w)]).T
        a = centered_rank(-v[-5:].sum(0)/(v[:-21].std(0)+1e-8))
        b = centered_rank(-v[-63:].std(0))
        np.testing.assert_allclose(links.overlay(p), (a+b)/2)

    def test_tied_cutoff(self):
        scores = np.array([1, 1, 1, 2, -1, -1])
        np.testing.assert_allclose(pp.allocate(scores), [1/6, 1/6, 1/6, .5, 0., 0.])
        np.testing.assert_allclose(pp.allocate(np.zeros(44)), np.ones(44)/44)

    def test_outcome_does_not_filter_eligibility(self):
        days = pd.bdate_range("2000-01-03", periods=350)
        marks = np.exp(np.random.default_rng(54).normal(0, .01, (350, 50)).cumsum(0))
        data = dict(marks=marks, amount=np.ones_like(marks), dates=days, codes=np.arange(50))
        orig = next(pp.observations(data, "fake"))
        i, j = [days.get_loc(orig[k].iat[0]) for k in ("entry", "exit")]
        data["amount"][i, 0] = 0
        data["amount"][j, 1] = 0
        marks[i:, 1:] *= .4
        changed = next(pp.observations(data, "fake"))
        pd.testing.assert_frame_equal(orig[list(pp.FEATURES)], changed[list(pp.FEATURES)])
        self.assertEqual(changed.ret.iat[0], 0)
        self.assertFalse(changed.bought.iat[0])
        self.assertTrue(changed.blocked.iat[1])
        np.testing.assert_allclose(changed.ret.iat[2], marks[j, 2]/marks[i, 2]-1)

    def test_reconstructed_universe(self):
        data = ROOT/"data"
        frame = pp.read(data/"peer_panels.npz")
        df = pd.DataFrame(pp.baskets(frame))
        only = df[df.rule.eq("all")]
        small = only[only.market.eq("us_pre1980")]
        self.assertEqual(len(small), 25)
        self.assertTrue(small["count"].between(25, 34).all())
        self.assertLess(small["exit"].max(), pd.Timestamp("1980-01-01"))
        original = pd.concat([pp.global_check.read(data), pp.extra_global.read(data)])
        join = original[~original.gaps].merge(
            only, on=["date", "entry", "exit", "market", "count"], suffixes=("_ref", ""), validate="one_to_one")
        self.assertEqual(len(join), 702)
        np.testing.assert_allclose(join[["gross", "zero", "blocked"]], join[["ret", "ret_zero", "blocked_ref"]],
                                   rtol=0, atol=1e-12)
        summary = pp.checks(df)
        self.assertEqual(len(summary), 18)
        self.assertEqual(set(summary.cost_bps), {5})

    def test_future_marks_and_base_scores(self):
        from types import SimpleNamespace
        import neighbors
        from adaptive import Forecast

        dates = pd.bdate_range("2018-01-01", periods=300)
        market = SimpleNamespace(dates=dates, marks=np.exp(
            np.random.default_rng(10).normal(0, .01, (300, 20)).cumsum(0)))
        def signal(i):
            return SimpleNamespace(date=dates[i], index=i, eligible=np.arange(20) < 15)
        a, b = signal(256), signal(265)
        forecasts = {s.index: Forecast({"tilt": np.zeros(20), "pressure": np.ones(20)}, {}, 1.) for s in (a, b)}
        panels = [(market, [a], [b], forecasts, {})]
        stats = pd.DataFrame(dict(ordered=[1., .75]), index=[a.date, b.date])
        baseline = neighbors.enrich(panels, stats)[0][0][3]
        market.marks[a.index+1:, 1] *= .02
        market.marks[:, 16] *= 100.
        other = neighbors.enrich(panels, stats)[0][0][3]
        self.assertEqual(set(other), {a.index, b.index})
        np.testing.assert_array_equal(forecasts[a.index].scores["tilt"], np.zeros(20))
        for key in ("tilt", "pressure"):
            np.testing.assert_array_equal(baseline[a.index].scores[key], other[a.index].scores[key])
            np.testing.assert_array_equal(other[a.index].scores[key][15:], forecasts[a.index].scores[key][15:])
        np.testing.assert_allclose(other[a.index].scores["pressure"]-other[a.index].scores["tilt"], 1.)
