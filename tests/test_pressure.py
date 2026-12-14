"""回归与边界检验。无需联网、原始日线或 2026 年收益文件。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import midmonth
import pressure as pr
import pressure_study as ps
import price_probes as pc
import research as r


class PressureTests(TestCase):
    def test_history_known_at_signal(self):
        rng = np.random.default_rng(25)
        width = rng.uniform(.01, .2, (200, 6))
        body = width*rng.uniform(-1, 1, width.shape)
        f = pr.screens(body, width, [125, 148])
        body[149:] *= -1
        width[149:] = .5
        np.testing.assert_array_equal(f, pr.screens(body, width, [125, 148]))
        np.testing.assert_allclose(f[0, 0], (body[63:126]/width[63:126]).mean(0))
        np.testing.assert_allclose(f[0, 1], -width[:126].std(0)/(width[:126].mean(0)+1.e-8))
        with self.assertRaises(ValueError):
            pr.screens(body, width, [124])

    def test_zero_range_and_missing(self):
        body = np.ones((126, 4))
        width = np.full((126, 4), 2.)
        width[-1, 0] = body[-1, 0] = 0
        body[-32:, 1] = np.nan
        width[:, 2] = body[:, 2] = 0.
        x = pr.features(body, width)
        self.assertAlmostEqual(x[0, 0], 31/63)
        self.assertTrue(np.isnan(x[:, 1:3]).all())
        np.testing.assert_allclose(x[:, 3], [.5, 0.])
        np.testing.assert_array_equal(pr.conviction(x)[1:3], 0.)

    def test_bottleneck_and_small_universe(self):
        x = np.array([[1., 2., 3., 4.], [4., 2., 3., 1.]])
        z = pr.conviction(x)
        self.assertAlmostEqual(z[0], z[-1])
        self.assertGreater(z[2], z[1])
        base = np.linspace(-1, 1, 4)
        use = np.ones(4, dtype=bool)
        np.testing.assert_array_equal(pr.overlay(x, use, base), base)
        np.testing.assert_allclose(pr.overlay(x, use, base, 2), base+z/16)
        self.assertEqual(pr.exposure(.25), .25)
        self.assertEqual(pr.exposure(1.), .98)
        with self.assertRaises(ValueError):
            pr.exposure(1.1)

    def test_retention_uses_prior_capital_and_only_eligible(self):
        s = SimpleNamespace(index=0, eligible=np.array([True, True, False]),
                            adv=np.array([1_000_000., 2_000_000., np.nan]))
        scores = dict(tilt=np.array([3., 1., 9.]), pressure=np.array([2., 2., 9.]))
        fs = {0: SimpleNamespace(scores=scores)}
        cfg = dict(r.DEFAULT_CONFIG)
        spec = dict(holdings=2, risk_budget="regime", model="pressure", initial_capital=100_000_000,
                    confirmed_exposure={0: 1.})
        held = np.array([True, False, False])
        for nav, rate in ((1., 1.), (2., .5), (3., 0.)):
            z, amount = pr.retain(s, held, fs, spec, cfg, nav)
            np.testing.assert_allclose(z, scores["tilt"] + rate*np.array([-.875, 1., 0.]))
            self.assertAlmostEqual(amount, 1-.02*rate)
        s.eligible[1] = False
        spec["holdings"] = 100
        self.assertEqual(pr.retain(s, held, fs, spec, cfg, 1.)[1], .98)
        with self.assertRaises(ValueError):
            pr.retain(s, held, fs, spec, cfg, 0)

    def test_cutoff_and_calendar(self):
        for market in ("sh", "sz", "chinext"):
            for _, a, b in ps.periods(market, "regular"):
                self.assertLessEqual(a, b)
                self.assertLessEqual(b, "2025-12-31")
        with self.assertRaises(ValueError):
            ps.signals(SimpleNamespace(dates=pd.DatetimeIndex(["2026-01-05"])), [], None)
        data = ROOT/"data"
        dates = pd.DatetimeIndex(midmonth.calendar_data(data, True)[0])
        ix = midmonth.months(dates, early=True)
        self.assertEqual(len(ix), 131)
        self.assertEqual(dates[ix[0]], pd.Timestamp("2005-02-16"))
        first = np.flatnonzero(~dates.to_period("M").duplicated())
        np.testing.assert_array_equal(ix, first[-131:]+4)

    def test_every_input_snapshot(self):
        data = ROOT/"data"
        with np.load(data/"pressure.npz", allow_pickle=False) as f:
            for key, dates, codes, ix in pr.panels(data):
                self.assertEqual(f[key].shape, (len(ix), 2, len(codes)))
                np.testing.assert_array_equal(f[key+"_days"], dates[ix].to_numpy("datetime64[D]"))
                np.testing.assert_array_equal(f[key+"_codes"], codes)
                self.assertLessEqual(dates[-1], ps.CUTOFF)

    def test_external_settlement(self):
        a = np.array([[.2, .6, .2, .7, .1], [0., 1., 0., 1., 0.]])
        with self.assertRaises(ValueError):
            pc.settle(a, 50)
        rec = pc.settle(a, 5)
        self.assertAlmostEqual(rec["trial"], .9995/1.0005-1)
        self.assertAlmostEqual(rec["base"]-rec["base_zero"], .1/1.0005)
        self.assertAlmostEqual(rec["delta_zero"], rec["trial_zero"]-rec["base_zero"])
        with self.assertRaises(ValueError):
            pc.settle(a*2, 5)

    def test_future_quote_does_not_select_stocks(self):
        rng = np.random.default_rng(91)
        x = dict(marks=np.exp(rng.normal(0., .03, (296, 50))), amount=rng.random((296, 50)))
        x.update(open=np.full((296, 50), 1.01), close=np.ones((296, 50)),
                 high=np.full((296, 50), 1.03), low=np.full((296, 50), .99))
        ids, features = pc.past(x, 260)
        self.assertEqual(len(ids), 40)
        for array in x.values():
            array[261:] = np.nan
        new, other = pc.past(x, 260)
        np.testing.assert_array_equal(ids, new)
        np.testing.assert_array_equal(features, other)

    def test_strict_probe_coverage(self):
        data = pc.check(ROOT/"data"/"monthly_probes.npz")
        self.assertEqual(set(data.cost_bps), {5})
        strict = data[~data.gaps]
        self.assertEqual(strict.groupby("market").size().to_dict(),
                         {"early_sh": 1, "early_sz": 3, "bj": 32, "us": 190})
        self.assertTrue((data.entry > data.signal).all() and (data.exit > data.entry).all())
        self.assertTrue((data.trial_zero <= data.trial).all())
        self.assertTrue((data.base_zero <= data.base).all())

    def test_online_weights_ignore_unsettled_dates(self):
        dates = pd.bdate_range("2024-01-01", periods=35)
        signals = dates[::2]
        x = pd.Series([.01, -.009]*17, index=dates[1:])
        y = pd.Series([.0001, .0001]*17, index=dates[1:])
        z = pd.Series(0., index=dates[1:])
        paths = dict(zip(pr.SHADOWS, [x, y, z]))
        w = pr.votes(signals, paths)
        np.testing.assert_allclose(w[signals[0]], [1/3]*3)
        np.testing.assert_allclose(w[signals[1]], [.25, .5, .25])
        np.testing.assert_allclose(w[signals[-1]], np.array([1., 13., 1.])/15)
        for day in signals[1:]:
            cropped = {k: v.loc[:day] for k, v in paths.items()}
            prefix = pr.votes(signals[signals <= day], cropped)
            np.testing.assert_allclose(w[day], prefix[day])
        x.loc[x.index > signals[6]] = .8
        other = pr.votes(signals, paths)
        for day in signals[:7]:
            np.testing.assert_allclose(w[day], other[day])
        self.assertFalse(np.array_equal(w[signals[-1]], other[signals[-1]]))
        with self.assertRaises(ValueError):
            pr.votes(signals, dict(paths, pressure=y.iloc[:-1]))

    def test_only_prior_funded_account_drives_blend(self):
        today = pd.Timestamp("2019-10-31")
        s = SimpleNamespace(index=6, date=today, eligible=np.array([True, True]),
                            adv=np.array([1_000_000., 2_000_000.]))
        fs = {6: SimpleNamespace(scores=dict(tilt=np.array([3., 1.]), pressure=np.array([2., 2.])))}
        spec = dict(holdings=2, risk_budget="regime", model="pressure", initial_capital=100_000_000,
                    confirmed_exposure={6: 1.})
        for weights, z, exposure in [([1, 0, 0], [3., 1.], 1.),
                                     ([0, 1, 0], [2., 2.], .98),
                                     ([0, 0, 1], [2.5625, 1.5], .99),
                                     ([.2, .6, .2], [2.3125, 1.7], .986)]:
            spec["shadow_weights"] = {today: np.array(weights)}
            got, budget = pr.retain(s, np.array([True, False]), fs, spec, r.DEFAULT_CONFIG, 2.)
            np.testing.assert_allclose(got, z)
            self.assertAlmostEqual(budget, exposure)
        with self.assertRaises(ValueError):
            pr.retain(s, np.array([True, False]), fs,
                      dict(spec, shadow_weights={today: np.full(3, 1.)}), r.DEFAULT_CONFIG, 2.)

    def test_early_sh_status_applies_at_the_signal(self):
        import firstday
        import sh_status
        data = ROOT/"data"
        b, ss, px = firstday.inputs(data, "sh")
        fixed, new, quotes = sh_status.correct(data, b, ss, px)
        old = np.stack([s.eligible for s in ss])
        filtered = np.stack([s.eligible for s in new])
        self.assertEqual((old & ~filtered).sum(), 356)
        self.assertFalse((filtered & ~old).any())
        self.assertEqual(list(px), list(quotes))
        self.assertFalse(b.frames["is_st"].eq(1).any().any())
        self.assertTrue(fixed.frames["is_st"].eq(1).any().any())
        for a, z in zip(ss, new, strict=True):
            self.assertTrue((fixed.frames["is_st"].iloc[z.index].to_numpy()[a.eligible & ~z.eligible] == 1).all())
        with np.load(data/"sh_status.npz") as f:
            altered = f["mask"]
        self.assertEqual(altered.sum(), 69149)
        altered[0, 0] = ~altered[0, 0]
        with self.assertRaises(ValueError):
            sh_status.validate(altered)

    def test_first_calendar_uses_three_distinct_sessions(self):
        import firstday
        calendars = list(firstday.panels(ROOT/"data"))
        self.assertEqual(len(calendars), 4)
        for key, dates, codes, ix in calendars:
            self.assertEqual(len(ix), 60 if key == "archive_first" else 23)
            self.assertGreaterEqual(ix.min(), 252)
            self.assertTrue((ix[1:] > ix[:-1]+2).all())
            self.assertTrue((dates[ix].to_period("M") > dates[ix-1].to_period("M")).all())
            self.assertTrue((dates[ix].to_period("M") == dates[ix+2].to_period("M")).all())
