"""盘中预测的可用时点、跨股估计、控制变量与投影。"""
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import flow_alpha as alpha
import flow_inputs as inputs
import flow_study as study


class FlowData(TestCase):
    def test_manifest_has_no_double_count(self):
        sources = inputs.archive(ROOT/"data")
        dates, names, signals = inputs.calendar(ROOT/"data")
        self.assertEqual(len(sources), 4139)
        self.assertTrue(set(sources) <= set(names))
        self.assertTrue(signals.isin(dates).all())
        self.assertTrue(signals.is_unique)
        self.assertEqual(dates[-1], pd.Timestamp("2026-09-24"))
        self.assertEqual(len(signals), 411)

    def test_direction_and_price_volume_scaling(self):
        b = np.zeros((4, 48, 3), np.uint32)
        b[:, :3, :2] = np.array([[100, 120, 144], [144, 120, 100],
                                 [100, 120, 100], [120, 100, 120]])[:, :, None]
        b[:, :3, 2] = [1, 3, 1]
        obs = inputs.activity(b)
        self.assertTrue((obs[:, -1] == 1).all())
        np.testing.assert_allclose(obs[:, :4]/obs[:, 4:5], np.eye(4)*.5, atol=1.e-12)
        other = b*np.array([7, 7, 3000], np.uint32)
        np.testing.assert_allclose(inputs.calculate(other, 2), obs, atol=1.e-12)
        b[:, 1, 2] = 0
        self.assertFalse(inputs.activity(b).any())

    def test_no_lunch_jump_or_short_interval(self):
        b = np.zeros((3, 48, 3), np.uint32)
        for i, start in enumerate((22, 23, 45)):
            b[i, start:start+3] = [[80, 70, 10], [130, 120, 99], [140, 125, 11]]
        self.assertFalse(inputs.activity(b).any())
        b[1, 24, 0] = 1
        with self.assertRaises(ValueError):
            inputs.activity(b)

    def test_signal_includes_only_twenty_one_closed_days(self):
        x = np.zeros((40, 2, 6))
        x[1:22, 0, [0, 4, 5]] = 1
        before = inputs.compress(x, np.array([21]))
        x[[0, 22, 38], 1, :] = 1
        after = inputs.compress(x, np.array([21]))
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(before[0][0, 0, 0], 65535)
        self.assertEqual(before[1].tolist(), [[21, 0]])
        with self.assertRaises(ValueError):
            inputs.compress(x, np.array([19]))
        with self.assertRaises(ValueError):
            inputs.compress(x, np.array([22, 21]))


def calibration():
    values = []
    for calendar in alpha.CALENDARS:
        for year in range(2016, 2020):
            for fold in (0, 1):
                t = pd.Timestamp(year, 6, 1)
                gain = np.arange(1., 5.)*(fold+1.)/1000.
                values.append(alpha.Observation(t, t+pd.Timedelta(days=31), calendar, fold, np.eye(4), gain))
    return values


@dataclass
class Forecast:
    scores: dict


def fixture():
    n = 350
    r = np.random.default_rng(124)
    names = pd.Index([f"{x:06d}.SZ" for x in range(n)])
    days = pd.bdate_range("2021-01-01", periods=65)
    b = SimpleNamespace(dates=days, codes=np.r_[names.to_numpy(), ["gold", "bond"]],
                        out=np.full(n+2, np.datetime64("NaT", "D")),
                        marks=r.lognormal(0., .03, (len(days), n+2)))
    s = SimpleNamespace(date=days[25], index=25, execute_index=26, adv=r.uniform(1., 10., n+2),
                        volatility=r.uniform(.01, .03, n+2), raw=r.normal(size=(n+2, 4)),
                        eligible=np.r_[np.ones(n, bool), False, False])
    s.eligible[0] = False
    old = {25: Forecast(dict(net=r.normal(0., .02, n+2)))}
    count = np.full((1, n), 21, dtype=np.uint8)
    count[0, 1] = 0
    archive = (days[[25]], names, r.integers(0, 2000, (1, n, 4)), count)
    return (b, [s], [], old, {}), np.arange(n) % 3, archive


class FlowSignal(TestCase):
    def test_hold_out_tickers_and_years(self):
        history = calibration()
        self.assertEqual(alpha.fit(history, pd.Timestamp("2018-03-01"), 0), [])
        rows = alpha.fit(history, pd.Timestamp("2024-05-31"), 0)
        self.assertEqual(len(rows), 12)
        self.assertEqual({r["source"] for r in rows}, set(alpha.CALENDARS))
        self.assertEqual({r["omit"] for r in rows}, {2016, 2017, 2018, 2019})
        self.assertTrue(all(r["observations"] == 3 and r["source_fold"] == 1 for r in rows))
        self.assertTrue(all(abs(r["up_move"]-.001) < 1.e-12 for r in rows))
        other = alpha.fit(history, pd.Timestamp("2019-12-31"), 1)
        self.assertEqual(len(other), 9)
        self.assertTrue(all(abs(r["up_move"]-.0005) < 1.e-12 for r in other))
        self.assertEqual(alpha.split(["600000.SH"])[0], alpha.split(["000001.SZ", "600000.SH"])[1])

    def test_ignore_late_labels_and_same_tickers(self):
        history = calibration()
        first = alpha.fit(history, pd.Timestamp("2020-01-01"), 0)
        for obs in history:
            if obs.fold == 0:
                obs.gain[:] = -3.
        for year in (2019, 2020, 2024, 2026):
            history.append(alpha.Observation(pd.Timestamp(year, 12, 1), pd.Timestamp(year+1, 1, 1),
                                             "regular", 1, np.eye(4), np.ones(4)))
        self.assertEqual(alpha.fit(history, pd.Timestamp("2026-12-01"), 0), first)

    def test_direction_and_neutral_projection(self):
        x = np.array([[2., 1.], [-3., -5.], [0., 1.], [-1., 3.], [3., 3.]])
        vote = alpha.agree(x, np.eye(2))
        np.testing.assert_array_equal(vote, [1., -3., 0., 0., 3.])
        np.testing.assert_array_equal(alpha.agree(x, np.empty((0, 2))), np.zeros(len(x)))
        z = alpha.neutral(vote, np.ones((len(x), 1))/np.sqrt(len(x)))
        np.testing.assert_allclose(z, [.5, -3., 0., 0., 2.5], atol=1.e-7)
        np.testing.assert_allclose(alpha.neutral(np.ones(5), np.ones((5, 1))), 0., atol=1.e-7)

    def test_dual_agrees_with_small_primal(self):
        rng = np.random.default_rng(27)
        c = rng.normal(size=24)
        q = np.linalg.qr(rng.normal(size=(24, 3)))[0]
        z = alpha.neutral(c, q)
        check = minimize(lambda u: .5*np.sum((u-c)**2), np.zeros_like(c), jac=lambda u: u-c,
                         method="SLSQP", bounds=list(zip(np.minimum(0., c), np.maximum(0., c))),
                         constraints={"type": "eq", "fun": lambda u: q.T@u, "jac": lambda u: q.T},
                         options={"ftol": 1.e-12})
        self.assertTrue(check.success)
        np.testing.assert_allclose(z, check.x, atol=1.e-6)

    def test_unchanged_funds_missing_and_future(self):
        panel, group, archive = fixture()
        b, signals, _, fs, _ = panel
        old = fs[25].scores["net"].copy()
        params = (panel, group, archive, calibration(), "2021-01-01", "2021-03-31")
        other, audit, _ = alpha.augment(*params)
        revised = other[3][25].scores["net"]
        np.testing.assert_array_equal(revised[[0, 1, -2, -1]], old[[0, 1, -2, -1]])
        np.testing.assert_array_equal(fs[25].scores["net"], old)
        self.assertGreater(audit.revised.sum(), 10)
        self.assertLess(audit.max_projection.max(), 1.e-8)
        self.assertAlmostEqual(np.dot(revised-old, old), 0., places=7)
        b.marks[26:] *= np.linspace(.1, 10., len(old))
        b.out[:] = np.datetime64("2021-03-01")
        altered = alpha.augment(*params)[0]
        np.testing.assert_array_equal(revised, altered[3][25].scores["net"])
        signals[0].execute_index = 25
        with self.assertRaises(ValueError):
            alpha.augment(*params)

    def test_evaluation_and_training_have_different_dates(self):
        panel, group, archive = fixture()
        self.assertEqual(alpha.historical(panel, group, archive, "regular"), [])
        obs = alpha.measure(panel, panel, "2021-01-01", "2021-02-15")
        self.assertTrue(obs.empty)
        obs = alpha.measure(panel, panel, "2021-01-01", "2021-04-01")
        self.assertEqual(obs.added_slope.iloc[0], 0.)
        self.assertEqual(obs.old_mse.iloc[0], obs.new_mse.iloc[0])
        panel[0].out[0] = np.datetime64("2021-02-28")
        self.assertEqual(alpha.labels(panel[0], panel[1][0], np.arange(100))[0], -.25)

    def test_intervals_include_first_loss_and_late_start(self):
        dates = pd.date_range("2020-01-01", "2020-12-31", freq="B")
        rows = []
        for sample, skip in (("frozen", 0), ("jitter_frozen", 5)):
            for name in ("flow", "guarded"):
                rows.append(pd.DataFrame(dict(date=dates[skip:], sample=sample, capital=100_000_000,
                                              start="2020-01-01", end="2020-12-31", severe=False,
                                              cost_bps=15, rule=name, nav=.9 if name == "flow" else 1., interest=0.)))
        table = study.intervals(pd.concat(rows, ignore_index=True), repetitions=100)
        self.assertEqual(len(table), 2)
        np.testing.assert_allclose(table.annual_log_gap, np.log(.9)*252/np.array([len(dates), len(dates)-5]))
        with self.assertRaises(ArithmeticError):
            study.intervals(pd.concat(rows[:-1], ignore_index=True), repetitions=100)
