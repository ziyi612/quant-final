"""季报信息时点、组合约束及股基仓位隔离的测试。"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import balanced_study as study
import matched_transfer as kr
import net_portfolio as net
import reallocate as ra
import stock_forward as forward


def reports():
    dates = pd.to_datetime(["2018-03-31", "2018-06-30", "2018-09-30", "2018-12-31",
                            "2019-03-31", "2019-06-30"])
    return pd.DataFrame(dict(ticker="a", period=dates, known=dates+pd.Timedelta(days=30),
                             assets=[100., 200., 200., 200., 300., 300.],
                             profit=[10., 17., 20., 3., 20., 11.], operating=[1., 10., 15., 16., 2., 19.]))


class DisclosureTests(TestCase):
    def test_single_quarter_prior_and_first_quarter(self):
        x = ra.quarters(reports().iloc[::-1])
        first, second = x.iloc[-2], x.iloc[-1]
        self.assertAlmostEqual(first.profit, (20-10)/100)
        self.assertAlmostEqual(first.operating, (2-1)/100)
        self.assertAlmostEqual(second.profit, ((11-20)-(17-10))/200)
        self.assertAlmostEqual(second.operating, ((19-2)-(10-1))/200)

    def test_cannot_use_late_prior_quarter(self):
        f = reports()
        f.loc[4, "known"] = pd.Timestamp("2019-08-01")
        x = ra.quarters(f)
        self.assertEqual(x.iloc[-1].period, pd.Timestamp("2019-06-30"))
        self.assertTrue(np.isnan(x.iloc[-1].operating))
        f = reports().drop(index=0)
        self.assertTrue(np.isnan(ra.quarters(f).iloc[-1].profit))

    def test_only_earlier_reports_and_neutral_stale_entries(self):
        f = reports()
        d = pd.to_datetime(["2019-04-30", "2019-05-01", "2019-07-30", "2019-07-31", "2020-01-21"])
        op, profit, known = ra.snapshot(f, d, ["a", "b"])
        self.assertTrue(np.isnan(op[:, 1]).all())
        self.assertTrue(np.isnan(profit[[0, 4]]).all())
        np.testing.assert_allclose(profit[1:4, 0], [.1, .1, -.08])
        np.testing.assert_array_equal(known[1:4, 0], np.array(["2019-04-30", "2019-04-30", "2019-07-30"],
                                                             dtype="datetime64[D]"))
        f.loc[5, "profit"] = 1.e12
        alt = ra.snapshot(f, d[:3], ["a", "b"])
        np.testing.assert_array_equal(profit[:3], alt[1])
        with self.assertRaises(ValueError):
            ra.quarters(pd.concat([f, f.iloc[-1:]]))

    def test_absent_company(self):
        x = ra.snapshot(reports(), pd.to_datetime(["2019-05-31"]), ["c"])
        self.assertTrue(np.isnan(x[0]).all() and np.isnat(x[2]).all())


class TransferTests(TestCase):
    def setUp(self):
        self.w = np.full(4, .15)
        self.h = np.array([.10, .15, .20, .14])
        self.mu = np.array([.01, .01, .02, .02])
        self.r = np.zeros((252, 4))
        self.r[::8] = [-.1, -.05, -.02, -.03]
        self.r[1::8] = [.09, .05, .02, .03]
        self.z = np.zeros(252)

    def move(self):
        return ra.transfer(self.w, self.w, self.h, self.mu, self.w*0., self.w*2., self.r, self.z)

    def test_stress_from_initial_wealth_and_own_high(self):
        self.z[[0, 1, -3, -2, -1]] = [-.4, 1., .1, -.1, -.1]
        np.testing.assert_allclose(ra.stress(self.r*0, self.w, self.z), -np.log([.81, .6]))
        self.z[0] = -1.
        with self.assertRaises(ValueError):
            ra.stress(self.r*0, self.w, self.z)

    def test_feasible_shift_preserves_invariants(self):
        self.z[::8] = -.01
        w, x = self.w, self.move()
        self.assertGreater(np.abs(x-w).sum(), 1.e-5)
        self.assertAlmostEqual(x.sum(), w.sum(), places=10)
        self.assertGreaterEqual(x@self.mu, w@self.mu-1.e-10)
        self.assertLessEqual(np.abs(x-self.h).sum(), np.abs(w-self.h).sum()+1.e-10)
        self.assertTrue(((x-self.h)*(w-self.h) >= -1.e-10).all())
        self.assertAlmostEqual(x[1], self.h[1])
        self.assertTrue(((x >= -1.e-10) & (x <= .30+1.e-10)).all())
        self.assertTrue((net.risks(self.r, x, self.z)[0] < net.risks(self.r, w, self.z)[0]).all())
        self.assertTrue((ra.stress(self.r, x, self.z) < ra.stress(self.r, w, self.z)).all())

    def test_cannot_force_extra_turnover_or_change_a_flat_path(self):
        self.h = self.w.copy()
        np.testing.assert_array_equal(self.move(), self.w)
        self.h[:] = 0.
        self.r[:] = 0.
        np.testing.assert_array_equal(self.move(), self.w)

    def test_bad_weight_or_path(self):
        self.w[1] = 0.
        with self.assertRaises(ValueError):
            self.move()
        self.w[1] = .15
        self.r[-1] = np.nan
        with self.assertRaises(ValueError):
            self.move()

    def test_same_conditions_for_random_locked_exposure(self):
        rng = np.random.default_rng(892)
        n = 20
        accepted = 0
        for _ in range(24):
            a = rng.uniform(.01, .03, n)
            mu = rng.normal(0., .02, n)
            held = rng.uniform(0., .04, n)
            changes = rng.normal(0., rng.uniform(.01, .07, n), (252, n))
            fixed = .15*changes[:, 3]
            w = ra.transfer(a, a, held, mu, a*.5, a*1.5, changes, fixed)
            accepted += int(np.any(w != a))
            self.assertAlmostEqual(w.sum(), a.sum(), places=9)
            self.assertGreaterEqual((w-a)@mu, -1.e-9)
            self.assertLessEqual(np.abs(w-held).sum()-np.abs(a-held).sum(), 1.e-9)
            self.assertTrue(((w-held)*(a-held) >= -1.e-10).all())
            self.assertTrue(((w >= a*.5-1.e-10) & (w <= a*1.5+1.e-10)).all())
            for metric in (lambda v: net.risks(changes, v, fixed)[0], lambda v: ra.stress(changes, v, fixed)):
                self.assertTrue((metric(w) <= metric(a)+1.e-9).all())
        self.assertGreater(accepted, 0)


@dataclass
class Sample:
    date: pd.Timestamp
    index: int
    execute_index: int
    eligible: np.ndarray


@dataclass
class Bundle:
    dates: pd.DatetimeIndex
    frames: dict
    adjusted: pd.DataFrame
    marks: np.ndarray
    benchmark: pd.Series


class EvaluationTests(TestCase):
    def test_active_status_and_fund_isolation(self):
        s = Sample(forward.SIGNALS[0], 252, 253, np.array([True, True, False]))
        x = forward.screen([s], np.array([[True, False, True]]))
        np.testing.assert_equal(x[0].eligible, [True, False, False])
        np.testing.assert_equal(s.eligible, [True, True, False])
        with self.assertRaises(ValueError):
            forward.screen([s], np.array([[1, 0, 1]]))
        q = forward.stock_only(forward.SIGNALS)
        self.assertFalse(q.traded.any() or q.returns.any() or q.income.any() or q.adv.any())
        np.testing.assert_equal(q.price, np.ones((6, 2)))

    def test_trim_calendar_and_second_execution(self):
        before = pd.bdate_range(end=forward.SIGNALS[0], periods=263)
        after = pd.bdate_range("2026-01-05", forward.END)
        after = after.drop(after.difference(forward.SIGNALS)[1:len(after)-97+1])
        days = before.append(after)
        matrix = pd.DataFrame({"x": np.arange(len(days))}, index=days)
        b = Bundle(days, {"x": matrix}, matrix, matrix.to_numpy(), matrix.x)
        ss = [Sample(d, days.get_loc(d), days.get_loc(d)+1, np.ones(1, bool)) for d in forward.SIGNALS]
        short, clipped, lookup = forward.trim(b, ss, days.to_series().to_dict())
        self.assertEqual(short.dates[252], forward.SIGNALS[0])
        self.assertEqual(short.dates[253], after[0])
        self.assertEqual(clipped[0].execute_index, 253)
        self.assertEqual(len(lookup), 6)
        self.assertEqual(max(lookup), forward.END)
        self.assertEqual(len(short.frames["x"]), 350)
        np.testing.assert_equal(short.marks, b.marks[-350:])
        with self.assertRaises(ValueError):
            forward.trim(b, ss[:-1], {})

    def test_each_ablation_has_exact_diagnostics(self):
        jobs = [j for sample in study.calendars("reallocate") for j in study.jobs(sample, rule="reallocate")]
        self.assertEqual(len(set(jobs)), 63)
        for name in ("calibration_only", "no_quarter", "no_substitution", "no_reallocation", "no_gold"):
            self.assertEqual(sum(j[0] == name for j in jobs), 2)
        cols = ["sample", "start", "end", "capital", "cost_bps", "severe"]
        key = dict(zip(cols, jobs[0], strict=True), signal_date=pd.Timestamp("2010-01-31"))
        key["sample"] = "frozen"
        row = dict(**key, shift=.01, planned_return_change=0., planned_turnover_change=0.,
                   sd63_change=0., es63_change=0., sd252_change=0., es252_change=0.,
                   loss63_change=0., loss252_change=0., substituted=2, tie_break=1,
                   occupied_groups=5, original_volatility=.02, selected_volatility=.01,
                   original_information=0., selected_information=.5)
        part = study.split_diagnostics(dict(scheduled=pd.DataFrame([row])))
        self.assertNotIn("shift", part["scheduled"])
        self.assertNotIn("substituted", part["scheduled"])
        part["report_coverage"] = pd.DataFrame([dict(**key, lag=1, used=4, eligible=6)])
        ra.validate(part, cols)
        for name in ("transfers", "report_coverage", "substitutions"):
            with self.assertRaises(ArithmeticError):
                ra.validate({**part, name: part[name].iloc[:0]}, cols)
        for field in ("es252_change", "planned_turnover_change", "loss63_change"):
            with self.assertRaises(ArithmeticError):
                ra.validate({**part, "transfers": part["transfers"].assign(**{field: 1.e-6})}, cols)
        part["report_coverage"].loc[0, "lag"] = 0
        with self.assertRaises(ArithmeticError):
            ra.validate(part, cols)

    def test_foreign_selection_remains_within_board_cohort(self):
        s = SimpleNamespace(i=252, ids=np.arange(4), scores={"rotation": np.array([1., .9, 1., .9])})
        details = {252: (np.array([0, 0, 1, 1]), np.array([-5., 5., -5., 5.]))}
        held = np.zeros(4, dtype=bool)
        for rule, expected in (("reference", [0, 2]), ("selection", [1, 3]), ("matched", [1, 3])):
            c = kr.Controller(15, [s], details, rule)
            selected = c.substitute(s, np.array([0, 2]), held)
            np.testing.assert_array_equal(selected, expected)
            self.assertEqual(c.audit[-1]["replaced"], 0 if rule == "reference" else 2)
