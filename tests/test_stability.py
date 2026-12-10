"""用手算路径、截断行情与错误输入检验新仓位和复算口径。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import stability as s
from adaptive import centered_rank


def history(directions):
    return np.exp(np.arange(253)[:, None]*np.array(directions)[None, :]*.001)


class BreadthTest(TestCase):
    def test_weak_small_group_vetoes_tilt(self):
        mv = np.arange(1., 11.)
        scores = np.linspace(-1., 1., 10)
        values, state = s.signal_rule(history([-1, -1]+[1]*8), mv, scores)
        np.testing.assert_array_equal(values, scores)
        self.assertAlmostEqual(state["broad"], .8)
        self.assertEqual((state["confirmed"], state["dual"], state["defensive"]), (1., .5, .25))
        self.assertEqual(state["small"], 2)

    def test_weak_market_limits_both(self):
        mv = np.arange(1., 11.)
        scores = np.zeros(10)
        values, state = s.signal_rule(history([1, 1]+[-1]*8), mv, scores)
        self.assertAlmostEqual(state["narrow"], 1.)
        self.assertEqual(state["dual"], .5)
        np.testing.assert_array_equal(values, scores)

    def test_full_and_intermediate_size_loading(self):
        mv = np.arange(1., 21.)
        raw = np.ones(len(mv))
        values, state = s.signal_rule(history([1]*20), mv, raw)
        self.assertEqual(state["tilt"], 1.)
        np.testing.assert_allclose(values, raw+centered_rank(-mv)/4)
        values, state = s.signal_rule(history([1, 0, -1, -1]+[1]*16), mv, raw)
        self.assertEqual(state["dual"], .75)
        self.assertEqual(state["tilt"], .5)
        np.testing.assert_allclose(values, raw+centered_rank(-mv)/8)
        np.testing.assert_array_equal(raw, np.ones(20))

    def test_rounding_and_ambiguous_votes(self):
        mv = np.arange(1., 12.)
        raw = np.zeros(11)
        path = np.ones((253, 11))
        path[-1] = 1.5
        _, state = s.signal_rule(path, mv, raw)
        self.assertEqual(state["small"], 3)
        self.assertEqual(state["narrow"], .5)
        self.assertEqual(state["broad"], .5)
        self.assertEqual(state["dual"], 1.)

    def test_missing_and_non_positive_input(self):
        for bad in [np.nan, 0., np.inf, -1.]:
            x = np.ones((253, 3))
            x[15, 0] = bad
            with self.assertRaises(ValueError):
                s.signal_rule(x, np.ones(3), np.zeros(3))
        for n in (252, 254):
            with self.assertRaises(ValueError):
                s.signal_rule(np.ones((n, 3)), np.ones(3), np.zeros(3))

    def test_future_and_ineligible_values_do_not_matter(self):
        marks = np.ones((254, 6))
        marks[:253, :5] = history([1, -1, 1, 1, 1])
        dates = pd.date_range("2020-01-01", periods=254)
        panel = SimpleNamespace(marks=marks, dates=dates, frames={"total_mv": pd.DataFrame(
            np.tile(np.arange(1., 7.), (254, 1)))})
        signal = SimpleNamespace(eligible=np.arange(6) < 5, index=252, date=dates[252])
        reference = {252: s.Forecast({"peer5": np.arange(6.)}, {}, np.nan)}
        before, stats = s.signals(panel, [signal], reference)
        marks[:, -1] = np.nan
        marks[-1] = np.nan
        panel.frames["total_mv"].iloc[-1] = np.nan
        after, new = s.signals(panel, [signal], reference)
        self.assertEqual(before[252].scores["tilt"][-1], 0.)
        np.testing.assert_array_equal(before[252].scores["tilt"], after[252].scores["tilt"])
        pd.testing.assert_frame_equal(stats, new)
        with self.assertRaises(ValueError):
            s.signals(panel, [signal, signal], reference)


class StudyTest(TestCase):
    def test_six_combinations_and_budget_floor(self):
        self.assertEqual(len(set(s.ARMS)), 6)
        for arm in s.ARMS:
            spec, policy = s.settings(arm, 50)
            self.assertEqual(policy, "original")
            self.assertEqual(spec["cost_bps"], 50)
            self.assertEqual(spec["initial_capital"], 100_000_000)
            spec["confirmed_exposure"] = {0: .5}
            signal = SimpleNamespace(index=0, eligible=np.ones(100, bool), volatility=np.ones(100))
            fs = {0: s.Forecast({arm[0]: np.arange(100.)}, {}, np.nan)}
            _, _, weights, gross, _ = s.r.allocation(signal, np.zeros(100, bool), spec,
                                                      s.r.DEFAULT_CONFIG, None, fs)
            self.assertAlmostEqual(weights.sum(), .25 if arm[1] == "defensive" else .5)
            self.assertAlmostEqual(weights.sum(), gross)
            with self.assertRaises(ValueError):
                spec["confirmed_exposure"] = {0: .49}
                s.r.allocation(signal, np.zeros(100, bool), spec, s.r.DEFAULT_CONFIG, None, fs)
        with self.assertRaises(ValueError):
            s.settings(("peer", "unknown"), 15)

    def test_split_is_stable_when_universe_changes(self):
        codes = np.array(["000001.SZ", "600001.SH", "300003.SZ", "600009.SH"])
        group = s.split_codes(codes)
        np.testing.assert_array_equal(group[::-1], s.split_codes(codes[::-1]))
        np.testing.assert_array_equal(group, s.split_codes([*codes, "300005.SZ"])[:-1])

    def test_daily_tail_uses_losses_and_ceiling(self):
        self.assertAlmostEqual(s.loss_tail([-.1, -.02]+[.02]*19), .06)
        self.assertAlmostEqual(s.loss_tail([-.1, -.02]+[.02]*18), .1)
        for bad in ([], [np.nan], [[1., 2.]]):
            with self.assertRaises(ValueError):
                s.loss_tail(bad)

    def test_intervals_reject_different_calendar(self):
        dates = pd.date_range("2018-01-01", periods=96, freq="MS")
        rows = [dict(date=d, sample="course", days=20, cost_bps=fee, market=market, score=score,
                     exposure=exposure, net_return=.02 if (score, exposure) == s.PRIMARY else .01)
                for market in s.p.MARKETS for score, exposure in s.ARMS for fee in s.h.COSTS for d in dates]
        data = pd.DataFrame(rows)
        result = s.intervals(data)
        self.assertEqual(len(result), 90)
        x = result[(result.score == "tilt") & (result.exposure == "dual")]
        np.testing.assert_allclose(x.annual_log_gap, 252*np.log(1.02/1.01)/20)
        np.testing.assert_allclose(x.joint_low, x.joint_high, atol=1e-12)
        data.loc[0, "days"] = 19
        with self.assertRaises(ValueError):
            s.intervals(data)
