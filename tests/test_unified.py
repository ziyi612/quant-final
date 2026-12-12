"""三市合并与共同决策的合成检查，不依赖行情文件。"""
from dataclasses import replace
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from adaptive import Forecast
from market_data import Bundle
from research import Signal
import unified as u


def panel(market):
    days = pd.bdate_range("2010-12-30", periods=16)
    codes = np.array([f"{market}{i}" for i in range(3)])
    prices = np.ones((len(days), 3))
    frames = {name: pd.DataFrame(prices.copy(), index=days, columns=codes)
              for name in ("close", "vol", "adj_factor", "is_st")}
    frames["is_st"].iloc[:] = [0, 1, 0]
    frames["vol"].iloc[:] = [1, 1, 0]
    nat = np.full(3, np.datetime64("NaT", "D"))
    b = Bundle(frames, days, codes, frames["close"], prices, nat, nat.copy(),
               {}, pd.Series(index=days, dtype=float), [])
    ss, fs, px = [], {}, {}
    for i in (1, 11):
        raw = np.ones((3, 4))
        raw[:, 1] = [market*2, market*2+1, np.nan]
        ss.append(Signal(i, days[i], i+1, np.array([True, True, False]),
                         np.zeros_like(raw), np.ones(3), raw, np.full(3, .02)))
        fs[i] = Forecast({"tilt": np.ones(3), "pressure": np.zeros(3)}, {}, 1.)
        px[days[i+2]] = np.array([1., .95, 0.]), None if market == 0 else np.array([3, 1, 0])
    return b, ss[:1], ss[1:], fs, px


class UnifiedTests(TestCase):
    def test_count_and_invalid_capital(self):
        for capital, n in ((1, 100), (1e8, 100), (1e8+1, 101), (3e8, 300), (4e8, 300)):
            self.assertEqual(u.count(capital), n)
        for cap in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                u.count(cap)

    def test_quota_retention_buffer_and_shortage(self):
        score = -np.arange(9.)
        group = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
        ok = np.arange(9) != 0
        held = np.isin(np.arange(9), [0, 3, 6, 8])
        chosen = u.quota(score, ok, held, 4, 1.75, group=group)
        np.testing.assert_array_equal(chosen, [3, 6, 1, 4])
        scarce = u.quota(score, ok & (group == 0), held, 4, 1.75, group=group)
        np.testing.assert_array_equal(scarce, [3, 1])

    def test_merge_orders_and_fallback_flags(self):
        (b, main, mid, fs, px), group = u.merge([panel(j) for j in range(3)])
        np.testing.assert_array_equal(group, np.repeat(np.arange(3), 3))
        for s in main+mid:
            np.testing.assert_array_equal(s.eligible, np.tile([1, 1, 0], 3))
            self.assertEqual(len(fs[s.index].scores["tilt"]), 9)
            rates, flags = px[b.dates[s.index+2]]
            np.testing.assert_allclose(rates, np.tile([1., .95, 0.], 3))
            np.testing.assert_array_equal(flags, [1, 3, 0, 3, 1, 0, 3, 1, 0])

    def test_reject_duplicate_code_calendar_and_signal_shifts(self):
        with self.assertRaises(ValueError):
            u.merge([panel(0), panel(0), panel(2)])
        b, main, mid, fs, px = panel(1)
        for bad in [(replace(b, dates=b.dates+pd.Timedelta(days=1)), main, mid, fs, px),
                    (b, [replace(main[0], execute_index=4)], mid, fs, px),
                    (b, main, [], fs, px)]:
            with self.assertRaises(ValueError):
                u.merge([panel(0), bad, panel(2)])

    def test_merge_rejects_misaligned_stock_fields(self):
        b, main, mid, fs, px = panel(1)
        i = main[0].index
        bad_fs = dict(fs)
        bad_fs[i] = replace(fs[i], scores={**fs[i].scores, "tilt": np.ones(2)})
        bad_px = {**px, b.dates[i+2]: (np.ones(3), np.ones(2))}
        for bad in [(replace(b, marks=b.marks[:, :2]), main, mid, fs, px),
                    (b, [replace(main[0], raw=np.ones((2, 4)))], mid, fs, px),
                    (b, main, mid, bad_fs, px),
                    (b, main, mid, fs, bad_px)]:
            with self.assertRaises(ValueError):
                u.merge([panel(0), bad, panel(2)])

    def test_global_rank_eligible_only_and_immutable_scores(self):
        old, _ = u.merge([panel(j) for j in range(3)])
        s, later = old[1][0], old[2][0]
        before = s.raw.copy()
        other = u.global_scores(old)
        raw = np.arange(6.)
        expected = np.zeros(9)
        expected[s.eligible] = (raw-raw.mean())/raw.std()/4
        for name, original in (("tilt", 1.), ("pressure", 0.)):
            np.testing.assert_allclose(other[3][s.index].scores[name], expected+original)
            np.testing.assert_array_equal(old[3][s.index].scores[name], np.full(9, original))
        np.testing.assert_array_equal(before, s.raw)
        s.raw[~s.eligible, 1] = 1e8
        later.raw[:, 1] *= -1
        updated = u.global_scores(old)
        np.testing.assert_allclose(updated[3][s.index].scores["pressure"], expected)
        np.testing.assert_allclose(updated[3][later.index].scores["pressure"], -expected)

    def test_consensus_uses_current_budgets_only(self):
        p, _ = u.merge([panel(j) for j in range(3)])
        dates = [p[1][0].date, p[2][0].date]
        states = [pd.DataFrame({"ordered": [x, .9]}, index=dates) for x in (.8, .4, .6)]
        for cautious, expected in ((True, .4), (False, .6)):
            self.assertAlmostEqual(u.consensus(p, states, cautious=cautious).ordered.iat[0], expected)
        states[0].iloc[1, 0] = .3
        np.testing.assert_allclose(u.consensus(p, states, cautious=True).ordered, [.4, .3])
        with self.assertRaises(ValueError):
            u.consensus(p, [states[0].iloc[1:], *states[1:]], cautious=False)

    def test_align_preserves_signal_and_fill_dates(self):
        p = panel(0)
        dates = p[0].dates[1:]
        _, main, mid, fs, px = u.align(p, dates)
        for a, b in zip(p[1]+p[2], main+mid, strict=True):
            self.assertEqual(dates[b.index], a.date)
            self.assertEqual(dates[b.execute_index], p[0].dates[a.execute_index])
            self.assertIn(dates[b.index+2], px)
            self.assertIn(b.index, fs)
        with self.assertRaises(ValueError):
            u.align(p, dates.delete(3))

    def test_sleeves_use_initial_cash_weights_without_rebalancing(self):
        from unified_study import combine
        days = pd.bdate_range("2020-01-01", periods=2)
        arms = [pd.DataFrame(dict(nav=v), index=days) for v in ([2., 1.], [1., 2.], [1., 1.])]
        np.testing.assert_allclose(combine(arms).nav, [4/3, 4/3])
        with self.assertRaises(ValueError):
            combine(arms[:2]+[arms[-1].iloc[:1]])

    def test_contrast_rejects_gain_with_worse_tail(self):
        from unified_study import contrast
        dates = pd.bdate_range("2020-01-01", "2020-12-31")
        nav = pd.Series(np.ones(len(dates)), index=dates)
        old = dict(annualized_return=.05, sharpe_rf0=.8, max_drawdown=-.2,
                   worst_5pct_loss=.04, mean_turnover=.2, stock_only_annualized=.04)
        new = dict(old, annualized_return=.1, sharpe_rf0=1., max_drawdown=-.1)
        self.assertTrue(contrast(old, new, nav, nav)["joint"])
        self.assertFalse(contrast(old, dict(new, worst_5pct_loss=.041), nav, nav)["joint"])

    def test_scale_diagnostic_freezes_count_and_catches_prefix_changes(self):
        from unittest.mock import patch
        import unified_study as study
        days = pd.to_datetime(["2021-12-31", "2022-01-04", "2022-01-05"])
        daily = pd.DataFrame(dict(date=[*days, *days], sample=["course"]*3+["development", "review", "review"],
                                  nav=[2., 2.2, 2.08, 2., 1.2, 1.13], rule="unified", cost_bps=15, severe=False))
        reset = pd.DataFrame(dict(nav=[1.1, 1.04]), index=days[1:])
        with patch.object(u, "consensus"), patch.object(study, "account", return_value=(reset, None)) as run:
            table = study.scale_check([], None, None, daily).set_index("scenario")
            self.assertEqual(run.call_args.kwargs["fixed_count"], 100)
            self.assertEqual(run.call_args.args[2], 200_000_000)
            self.assertAlmostEqual(table.at["carried", "annualized_return"], table.at["resized", "annualized_return"])
            daily.loc[3, "nav"] = 1.
            with self.assertRaises(ValueError):
                study.scale_check([], None, None, daily)
