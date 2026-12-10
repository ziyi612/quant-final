"""深市股票池的完整性、交易日对齐、单位与退出处理。"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import research as r
from replication import portfolio_models, predict, simulate
from transfer import START, load_panel, period_indices


class WindowTests(unittest.TestCase):
    def test_sleeve_changes_only_after_execution_close(self):
        from robustness import sleeve_statistics
        prices = np.array([2., 3., 4., 2., 1.])
        first = np.array([0, 2])
        late = sleeve_statistics(prices, first, np.array([0., 1.]), 4)
        self.assertAlmostEqual(late["annualized_return"], -.75)
        self.assertAlmostEqual(late["max_drawdown"], -.75)
        early = sleeve_statistics(prices, first, np.array([1., 0.]), 4)
        self.assertAlmostEqual(early["annualized_return"], 1.)
        self.assertAlmostEqual(early["max_drawdown"], 0.)
        # 半仓时只在两个月初恢复到 50%，不做每日再平衡。
        half = sleeve_statistics(prices, first, np.array([.5, .5]), 4)
        self.assertAlmostEqual(half["annualized_return"], 1.5*.625-1)
        with self.assertRaisesRegex(ValueError, "sleeve"):
            sleeve_statistics(prices, first, np.array([1., 1.05]), 4)

    def test_rolling_uses_all_days_and_omission_preserves_compounding(self):
        from robustness import CANDIDATE, CONTROL, window_checks
        idx = pd.to_datetime(["2023-11-01", "2023-11-15", "2023-12-05", "2024-01-08"])
        gains = pd.DataFrame({CANDIDATE: [.1, -.1, .05, .2], CONTROL: [0., 0., 0., .1]}, index=idx)
        windows, omission = window_checks(gains, annual=3, months=2)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["sessions"], 3)
        self.assertAlmostEqual(windows[0]["candidate_annualized"], 1.1*.9*1.05-1)
        self.assertAlmostEqual(omission[0]["difference"], 1.2**3-1.1**3)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            window_checks(gains.drop(idx[2]), annual=3, months=2)


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ROOT / "data"
        cls.b, cls.adv, cls.opening = load_panel(root/"transfer.npz", root/"market.npz")
        cls.cfg = dict(r.DEFAULT_CONFIG, backtest_start=START)
        cls.signals = [s for s in r.build_signals(cls.b, cls.cfg, adv20=cls.adv) if s.execute_index is not None]

    def test_stock_pools_are_disjoint_and_prior_exits_retained(self):
        with np.load(ROOT/"data"/"market.npz", allow_pickle=False) as data:
            self.assertFalse(set(self.b.codes).intersection(data["codes"]))
        self.assertEqual(len(self.b.codes), 1592)
        self.assertEqual(np.isfinite(self.b.out).sum(), 102)
        self.assertEqual(len(self.signals), 119)
        for s in self.signals:
            self.assertFalse((self.b.out[s.eligible] <= s.date.to_datetime64()).any())
            self.assertTrue((s.adv[s.eligible] >= 20000).all())
            self.assertIn(self.b.dates[s.execute_index], self.opening)

    def test_calendar_and_return_units_match_snapshot(self):
        signals, execution = period_indices(self.b.dates)
        with np.load(ROOT/"data"/"transfer.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(signals+1, execution)
            previous, current = self.b.marks[signals], self.b.marks[execution]
            valid = (previous > 0) & (current > 0)
            actual = current[valid]/previous[valid]-1
            np.testing.assert_allclose(actual, data["returns_e8"].T[execution][valid]/1e8, atol=1e-12)
            available = data["capital_available"]
            self.assertFalse((available > data["dates"][signals]).any())
            np.testing.assert_allclose(data["adv20"].T, self.adv.iloc[signals].to_numpy(), equal_nan=True)
        with self.assertRaisesRegex(ValueError, "20-day"):
            r.build_signals(self.b, dict(self.cfg, adv_window=21), adv20=self.adv)

    def test_terminal_event_does_not_change_selection_before_exit(self):
        b, signal = self.b, self.signals[0]
        cfg = dict(self.cfg, backtest_end=str(b.dates[signal.execute_index+1].date()))
        spec = portfolio_models(cfg)["peer_breadth"]
        forecasts = {signal.index: predict(b, signal)}

        def run(panel, policy):
            return simulate(panel, [signal], forecasts, dict(spec, terminal=policy),
                            cfg, self.opening, "staged")[0]

        base = run(b, "zero")
        # 第一次建仓后的交易日假设全部同时退出，分别核对归零和末价收回。
        terminal = np.full(len(b.codes), np.datetime64(base.date.iloc[1].date()), dtype="datetime64[D]")
        alternate = replace(b, out=terminal)
        zero = run(alternate, "zero")
        recovery = run(alternate, "last_mark_cash")
        self.assertAlmostEqual(zero.nav.iloc[0], base.nav.iloc[0])
        self.assertAlmostEqual(recovery.nav.iloc[0], base.nav.iloc[0])
        self.assertAlmostEqual(zero.nav.iloc[1], zero.cash.iloc[0])
        self.assertAlmostEqual(recovery.nav.iloc[1], base.nav.iloc[0])
        self.assertEqual(recovery.holdings.iloc[1], 0)
        self.assertGreater(zero.ended_value.iloc[1], 0.)

    def test_future_extension_preserves_all_historical_signals(self):
        from followup import CLUSTER, END, extend
        extended, adv, prices = extend(ROOT/"data")
        boundary = len(self.b.dates)
        self.assertEqual(extended.dates[-1], pd.Timestamp(END))
        self.assertEqual(len(extended.dates)-boundary, 97)
        self.assertEqual(np.sum(extended.ipo == np.datetime64(CLUSTER)), 19)
        np.testing.assert_array_equal(extended.marks[:boundary], self.b.marks)
        np.testing.assert_array_equal(extended.codes, self.b.codes)
        signals = [s for s in r.build_signals(extended, dict(self.cfg, backtest_end=END), adv20=adv)
                   if s.execute_index is not None]
        self.assertEqual(len(signals), len(self.signals)+6)
        for original, linked in zip(self.signals, signals):
            self.assertEqual(original.date, linked.date)
            np.testing.assert_array_equal(original.eligible, linked.eligible)
            np.testing.assert_allclose(original.raw, linked.raw, equal_nan=True, atol=1e-12)
            np.testing.assert_allclose(original.adv, linked.adv, equal_nan=True, atol=1e-12)
        self.assertEqual(signals[-6].date, pd.Timestamp("2025-12-31"))
        self.assertEqual(signals[-1].date, pd.Timestamp("2026-05-29"))
        for s in signals[-6:]:
            day = extended.dates[s.execute_index+1]
            self.assertIn(day, prices)
            quotes, flags = prices[day]
            np.testing.assert_array_equal(np.isfinite(quotes), flags > 0)

    def test_followup_does_not_force_exit_at_data_boundary(self):
        from followup import extend
        extended, _, _ = extend(ROOT/"data")
        previous = ~np.isnat(self.b.out)
        np.testing.assert_array_equal(self.b.out[previous], extended.out[previous])
        added = ~previous & ~np.isnat(extended.out)
        self.assertEqual(int(added.sum()), 1)
        self.assertEqual(int(np.isnat(extended.out).sum()), 1489)
        self.assertLess(extended.out[added][0], extended.dates[-1].to_datetime64())


if __name__ == "__main__":
    unittest.main()
