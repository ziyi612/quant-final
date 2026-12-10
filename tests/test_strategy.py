"""运行 python -m unittest discover -s tests。所有行情均来自本仓库。"""
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import research as engine
from adaptive import FEATURES, consensus, market_breadth, peer_score, trade_limits, walk_forward
from forward import AS_OF, check_forward
from market_data import load_bundle, read_benchmark


class TradingTests(unittest.TestCase):
    def test_cash_and_blocked_sale(self):
        result = engine.rebalance(np.array([.8, .0]), .2, np.ones(2), np.array([1]),
                                  np.ones(2, bool), np.array([False, True]), .01)
        units, cash, buys, sells, fees = result
        np.testing.assert_allclose(units, [.8, .2/1.01])
        self.assertAlmostEqual(cash, 0.)
        self.assertAlmostEqual(sells.sum(), 0.)
        self.assertAlmostEqual(buys.sum() * .01, fees)
        self.assertAlmostEqual(units.sum()+cash+fees, 1.)

    def test_limits_apply_to_both_sides_and_missing_adv(self):
        adv = np.array([20000., 10000., np.nan, 0.])
        limit = trade_limits(adv, 100_000_000, .05)
        np.testing.assert_allclose(limit, [.01, .005, 0., 0.])
        can = np.ones(4, bool)
        u, cash, buys, sells, fees = engine.rebalance(
            np.array([.7, 0., .2, 0.]), .1, np.ones(4), np.array([1, 3]),
            can, can, .0015, limits=limit)
        np.testing.assert_allclose(buys, [0., .005, 0., 0.])
        np.testing.assert_allclose(sells, [.01, 0., 0., 0.])
        self.assertAlmostEqual(u.sum()+cash+fees, 1.)
        self.assertAlmostEqual(fees, .015*.0015)

    def test_infeasible_full_investment_leaves_cash(self):
        w = engine.inverse_volatility_weights(np.array([.1, .2, 0., np.nan]), .02)
        np.testing.assert_array_equal(w, [.02, .02, 0., 0.])

    def test_frozen_basket_excludes_entry_day_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "test.npz"
            np.savez(path, codes=np.array(["600000.SH", "600010.SH"]),
                     dates=np.array(["2026-01-05", "2026-01-06"], dtype="datetime64[D]"),
                     returns=np.array([[.08, .02], [.10, .50]]), entry_tradable=np.ones(2, bool),
                     entry_st=np.zeros(2, bool), index_close=np.array([100., 103.]))
            basket = pd.DataFrame({"code": ["600000.SH", "600010.SH"],
                                   "target_weight": [.5, .5], "adv_rmb_assumed": [2e9, 2e9],
                                   "signal_date": pd.Timestamp(AS_OF)})
            check_forward(path, {"test": basket}, engine.DEFAULT_CONFIG, root)
            results = pd.read_csv(root / "forward_nav.csv")
            expected = 1 - .5 * .0015
            np.testing.assert_allclose(results.test, [expected, expected+.5*.02])
            np.testing.assert_allclose(results.benchmark, [1., 1.03])

    def test_missing_benchmark_session_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "index.csv"
            p.write_text("date,close\n2025-03-03,10\n2025-03-05,11\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "calendars"):
                read_benchmark(p, pd.date_range("2025-03-03", periods=3))

    def test_risk_and_tail_statistics_include_initial_equity(self):
        r = np.array([-.1, .04, -.02])
        metrics = engine.performance(r, np.zeros_like(r))
        self.assertAlmostEqual(metrics["max_drawdown"], -.1)
        self.assertAlmostEqual(metrics["daily_cvar95_loss"], .1)

    def test_no_score_tilt_without_mature_history_or_agreement(self):
        k = len(FEATURES)
        prior = np.full(k, 1/k)
        np.testing.assert_allclose(consensus(np.ones((11, k)), 12, 36), prior)
        x = np.ones((36, k))
        x[-12:, ::2] *= -1
        x[:, 1::2] = 0
        np.testing.assert_allclose(consensus(x, 12, 36), prior)


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = engine.load_config(None, None, None)
        cls.data = load_bundle(cls.cfg)
        cls.signals = engine.build_signals(cls.data, cls.cfg)

    def test_signal_calendar_and_monthly_information(self):
        self.assertEqual(len(self.signals), 97)
        self.assertEqual(self.signals[-1].date, pd.Timestamp(AS_OF))
        self.assertIsNone(self.signals[-1].execute_index)
        for s in self.signals[:-1]:
            self.assertEqual(s.execute_index, s.index + 1)
            self.assertNotEqual(s.date.month, self.data.dates[s.execute_index].month)
            self.assertGreater(s.eligible.sum(), 100)

    def test_untraded_split_preserves_value_and_no_backfill_before_first_trade(self):
        from market_data import adjusted_prices
        daily = {key: pd.DataFrame(x) for key, x in {
            "close": [[10., 8.], [10., 8.], [10., 8.], [5.25, 4.]],
            "adj_factor": [[1., 1.], [2., 1.], [2., 2.], [2., 2.]],
            "vol": [[1, 0], [0, 0], [0, 0], [1, 1]]}.items()}
        current = adjusted_prices(daily)
        np.testing.assert_array_equal(current.iloc[:, 0], [10., 10., 10., 10.5])
        self.assertTrue(current.iloc[:3, 1].isna().all())
        self.assertAlmostEqual(current.iloc[3, 1], 8.)
        np.testing.assert_array_equal(adjusted_prices(daily, legacy=True).iloc[:, 0], [10., 20., 20., 10.5])
        changed = {k: frame.iloc[:3] for k, frame in daily.items()}
        pd.testing.assert_frame_equal(adjusted_prices(changed), current.iloc[:3])

    def test_resume_uses_the_last_trade_instead_of_a_false_limit_down(self):
        from market_data import adjusted_prices
        b = self.data
        day, col = b.dates.get_loc("2015-09-17"), np.flatnonzero(b.codes == "600446.SH")[0]
        resume = b.dates.get_loc("2015-10-28")
        self.assertFalse(b.frames["vol"].iloc[day:resume, col].any())
        np.testing.assert_array_equal(b.marks[day:resume, col], b.marks[day-1, col])
        old = adjusted_prices({k: v.iloc[:, [col]] for k, v in b.frames.items()}, legacy=True)
        self.assertGreater(old.iloc[day, 0]/old.iloc[day-1, 0]-1, 2.)
        self.assertAlmostEqual(b.marks[resume, col]/b.marks[resume-1, col],
                               37.19*16.248/(101.55*5.41), places=10)
        buy, sell = engine.trade_masks(b, resume, self.cfg)
        self.assertFalse(buy[col])
        self.assertTrue(sell[col])

    def test_momentum_window_starting_in_a_halt_finds_the_last_print(self):
        b, cfg = self.data, self.cfg
        examples = 0
        for signal in self.signals:
            start = signal.index-cfg["history_window"]
            stale = signal.eligible & (b.frames["vol"].iloc[start].to_numpy() == 0)
            if stale.any():
                independent = engine.independent_causal_signal(b, signal.index, cfg)
                np.testing.assert_array_equal(signal.eligible, independent.eligible)
                np.testing.assert_allclose(signal.raw[stale, 2], independent.raw[stale, 2], atol=1e-10)
                examples += int(stale.sum())
        self.assertGreater(examples, 0)

    def test_adjustment_is_not_a_limit_down(self):
        b = self.data
        fields = {name: pd.DataFrame(v) for name, v in {
            "close": [[10.], [5.]], "adj_factor": [[1.], [2.]],
            "vol": [[True], [True]], "is_st": [[0], [0]]}.items()}
        tiny = replace(b, frames=fields, codes=np.array(["600000.SH"]), marks=np.full((2, 1), 10.))
        buy, sell = engine.trade_masks(tiny, 1, self.cfg)
        self.assertTrue(buy[0] and sell[0])

    def test_future_perturbation_rebuilds_every_signal_up_to_cutoff(self):
        # 从输入端改动未来价格与估值，重新生成整条因子和学习路径。
        b = self.data
        cutoff = self.signals[48].index
        frames = b.frames.copy()
        for key in ("close", "pb", "pe_ttm", "amount", "total_mv"):
            f = frames[key].copy()
            f.iloc[cutoff + 1:] = f.iloc[cutoff + 1:] * 1.7 + 10
            frames[key] = f
        from market_data import adjusted_prices
        adj = adjusted_prices(frames)
        changed = replace(b, frames=frames, adjusted=adj, marks=adj.fillna(0.).to_numpy())
        altered = engine.build_signals(changed, self.cfg)
        self.assertFalse(np.allclose(b.marks[-1], changed.marks[-1]))

        def replay(data, signals):
            masks = {s.execute_index: engine.trade_masks(data, s.execute_index, self.cfg)
                     for s in signals if s.execute_index is not None}
            return walk_forward(data, signals, self.cfg, masks, engine.one_period_labels)

        initial, audit = replay(b, self.signals)
        revised, revised_audit = replay(changed, altered)
        date = b.dates[cutoff]
        pd.testing.assert_frame_equal(audit[audit.signal_date <= date],
                                      revised_audit[revised_audit.signal_date <= date])
        self.assertTrue((audit.last_label_end.isna() | (audit.last_label_end <= audit.signal_date)).all())
        for s, modified in zip(self.signals[:49], altered[:49]):
            np.testing.assert_array_equal(s.eligible, modified.eligible)
            np.testing.assert_allclose(s.z, modified.z, equal_nan=True)
            for name, score in initial[s.index].scores.items():
                np.testing.assert_allclose(score, revised[s.index].scores[name], atol=1e-12)
            self.assertEqual(market_breadth(b, s), market_breadth(changed, modified))
            np.testing.assert_allclose(peer_score(b, s), peer_score(changed, modified))


if __name__ == "__main__":
    unittest.main()
