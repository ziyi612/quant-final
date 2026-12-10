"""双阶段委托、异源数据和跨年持仓的边界测试。"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import research as r
from adaptive import local_percentile, sliding_scores
from continuation import extend_bundle, known_capital, read_extension
from execution import clear_at_close, fund_at_open, plan, settle_at_close
from replication import portfolio_models, predict, simulate, target_for_signal


class FundingTests(unittest.TestCase):
    def setUp(self):
        self.units = np.array([.8, 0., 0.])
        self.prior = np.ones(3)
        self.allowed = np.ones(3, bool)
        self.orders = plan(self.units, .2, self.prior, np.array([0., .5, .5]), self.prior,
                           np.full(3, 1.1))

    def test_no_proceeds_from_blocked_sale_or_recycling_rejected_purchase(self):
        funded = fund_at_open(self.orders, self.prior, np.array([False, True, True]), .2, .0015)
        self.assertAlmostEqual(funded.cash, .2)
        self.assertAlmostEqual(funded.reserve, .2)
        rejected = settle_at_close(funded, self.units, self.prior, np.array([True, False, True]), .0015)
        self.assertAlmostEqual(rejected.units[0], .8)
        self.assertEqual(rejected.units[1], 0.)
        self.assertAlmostEqual(rejected.units[2], funded.buy[2])
        self.assertEqual(rejected.cancelled, 1)
        self.assertGreater(rejected.cash, .1)

    def test_close_cannot_resize_funded_orders(self):
        opening = np.array([.97, 1., 1.])
        funded = fund_at_open(self.orders, opening, self.allowed, .2, .0015)
        self.assertAlmostEqual(funded.cash, .2+.8*.97*.9985)
        left = settle_at_close(funded, self.units, np.array([1., .93, .94]), self.allowed, .0015)
        right = settle_at_close(funded, self.units, np.array([.9, 1.08, 1.09]), self.allowed, .0015)
        np.testing.assert_array_equal(left.units, right.units)
        self.assertLess(right.cash, left.cash)
        self.assertGreaterEqual(right.cash, 0.)
        self.assertAlmostEqual(left.open_pnl, .8*(.97-1))
        self.assertAlmostEqual(left.sells.sum(), .8*.97)
        skipped = settle_at_close(funded, self.units, np.array([1., 1.11, 1.]), self.allowed, .0015)
        self.assertEqual(skipped.units[1], 0.)
        self.assertEqual(skipped.units[2], left.units[2])

    def test_prefunded_and_clearing_orders_cannot_breach_adv(self):
        limits = np.array([.02, .02, 0.])
        orders = plan(self.units, .2, self.prior, np.array([0., .5, .5]), limits, np.full(3, 1.10))
        funded = fund_at_open(orders, self.prior, self.allowed, .2, 0.)
        marks = np.array([1.04, 1.1, 1.03])
        for fill in (settle_at_close(funded, self.units, marks, self.allowed, 0.),
                     clear_at_close(orders, self.units, .2, marks, self.allowed, self.allowed, 0.)):
            self.assertTrue((fill.buys+fill.sells <= limits+1e-12).all())
            self.assertEqual(fill.units[2], 0.)
            self.assertAlmostEqual(fill.cash+fill.units@marks, .2+self.units@marks+fill.open_pnl)

    def test_capital_requires_both_dates(self):
        rows = [("2025-09-30", "2025-10-10", 123), ("2025-09-30", "2025-12-30", 140),
                ("2025-06-30", "2025-12-30", 150), ("2025-12-31", "2025-12-31", 160),
                ("2026-01-01", "2025-12-29", 170)]
        self.assertIsNone(known_capital(rows, "2025-10-10"))
        self.assertEqual(known_capital(rows, "2025-12-31")[-1], 140)
        self.assertEqual(known_capital(rows, "2026-01-02")[-1], 170)

    def test_local_rank_is_order_independent_and_missing_is_neutral(self):
        values = np.array([1., 2., 1., 8., 0., np.nan, 5.])
        size = np.arange(7.)
        idx = np.array([1, 6, 4, 5, 2, 3, 0])
        ranks = local_percentile(values, size, groups=2)
        np.testing.assert_array_equal(ranks[idx], local_percentile(values[idx], size[idx], groups=2))
        self.assertEqual(ranks[5], 0.)
        np.testing.assert_array_equal(local_percentile(np.ones(7), size), np.zeros(7))


class RotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = r.load_config(None, None, None)
        source = r.load_bundle(config)
        x = read_extension(ROOT/"data"/"forward.npz", source)
        cls.bundle = extend_bundle(source, x, config["history_window"])
        cls.opening = dict(zip(pd.DatetimeIndex(x["first"]), x["opening"]))
        cls.cfg = dict(config, backtest_start="2026-01-01", backtest_end="2026-06-04")
        cls.signals = [s for s in r.build_signals(cls.bundle, cls.cfg) if s.execute_index is not None]
        cls.forecasts = {s.index: predict(cls.bundle, s) for s in cls.signals}

    def test_complete_months_and_preserved_delistings(self):
        self.assertEqual(len(self.signals), 6)
        self.assertEqual(self.signals[-1].date, pd.Timestamp("2026-05-29"))
        self.assertEqual(self.signals[0].eligible.sum(), 2128)
        self.assertEqual((self.bundle.out >= np.datetime64("2026-01-01")).sum(), 2)
        for s in self.signals:
            self.assertIn(self.bundle.dates[s.execute_index], self.opening)
            self.assertGreater(s.eligible.sum(), 2000)

    def test_market_data_after_cutoff_cannot_change_earlier_orders(self):
        b = self.bundle
        cut = self.signals[3].index
        fields = {key: frame.copy() for key, frame in b.frames.items()}
        for key in ("amount", "pe_ttm", "pb", "total_mv", "close"):
            fields[key].iloc[cut+1:] *= 1.5
        changed = b.adjusted.copy()
        changed.iloc[cut+1:] *= 1.5
        alt = replace(b, frames=fields, adjusted=changed, marks=changed.fillna(0.).to_numpy())
        later = [s for s in r.build_signals(alt, self.cfg) if s.execute_index is not None]
        other = {s.index: predict(alt, s) for s in later}
        for orig, new in zip(self.signals[:4], later[:4]):
            np.testing.assert_array_equal(orig.eligible, new.eligible)
            for k, v in sliding_scores(b, orig).items():
                np.testing.assert_allclose(v, other[new.index].scores[k])
        spec = portfolio_models(self.cfg)["balanced_ladder"]
        initial = simulate(b, self.signals, self.forecasts, spec, self.cfg, self.opening, "staged")
        modified = simulate(alt, later, other, spec, self.cfg, self.opening, "staged")
        for before, after in zip(initial[:2], modified[:2]):
            pd.testing.assert_frame_equal(before.loc[before.date <= b.dates[cut]],
                                          after.loc[after.date <= b.dates[cut]])
        self.assertNotAlmostEqual(initial[0].nav.iloc[-1], modified[0].nav.iloc[-1])

    def test_basket_vintages_obey_current_eligibility_and_caps(self):
        held = np.zeros(len(self.bundle.codes), bool)
        state = {"history": [], "front": held, "balanced": held}
        spec = portfolio_models(self.cfg)["balanced_ladder"]
        for s in self.signals:
            target = target_for_signal(self.bundle, s, self.forecasts, spec, self.cfg, held, state)
            self.assertTrue((target[~s.eligible] == 0).all())
            self.assertLessEqual(target.max(), .02+1e-12)
            self.assertLessEqual(target.sum(), 1.+1e-12)
            self.assertLessEqual(len(state["history"]), 3)


if __name__ == "__main__":
    unittest.main()
