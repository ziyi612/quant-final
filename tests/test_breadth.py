"""手算仓位、未来信息隔离和独立输入检验。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import breadth
import breadth_study
import extra_global
import global_check
import market_data
import research as r
import sh_recent
import sweep_study


class BreadthTests(unittest.TestCase):
    def test_fixed_cost_and_empty_transaction_log(self):
        scenarios = list(sweep_study.scenarios())
        self.assertEqual(len(scenarios), 9)
        self.assertEqual({fee for *_, fee in scenarios}, {5})
        empty = pd.DataFrame(columns=["principal", "fee"])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            with self.assertRaises(ValueError):
                breadth_study.save({"transactions": empty}, out)
            with self.assertRaises(ValueError):
                breadth_study.save({"transactions": pd.DataFrame()}, out, allow_empty=("transactions",))
            breadth_study.save({"transactions": empty}, out, allow_empty=("transactions",))
            saved = pd.read_csv(out/"transactions.csv")
            self.assertEqual(list(saved), ["principal", "fee"])
            self.assertTrue(saved.empty)

    def test_slowdown_and_stress(self):
        # 季度八成上涨、月度两成上涨、波动不变。趋势衰减为 0.6。
        z = breadth.budgets(.9, .5, .2, .8, .01, .01)
        self.assertAlmostEqual(z["ceiling"], .55)
        self.assertAlmostEqual(z["combined"], .55)
        self.assertAlmostEqual(z["ordered"], .55)
        self.assertEqual(breadth.budgets(1., 0., 0., 1., .01, .01)["ordered"], .25)
        z = breadth.budgets(.4, .6, .1, .2, .015, .01)
        self.assertAlmostEqual(z["decline"], .48)
        self.assertAlmostEqual(z["shock"], .9)
        self.assertAlmostEqual(z["combined"], 1.-.75*.69)
        self.assertEqual(z["ordered"], .4)

    def test_recovery_needs_confirmation(self):
        z = breadth.budgets(.4, .6, .2, .1, .01, .01)
        self.assertEqual(z["ordered"], .75)
        self.assertEqual(breadth.budgets(.4, .6, .2, .2, .01, .01)["ordered"], .75)
        self.assertEqual(breadth.budgets(.4, .2, .2, .1, .01, .01)["ordered"], .4)
        self.assertEqual(breadth.budgets(.4, .5, 1/3, .1, .01, .01)["ordered"], .4)
        self.assertEqual(breadth.budgets(.9, .5, .2, .1, .01, .01)["ordered"], .9)
        for x in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                breadth.budgets(.7, .2, x, .3, .01, .01)

    def test_limits_on_paths(self):
        rng = np.random.default_rng(272)
        for _ in range(200):
            base = rng.uniform(.25, 1)
            s = breadth.budgets(base, *rng.random(5))
            self.assertLessEqual(s["defense"], base)
            self.assertLessEqual(s["combined"], s["ceiling"])
            self.assertGreaterEqual(s["rebound"], base)
            for k in ("combined", "ordered", "ceiling", "defense", "rebound"):
                self.assertTrue(.25 <= s[k] <= 1.)

    def test_signal_boundary(self):
        days = pd.bdate_range("2020-01-02", periods=80)
        p = np.ones((len(days), 4))
        p[63] = [1., 1.1, .9, 1.]
        b = SimpleNamespace(dates=days, marks=p)
        s = SimpleNamespace(index=63, date=days[63], eligible=np.array([True, True, False, False]), execute_index=64)
        stats = pd.DataFrame([dict(signal_date=days[63], confirmed=.8)])
        first = breadth.augment(b, [s], stats)
        self.assertEqual(first.week.iat[0], .5)
        self.assertEqual(first.quarter.iat[0], .5)
        p[64:] = np.nan
        p[:, 2:] = -1
        pd.testing.assert_frame_equal(first, breadth.augment(b, [s], stats))
        p[0, 0] = 0.
        with self.assertRaises(ValueError):
            breadth.augment(b, [s], stats)
        s.date = days[64]
        with self.assertRaises(ValueError):
            breadth.augment(b, [s], stats)

    def test_auction_bands_and_singleton(self):
        bands = market_data.auction_bands(np.array(["600000.SH", "300001.SZ", "839680.BJ"]))
        limits = market_data.price_limits(bands, pd.Timestamp("2025-05-06"), np.ones(3, bool), r.DEFAULT_CONFIG)
        np.testing.assert_array_equal(limits, [.048, .198, .298])
        z = r.preprocess(np.ones((2, 4)), np.array([True, False]), r.DEFAULT_CONFIG)
        np.testing.assert_array_equal(z[0], np.zeros(4))
        self.assertTrue(np.isnan(z[1]).all())

    def test_archives(self):
        zz = sh_recent.audit(ROOT/"data")
        self.assertEqual(zz[zz.scope.eq("traded")].changed.sum(), 28191)
        for module in (global_check, extra_global):
            x = module.read(ROOT/"data")
            self.assertEqual(set(x.market), set(module.MARKETS))
            self.assertTrue((x.exit < pd.Timestamp("2026-01-01")).all())
            self.assertTrue((x.entry > x.date).all())
            self.assertTrue((x.ret_zero <= x.ret).all())
            self.assertTrue((x.groupby(["market", "gaps"]).size() >= 60).all())


if __name__ == "__main__":
    unittest.main()
