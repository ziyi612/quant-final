from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

from tempfile import TemporaryDirectory

import earnings as eg
import mixed_forward as mf


def reports():
    x = pd.DataFrame([
        ("600000.SH", 2023*4, "20230402", 1., 20., 7.),
        ("600000.SH", 2023*4, "20230404", 17., 90., 8.),
        ("600000.SH", 2024*4, "20240403", 3., 26., -1.),
        ("600000.SH", 2024*4+1, "20240801", 9., 70., -5.),
        ("600000.SH", 2023*4+1, "20240806", 19., 6., -9.),
        ("600001.SH", 2024*4, "20240405", 3., 9., 1.)],
        columns=["code", "q", "day", *eg.FIELDS])
    x.day = pd.to_datetime(x.day)
    return x


class EarningsTest(TestCase):
    def test_first_report_only_and_no_late_comparative(self):
        x = eg.first_reports(reports().iloc[::-1])
        a = x[(x.code == "600000.SH") & (x.end == "2024-03-31")].iloc[0]
        self.assertEqual((a.roe_change, a.margin_change, a.sales_growth), (2., 6., -1.))
        b = x[x.end == "2024-06-30"].iloc[0]
        self.assertTrue(np.isnan(b.roe_change) and np.isnan(b.margin_change))
        duplicate = pd.concat([reports(), reports().iloc[:1]])
        with self.assertRaises(ValueError):
            eg.first_reports(duplicate)
        x = reports()
        x.loc[0, "day"] = pd.Timestamp("2023-03-31")
        with self.assertRaises(ValueError):
            eg.first_reports(x)

    def test_publication_lag_missing_predecessor_and_expiry(self):
        x = eg.first_reports(reports())
        days = pd.to_datetime(["2024-04-03", "2024-04-04", "2024-04-05", "2024-04-06",
                               "2024-08-01", "2024-08-07", "2025-03-01"])
        a, stamp = eg.snapshots(x, days, ["600000.SH", "600001.SH", "600002.SH"])
        self.assertTrue(np.isnan(a[0]).all())
        np.testing.assert_array_equal(a[1, 0], [2., 6., -1.])
        self.assertTrue(np.isnan(a[2, 1]).all())
        self.assertEqual(a[3, 1, -1], 1.)
        self.assertEqual(a[4, 0, -1], -1.)
        self.assertEqual(a[5, 0, -1], -5.)
        self.assertTrue(np.isnan(a[5, 0, 0]))
        self.assertTrue(np.isnan(a[-1]).all() and np.isnan(a[:, -1]).all())
        self.assertTrue(np.isnat(stamp[-1]).all())
        np.testing.assert_array_equal(stamp[5, 0], np.datetime64("2024-08-01"))
        with self.assertRaises(ValueError):
            eg.snapshots(x, days[::-1], ["600000.SH"])

    def test_future_statements_cannot_change_prior_values(self):
        x = eg.first_reports(reports())
        z = x.copy()
        z.loc[z.day >= "2024-04-05", list(eg.FACTORS)] = 10000.
        days = pd.to_datetime(["2024-04-04", "2024-04-05", "2024-04-09"])
        a, b = (eg.snapshots(v, days, ["600000.SH", "600001.SH"])[0] for v in (x, z))
        np.testing.assert_array_equal(a[:2], b[:2])
        self.assertNotEqual(a[-1, 1, 2], b[-1, 1, 2])

    def test_orthogonal_cross_section_and_neutral_fallback(self):
        rng = np.random.default_rng(123)
        raw = rng.normal(size=(100, 3))
        score, size, adv, vol = rng.normal(size=(4, 100))
        groups = rng.integers(0, 3, 100)
        x = [score, size, np.exp(adv), np.exp(vol), groups]
        z = eg.residual(raw, *x)
        self.assertAlmostEqual(z.std(), 1.)
        np.testing.assert_allclose(np.vstack([score, size, adv, vol, groups == 0, groups == 1,
                                              groups == 2])@z, 0., atol=1.e-10)
        np.testing.assert_array_equal(eg.residual(raw*np.nan, *x), np.zeros(100))
        with self.assertRaises(ValueError):
            eg.residual(raw, score, size, -np.exp(adv), np.exp(vol), groups)

    def test_historical_cutoff_and_forward_increment(self):
        x = eg.first_reports(reports())
        later = pd.DataFrame([{"code": "600000.SH", "end": pd.Timestamp("2025-12-31"),
                               "day": pd.Timestamp("2026-03-05"), **dict.fromkeys(eg.FACTORS, 5.)}])
        whole = pd.concat([x, later], ignore_index=True)
        with TemporaryDirectory() as root:
            folder = Path(root)
            with self.assertRaises(ValueError):
                eg.pack(whole, folder/eg.FILE)
            eg.pack(x, folder/eg.FILE)
            mf.save_increment(folder, whole)
            self.assertEqual(len(mf.reports(folder)), len(whole))
            with self.assertRaises(ValueError):
                eg.read(folder, file=mf.FILE)
            whole.loc[0, "sales_growth"] += 1.
            with self.assertRaises(AssertionError):
                mf.save_increment(folder, whole)

    def test_bundled_data_separation(self):
        data = Path(__file__).resolve().parents[1]/"data"
        x = eg.read(data)
        frame = mf.reports(data)
        self.assertEqual(len(x), 257115)
        self.assertEqual(len(frame)-len(x), 16209)
        self.assertTrue(x.day.le(eg.END).all())
        pd.testing.assert_frame_equal(frame.iloc[:len(x)], x)
        self.assertTrue(frame.day.iloc[len(x):].gt(eg.END).all())
