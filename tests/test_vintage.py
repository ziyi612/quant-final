"""跨行情来源的日期、历史拼接、估值可见性和账户集合。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import vintage_inputs as inputs
import vintage_study as study


class VintageData(TestCase):
    def test_only_earlier_returns_are_spliced(self):
        prices = np.array([[0., 0., 0., 1., .8]]).T
        first, prior = np.array([1]), np.array([3])
        returns = np.array([[0, 0, 10000000, 8000000, 0]], np.int32).T
        updated = inputs.splice(prices, first, prior, returns)
        np.testing.assert_allclose(updated[:, 0], [0., 1., 1.1, 1.1, .88])
        returns[3:] = -3000000
        np.testing.assert_array_equal(updated, inputs.splice(prices, first, prior, returns))
        prices[-1] = .7
        np.testing.assert_array_equal(updated[:-1], inputs.splice(prices, first, prior, returns)[:-1])
        self.assertEqual(prices[2, 0], 0.)

    def test_overlapping_missing_or_ruined_series_fail(self):
        prices = np.array([[0., 0., 1., .8]]).T
        first, prior = np.array([0]), np.array([2])
        returns = np.zeros_like(prices, np.int32)
        for bad in (np.ones_like(prices), 0.*prices):
            with self.assertRaises(ValueError):
                inputs.splice(bad, first, prior, returns)
        returns[1] = -100000000
        with self.assertRaises(ValueError):
            inputs.splice(prices, first, prior, returns)

    def test_offline_inputs_require_earlier_announcements(self):
        data = ROOT/"data"
        pack = inputs.read(data)
        report = study.gaps(pack)
        self.assertEqual((len(report), report.restored.sum()), (25, 44720))
        self.assertTrue((report["first"] < report.old_first).all())
        self.assertTrue((report.restored > 0).all())
        days, codes, dates = inputs.axes(data)
        with self.assertRaises(ValueError):
            inputs.validate(dict(pack, last_known=pack["dates"]), days, codes, dates)
        with self.assertRaises(ValueError):
            inputs.validate(dict(pack, profiles=pack["profiles"][:, :1]), days, codes, dates)
        with self.assertRaises(ValueError):
            inputs.validate(dict(pack, recovered=pack["recovered"][::-1]), days, codes, dates)

    def test_restored_rows_count_only_actual_trades_before_old_quotes(self):
        days = pd.date_range("2019-01-01", periods=5)
        pack = dict(days=days, first=np.array([0, 1]), prior=np.array([3, 4]), recovered=["x", "y"],
                    flags=np.array([[1, 0], [0, 1], [3, 1], [1, 3], [1, 1]]))
        np.testing.assert_array_equal(study.gaps(pack).restored, [2, 3])

    def test_combined_jobs_do_not_treat_development_as_new_validation(self):
        jobs = [j for c in inputs.CALENDARS for j in study.jobs(c, False)]
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(len(jobs), 12)
        self.assertTrue(all(pd.Timestamp(j[1]) >= inputs.START for j in jobs))
        self.assertEqual(list(study.jobs("jitter", True)), [])
        self.assertEqual(list(study.jobs("regular", True)),
                         [("frozen", "2020-01-01", "2025-12-31", 100000000, 5, False)])
