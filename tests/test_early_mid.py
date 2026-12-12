"""历史月中样本的时序、对齐、可用性检验，不运行回测。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import early_mid as mid
import history


class EarlyMidTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/"data"/"history.npz", allow_pickle=False) as src:
            cls.days = pd.DatetimeIndex(src["dates"])

    def test_calendar(self):
        days = self.days
        ix = mid.months(days)
        self.assertEqual(len(ix), 132)
        self.assertEqual(str(days[ix[0]].date()), "2005-02-04")
        self.assertEqual(str(days[ix[0]+1].date()), "2005-02-16")
        self.assertEqual(str(days[ix[-1]].date()), "2016-01-15")
        for i, month in zip(ix, pd.period_range("2005-02", "2016-01", freq="M"), strict=True):
            anchor = month.start_time + pd.Timedelta(days=14)
            self.assertLessEqual(days[i], anchor)
            self.assertGreater(days[i+1], anchor)
            self.assertEqual(days[i+2].to_period("M"), month)
        for bad in (days[:-1], days[::-1], days[days.to_period("M") != pd.Period("2006-01")]):
            with self.assertRaises(ValueError):
                mid.months(bad)

    def test_history_alignment(self):
        data = ROOT/"data"
        ix = mid.months(self.days)
        for market in history.MARKETS:
            with self.subTest(market=market):
                b, ss, px, x = mid.inputs(data, market)
                old, _, _ = history.load(data/"history.npz", market)
                self.assertTrue(b.dates.equals(old.dates))
                for field in ("codes", "ipo", "out", "marks"):
                    np.testing.assert_array_equal(getattr(b, field), getattr(old, field))
                self.assertEqual([s.index for s in ss], ix.tolist())
                self.assertEqual([s.execute_index for s in ss], (ix+1).tolist())
                self.assertEqual(list(px), self.days[ix+2].tolist())
                self.assertEqual(x.shape, (132, 2, len(b.codes)))
                for field in ("pb", "pe_ttm", "total_mv"):
                    np.testing.assert_array_equal(np.flatnonzero(b.frames[field].notna().any(axis=1)), ix)
                del b, ss, px, x, old
