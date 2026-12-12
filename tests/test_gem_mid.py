"""早期创业板的月中决策与月末行情对齐。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import early_chinext
import gem_mid


class GemMidmonth(TestCase):
    def test_calendar(self):
        dates = pd.DatetimeIndex(early_chinext.calendar(ROOT/"data")[0])
        ix = gem_mid.months(dates)
        self.assertEqual(len(ix), 60)
        self.assertEqual(dates[ix[0]], pd.Timestamp("2011-01-14"))
        self.assertEqual(dates[ix[-1]], pd.Timestamp("2015-12-15"))
        self.assertTrue((dates[ix].day <= 15).all() and (dates[ix+1].day > 15).all())
        with self.assertRaises(ValueError):
            gem_mid.months(dates[::-1])

    def test_pairing(self):
        data = ROOT/"data"
        base, regular, _ = early_chinext.early_inputs(data)
        b, ss, px, x = gem_mid.inputs(data)
        self.assertTrue(base.dates.equals(b.dates))
        for key in ("codes", "ipo", "out", "marks"):
            np.testing.assert_array_equal(getattr(base, key), getattr(b, key))
        self.assertEqual(x.shape, (60, 2, 487))
        self.assertEqual(len(px), 60)
        self.assertTrue(0 < min(s.eligible.sum() for s in ss) < 100)
        for s, m in zip(regular, ss, strict=True):
            self.assertEqual(b.dates[s.execute_index].to_period("M"), m.date.to_period("M"))
            self.assertGreater(m.index, s.execute_index+1)
            self.assertEqual(m.execute_index, m.index+1)
            price, status = px[b.dates[m.index+2]]
            np.testing.assert_array_equal(np.isfinite(price), status > 0)
