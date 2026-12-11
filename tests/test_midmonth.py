"""测试公历月中取值、信号与成交时序，不依赖源库。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import midmonth as m
from transfer import period_indices


class MidmonthTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/"data"/"market.npz", allow_pickle=False) as src:
            cls.days = pd.DatetimeIndex(src["dates"])

    def test_calendar_includes_holiday_and_weekend_adjustments(self):
        days = self.days
        ix = m.months(days)
        self.assertEqual(len(ix), 96)
        self.assertEqual(days[ix[0]+1], pd.Timestamp("2018-01-16"))
        self.assertIn(pd.Timestamp("2024-02-08"), days[ix])
        for i, period in zip(ix, pd.period_range("2018-01", "2025-12", freq="M"), strict=True):
            anchor = period.start_time+pd.Timedelta(days=14)
            self.assertLessEqual(days[i], anchor)
            self.assertGreater(days[i+1], anchor)
            self.assertEqual(days[i+2].to_period("M"), period)
        with self.assertRaises(ValueError):
            m.months(days[days.to_period("M") != pd.Period("2024-02")])

    def test_unsafe_schedules_rejected(self):
        ix = m.months(self.days)
        s, f = period_indices(self.days, m.FIRST, signal_indices=ix)
        np.testing.assert_array_equal(s, ix)
        np.testing.assert_array_equal(f, ix+1)
        for bad in (ix[::-1], ix[:0], ix.astype(float), [-1], [ix[0], ix[0]+2], [len(self.days)-2]):
            with self.assertRaises(ValueError):
                period_indices(self.days, m.FIRST, signal_indices=bad)

    def test_midmonth_inputs(self):
        ix = m.months(self.days)
        for market in m.SOURCES:
            with self.subTest(market=market):
                b, signals, prices = m.inputs(ROOT/"data", market)
                self.assertTrue(b.dates.equals(self.days))
                self.assertEqual([s.index for s in signals], ix.tolist())
                self.assertEqual([s.execute_index for s in signals], (ix+1).tolist())
                self.assertEqual(list(prices), self.days[ix+2].tolist())
                self.assertTrue(all(s.eligible.sum() >= 100 for s in signals))
                for name in m.MONTHLY:
                    frame = b.frames[name]
                    np.testing.assert_array_equal(np.flatnonzero(frame.notna().any(axis=1)), ix)
                with self.assertRaises(ValueError):
                    m.replay(b, signals[1:], {}, prices, {}, None)
                del b, signals, prices
