"""核对第十个交易日、两次撮合的时点以及与原时钟的重合情况。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import midmonth
import tenth


class TenthDayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates = pd.DatetimeIndex(midmonth.calendar_data(ROOT/"data", True)[0])

    def test_entire_calendar(self):
        dates = self.dates
        ix = tenth.months(dates)
        self.assertEqual(dates[ix[0]], pd.Timestamp("2005-02-23"))
        self.assertEqual(dates[ix[-1]], pd.Timestamp("2015-12-14"))
        overlap = 0
        for i, month in zip(ix, pd.period_range("2005-02", "2015-12", freq="M"), strict=True):
            days = dates[dates.to_period("M") == month]
            self.assertTrue(dates[i:i+3].equals(days[9:12]))
            self.assertNotIn(dates[i], (days[4], days[-1]))
            overlap += int(dates[i] == days[days.day <= 15][-1])
        self.assertEqual(overlap, 41)
        with self.assertRaises(ValueError):
            tenth.months(dates[dates.to_period("M") != pd.Period("2007-03")])

    def test_snapshots_and_orders(self):
        ix = tenth.months(self.dates)
        for market in ("sh", "sz"):
            with self.subTest(market=market):
                b, ss, px, x = tenth.inputs(ROOT/"data", market)
                self.assertTrue(b.dates.equals(self.dates))
                self.assertEqual(x.shape, (131, 2, len(b.codes)))
                self.assertEqual([s.index for s in ss], ix.tolist())
                self.assertEqual([s.execute_index for s in ss], (ix+1).tolist())
                self.assertEqual(list(px), b.dates[ix+2].tolist())
                for prices, flags in px.values():
                    np.testing.assert_array_equal(np.isfinite(prices), flags > 0)
                for field in midmonth.MONTHLY:
                    np.testing.assert_array_equal(np.flatnonzero(b.frames[field].notna().any(axis=1)), ix)
                self.assertTrue(all(s.eligible.any() for s in ss))
                del b, ss, px, x
