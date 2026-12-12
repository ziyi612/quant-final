"""月末前三日的时间对齐及缺失月份测试。"""
from pathlib import Path
import sys
from unittest import TestCase

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import before_end as b


class BeforeEndTests(TestCase):
    def test_fourth_last_trading_session_holiday(self):
        days = pd.bdate_range("2015-01-01", "2025-12-31")
        days = days[~days.isin(pd.to_datetime(["2019-12-31", "2025-12-30"]))]
        ix = b.months(days)
        self.assertEqual(len(ix), 96)
        for i, period in zip(ix, pd.period_range(b.FIRST, b.LAST, freq="M"), strict=True):
            self.assertTrue(days[i:i+4].equals(days[days.to_period("M") == period][-4:]))

    def test_missing_or_early_calendar_rejected(self):
        days = pd.bdate_range("2015-01-01", "2025-12-31")
        for bad in (days[:-1], days[::-1], days[days.to_period("M") != pd.Period("2019-06")]):
            with self.assertRaises(ValueError):
                b.months(bad)
        with self.assertRaises(ValueError):
            b.months(days, early=True)
