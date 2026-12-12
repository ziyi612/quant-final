"""按实际交易日复核第四日截面、成交日、数据截止日及持仓成本估计的对齐。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1]/"data"
sys.path.insert(0, str(DATA.parent/"code"))
import fourth
import ownership


class FourthDayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(DATA/"market.npz", allow_pickle=False) as src:
            dates = pd.DatetimeIndex(src["dates"])
        cls.dates = dates[dates <= "2021-12-31"]

    def test_calendar_and_prior_observations(self):
        dates = self.dates
        ix = fourth.months(dates)
        prior = set()
        for i, month in zip(ix, pd.period_range("2016-02", "2021-12", freq="M"), strict=True):
            cells = np.flatnonzero(dates.to_period("M") == month)
            np.testing.assert_array_equal(cells[3:6], np.arange(i, i+3))
            mid = cells[dates[cells].day <= 15][-1]
            for j in (mid, cells[-1], cells[0] if month.year < 2018 else cells[-4]):
                prior.update((j, j+1, j+2))
        self.assertFalse(set(ix) & prior)
        self.assertEqual(sum(bool({i+1, i+2} & prior) for i in ix), 8)
        for bad in (dates[:-1], dates[::-1], dates[dates.to_period("M") != pd.Period("2020-01")]):
            with self.assertRaises(ValueError):
                fourth.months(bad)

    def test_market_inputs_and_alignment(self):
        ix = fourth.months(self.dates)
        for market in ("sh", "sz", "chinext"):
            with self.subTest(market=market):
                [(b, ss, mid, fs, px)], q = fourth.inputs(DATA, market)
                self.assertTrue(b.dates.equals(self.dates))
                self.assertTrue(q.index.equals(self.dates[ix]))
                self.assertEqual(q.index.name, "signal_date")
                self.assertFalse(mid)
                self.assertEqual([s.index for s in ss], ix.tolist())
                self.assertEqual([s.execute_index for s in ss], (ix+1).tolist())
                self.assertEqual(list(px), self.dates[ix+2].tolist())
                self.assertEqual(set(fs), set(ix))
                self.assertTrue(q.ordered.between(.25, 1).all())
                for field in fourth.MONTHLY:
                    np.testing.assert_array_equal(np.flatnonzero(b.frames[field].notna().any(axis=1)), ix)
                for prices, flags in px.values():
                    if market == "sh":
                        self.assertIsNone(flags)
                    else:
                        np.testing.assert_array_equal(np.isfinite(prices), flags > 0)
                profile = fourth.profiles(DATA, market, q)
                self.assertTrue(profile.index.equals(q.index))
                self.assertEqual(tuple(profile), ownership.FIELDS)
                with self.assertRaises(ValueError):
                    fourth.profiles(DATA, market, q.iloc[::-1])
                del b, ss, fs, px
