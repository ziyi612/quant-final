"""验证替代基金的合并、分红、缺报与历史额度，不使用任何策略收益。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import alternate_inputs as alt


class AlternateTests(TestCase):
    def test_share_adjustment(self):
        dates = pd.bdate_range("2020-05-07", periods=4)
        x = pd.DataFrame(dict(open=[8., 8., 16., 16.], close=[8., 8., 16., 16.],
                              ratio=[1., 1., .5, 1.], amount=2e6, dividend=0., payment=pd.NaT),
                         index=dates)
        z = alt._relative(x, dates)
        np.testing.assert_allclose(z.price_return, 0.)
        np.testing.assert_allclose(z.opening, [0., 1., 1., 1.])

    def test_missing_day_and_capacity(self):
        dates = pd.bdate_range("2020-05-07", periods=43)
        x = pd.DataFrame(dict(open=10., close=10., ratio=1., amount=2.4e6, dividend=0., payment=pd.NaT),
                         index=dates).drop(dates[20])
        x.loc[dates[21], ["open", "close"]] = [10.1, 10.2]
        z = alt._relative(x, dates)
        self.assertEqual(z.adv_millions.iat[19], 2.)
        self.assertFalse(z.adv_millions.iloc[20:40].any())
        self.assertEqual(z.adv_millions.iat[40], 2.)
        self.assertEqual(z.opening.iat[20], 0.)
        self.assertEqual(z.price_return.iat[20], 0.)
        self.assertAlmostEqual(z.opening.iat[21], 1.01)
        self.assertAlmostEqual(z.price_return.iat[21], .02)

    def test_dividend_separation(self):
        dates = pd.bdate_range("2020-05-07", periods=4)
        x = pd.DataFrame(dict(open=[100., 98., 98., 98.], close=[100., 98., 98., 98.],
                              ratio=1., amount=2e6, dividend=[0., 2., 0., 0.], payment=pd.NaT),
                         index=dates)
        with self.assertRaises(ValueError):
            alt._relative(x, dates)
        x.loc[dates[1], "payment"] = dates[3]
        z = alt._relative(x, dates)
        np.testing.assert_allclose(z.price_return+z.income, 0., atol=1e-14)
        np.testing.assert_array_equal(z.wait, [0, 2, 0, 0])

    def test_calendar_and_events(self):
        series = alt.read(ROOT/"data")
        d = series.dates
        self.assertEqual(series.symbols, ("159934.SZ", "511260.SH"))
        self.assertEqual(d[-1], pd.Timestamp("2025-12-31"))
        for j, (start, count) in enumerate(alt.LISTING.values()):
            actual = d[series.traded[:, j]]
            self.assertEqual(len(actual), count)
            self.assertEqual(actual[0], pd.Timestamp(start))
        i = d.get_loc("2018-08-17")
        self.assertTrue(series.traded[i, 0])
        self.assertFalse(series.traded[i, 1])
        self.assertEqual(series.price[i-1, 1], series.price[i, 1])
        self.assertEqual(series.opening[i, 1], 0.)
        self.assertFalse(series.adv[i:i+20, 1].any())
        k = d.get_loc("2025-09-22")
        self.assertAlmostEqual(series.opening[k, 0], 8.359*alt.MERGER/7.823)
        self.assertAlmostEqual(series.price[k, 0]/series.price[k-1, 0], 8.408*alt.MERGER/7.823)
        self.assertFalse(series.income[:, 0].any())
        ex = np.flatnonzero(series.income[:, 1])
        for k, (record, event, pay, cash) in zip(ex, alt.CASH, strict=True):
            self.assertEqual(d[k-1], pd.Timestamp(record))
            self.assertEqual(d[k], pd.Timestamp(event))
            self.assertEqual(d[k+series.wait[k, 1]], pd.Timestamp(pay))
            self.assertAlmostEqual(series.income[k, 1], cash/99.487)
