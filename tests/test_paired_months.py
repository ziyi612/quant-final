from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from paired_months import compare


class PairedMonthsTests(unittest.TestCase):
    def test_matched_days_and_first_close(self):
        days = pd.bdate_range("2018-03-01", "2019-04-30")
        old = pd.Series(np.exp(.1*np.sin(np.arange(len(days)))), index=days)
        new = old*np.exp(.001*np.arange(1, len(days)+1))
        result = compare(old, new)
        self.assertEqual(result["months"], 14)
        self.assertEqual(result["year_wins"], 2)
        self.assertEqual(result["omit_year_wins"], 2)
        for key in ("annual_log_gap", "block6_low", "block6_high"):
            self.assertAlmostEqual(result[key], .252)

    def test_year_omission_and_paired_blocks(self):
        days = pd.date_range("2017-01-01", periods=36, freq="MS")
        old = pd.Series(1., index=days)
        new = old*np.exp(np.repeat([.10, -.15, .05], 12))
        result = compare(old, new)
        self.assertEqual(result, compare(old, new))
        self.assertEqual((result["years"], result["year_wins"]), (3, 2))
        self.assertEqual((result["omit_year_count"], result["omit_year_wins"]), (3, 1))
        self.assertEqual(result["worst_year"], 2018)
        self.assertAlmostEqual(result["worst_year_log_gap"], -.25)
        self.assertLess(result["block6_low"], 0)
        self.assertGreater(result["block6_high"], 0)
        self.assertAlmostEqual(result["block6_low"], -compare(new, old)["block6_high"])

    def test_exact_block_and_ties(self):
        old = pd.Series(1., index=pd.date_range("2017-01-01", periods=6, freq="MS"))
        self.assertEqual(compare(old, old)["year_wins"], 0)
        self.assertEqual(compare(old, old)["omit_year_count"], 0)
        result = compare(old, old*np.exp([.2, -.1, .4, -.6, .3, .1]))
        self.assertAlmostEqual(result["block6_high"], 252*.1/6)
        self.assertAlmostEqual(result["block6_low"], 252*.1/6)

    def test_bad_inputs(self):
        x = pd.Series(1., index=pd.date_range("2016-01-01", periods=12, freq="MS"))
        for bad in (x.iloc[:5], x.drop(x.index[5]), x[::-1], pd.concat([x, x.iloc[-1:]]),
                    x*0., x*np.nan, x*np.inf, x.reset_index(drop=True)):
            with self.assertRaises(ValueError):
                compare(bad, bad)
        with self.assertRaises(ValueError):
            compare(x, x.shift(freq="D"))
