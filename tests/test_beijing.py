"""不联网，不要求本机持有可选的北交所原始行情。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import beijing as bj


class BeijingInputs(TestCase):
    def test_risk_warning_does_not_backfill(self):
        dates = pd.DatetimeIndex(["2025-04-29", "2025-04-30", "2025-05-06", "2025-05-07"])
        codes = np.array(["839680.BJ", "920002.BJ", "835305.BJ"])
        np.testing.assert_array_equal(bj.warnings(dates, codes),
                                      [[0, 0, 0], [0, 0, 0], [1, 0, 1], [1, 0, 1]])

    def test_missing_valuation_uses_only_released_report(self):
        before = bj.disclosed("2023-08-24", 10.)
        after = bj.disclosed("2023-08-25", 10.)
        self.assertAlmostEqual(before[0], 669999000/608919904.19)
        self.assertAlmostEqual(after[0], 669999000/628759163.20)
        self.assertAlmostEqual(after[1], 669999000/(62911632.00+12015010.42-17591743.46))
        self.assertAlmostEqual(after[2], 66999.9)
        self.assertTrue(np.isnan(bj.disclosed("2024-10-31", 10.)[1]))
        with self.assertRaises(ValueError):
            bj.disclosed("2025-04-30", 10.)

    def test_calendar_and_valuation_guard(self):
        data = {k: np.ones((33, 271)) for k in bj.FIELDS}
        before = bj.digest(data)
        data["pb"][4, 2] = np.nan
        self.assertNotEqual(before, bj.digest(data))
        data["pe_ttm"][0, 1] = np.inf
        with self.assertRaises(ValueError):
            bj.digest(data)
        data["pe_ttm"] = np.ones((32, 271))
        with self.assertRaises(ValueError):
            bj.digest(data)
