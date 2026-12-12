"""检查增量限价掩码的舍入、改革时点和收紧方向。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import auction_guard as a


class LimitTest(TestCase):
    def test_half_cent_rounds_up(self):
        up, down = a.nominal_limits(np.array([125, 210, 107]), np.array([10, 5, 20]))
        np.testing.assert_array_equal(up, [138, 221, 128])
        np.testing.assert_array_equal(down, [113, 200, 86])

    def test_growth_reform_and_legacy_exit(self):
        days = pd.to_datetime(["2020-08-21", "2020-08-24"])
        codes = np.array(["600000.SH", "688001.SH", "300001.SZ", "300090.SZ"])
        st = np.ones((2, 4), dtype=bool)
        np.testing.assert_array_equal(a.rates(days, codes, st), [[5, 20, 5, 5], [5, 20, 20, 10]])

    def test_only_stricter_and_no_next_close_signal_at_open(self):
        x = np.array([1, 2, 4, 8, 0], dtype=np.uint8)
        b = SimpleNamespace(restrictions={1: (True, x), 2: (False, x)})
        allowed = np.array([True, True, True, True, False])
        for k, side in enumerate(("buy", "sell", "next_open", "next_close")):
            target = allowed.copy()
            target[k] = False
            day = 1 if k < 2 else 2
            np.testing.assert_array_equal(a.GuardedBundle.restrict_auction(b, day, side, allowed), target)
            with self.assertRaises(ValueError):
                a.GuardedBundle.restrict_auction(b, 3-day, side, allowed)
