from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bar_average as avg
import bar_inputs as bars


class AverageTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-07-05", periods=2)
        self.codes = np.array(["000001.SZ", "600000.SH"])
        self.quotes = np.zeros((4, 48, 3), np.uint32)
        self.quotes[:] = [105, 99, 1_000]
        self.tape = bars.Tape(self.days, self.codes, np.full(4, 100, np.int32), np.zeros(4, bool),
                              self.quotes, used=np.zeros(4, bool))
        self.values = np.full((4, 48), 4, np.uint16)
        self.values[:, 2] = 0
        self.market = avg.Pricing(self.tape, self.values)
        self.trades = np.zeros((2, 48))
        self.trades[:, 1:3] = 100.
        self.sides = np.array([False, True])

    def quotes_for(self, market):
        quotes = self.quotes[:2]
        adverse = np.where(self.sides[:, None], quotes[:, :, 1], quotes[:, :, 0])
        return market(1, np.arange(2), self.sides, quotes, self.trades, adverse)

    def test_fractional_cent_boundaries_and_missing(self):
        hi, lo, volume = np.moveaxis(self.quotes[0, :8], -1, 0).astype(float)
        amounts = np.array([990., 1000., 1000.25, 1050., 1050.25, 0., np.nan, np.inf])
        result = avg.encode(hi, lo, volume, amounts)
        np.testing.assert_array_equal(result, [1, 3, 4, 13, 0, 0, 0, 0])
        np.testing.assert_array_equal(avg.encode(hi, lo, volume*0., amounts), 0)
        with self.assertRaises(ValueError):
            avg.encode(lo, hi, volume, amounts)
        with self.assertRaises(ArithmeticError):
            avg.encode(hi+60_000, lo, volume, np.full_like(amounts, 500000.))

    def test_buy_up_sell_down_fallback_and_usage(self):
        before = self.trades.copy()
        costs = self.quotes_for(self.market)
        np.testing.assert_array_equal(costs[:, 1], [101, 100])
        np.testing.assert_array_equal(costs[:, 2], [105, 99])
        np.testing.assert_array_equal(self.trades, before)
        self.assertEqual(self.market.summary(), dict(fallback_fills=2, filled_intervals=4))
        np.testing.assert_array_equal(self.market.used, [False, False, True, True])
        self.market.reset()
        self.assertEqual(self.market.summary(), dict(fallback_fills=0, filled_intervals=0))
        self.assertEqual(self.market.used.sum(), 2)

    def test_sparse_round_trip_and_unobserved_execution(self):
        self.trades[1] = 0.
        expected = self.quotes_for(self.market)
        self.tape.used[3] = True
        self.assertFalse(self.market.used[3])
        with TemporaryDirectory() as directory:
            data = Path(directory)
            kept = bars.Tape(self.days, self.codes, self.tape.previous[:2], self.tape.st[:2], self.quotes[:2],
                             index=np.array([0, 1], np.uint32))
            with patch.object(avg, "existing", return_value=kept):
                avg.pack(self.market, data)
                reread = avg.read(data)
            np.testing.assert_array_equal(self.quotes_for(reread), expected)
            self.trades[1, 4] = 100.
            with self.assertRaises(ValueError):
                self.quotes_for(reread)

    def test_price_must_be_observed_and_within_quote(self):
        self.values[2, 1] = avg.UNAVAILABLE
        with self.assertRaises(ValueError):
            self.quotes_for(self.market)
        self.values[2, 1] = 14
        with self.assertRaises(ArithmeticError):
            self.quotes_for(self.market)
        with self.assertRaises(ValueError):
            avg.Pricing(self.tape, self.values[:, :-1])
