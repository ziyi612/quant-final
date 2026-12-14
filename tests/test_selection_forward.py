from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))


from dataclasses import dataclass

import selection_forward as extended
import snapshot_forward as snap


DATA = Path(__file__).resolve().parents[1]/"data"


class ExtensionTests(TestCase):
    def setUp(self):
        rows = [("600001.SH", "2025-12-31", "2026-03-31", 100.),
                ("600001.SH", "2026-03-31", "2026-04-09", 30.),
                ("600001.SH", "2026-06-30", "2026-08-02", 60.),
                ("600001.SH", "2026-06-30", "2026-08-10", 68.),
                ("600002.SH", "2026-06-30", "2026-09-15", 11.)]
        self.frame = pd.DataFrame(rows, columns=["ticker", "period", "known", "profit"])
        for key in ("period", "known"):
            self.frame[key] = pd.to_datetime(self.frame[key])
        self.old = self.frame.iloc[:2].copy()
        self.cutoff = pd.Timestamp("2026-09-15")

    def test_only_first_disclosure_and_strict_cutoff(self):
        extra = extended.incremental(self.frame.iloc[::-1], self.old, self.cutoff)
        self.assertEqual(extra.ticker.tolist(), ["600001.SH"])
        self.assertEqual(extra.profit.tolist(), [60.])
        self.assertEqual(extra.known.iloc[0], pd.Timestamp("2026-08-02"))

    def test_reject_unit_changes_repeated_or_premature_reports(self):
        wrong = self.old.copy()
        wrong["profit"] *= 10000.
        with self.assertRaises(ValueError):
            extended.incremental(self.frame, wrong, self.cutoff)
        with self.assertRaises(ValueError):
            extended.incremental(pd.concat([self.frame, self.frame.tail(1)]), self.old, self.cutoff)
        self.frame.loc[3, "known"] = pd.Timestamp("2026-06-30")
        with self.assertRaises(ValueError):
            extended.incremental(self.frame, self.old, self.cutoff)

    def test_bundled_rank_calendar_matches_the_stock_calendar(self):
        with np.load(DATA/snap.FILE, allow_pickle=False) as source, np.load(DATA/extended.FILE, allow_pickle=False) as z:
            month, middle = snap.calendar(pd.DatetimeIndex(source["days"]))
            dates = month.union(middle)
            self.assertTrue(pd.DatetimeIndex(z["days"]).equals(dates))
            np.testing.assert_array_equal(z["codes"], source["codes"])
            self.assertEqual(z["tape"].shape, (len(dates), 5, len(z["codes"])))
            self.assertEqual(z["tape"].dtype, np.uint16)
            self.assertTrue((z["tape"].max(axis=2) <= 2*len(z["codes"])).all())
            self.assertTrue((z["tape"].max(axis=2) > 0).all())
            known = pd.DatetimeIndex(z["known"])
            self.assertTrue(known.is_monotonic_increasing)
            self.assertGreater(known.min(), extended.PERIOD)
            self.assertLess(known.max(), dates[-1])
            self.assertEqual(len(set(z["ticker"])), len(known))

    def test_forward_signal_coverage(self):
        @dataclass
        class Signal:
            index: int
            date: pd.Timestamp

        @dataclass
        class Bundle:
            dates: pd.DatetimeIndex

        with np.load(DATA/snap.FILE, allow_pickle=False) as source:
            days = pd.DatetimeIndex(source["days"])
        month, mid = snap.calendar(days)
        s, t = ([Signal(days.get_loc(d), d) for d in ix] for ix in (month, mid))
        signals, dates = extended.order((Bundle(days), s, t))
        self.assertEqual(len(signals), 18)
        self.assertTrue(dates.equals(month.union(mid)))
        with self.assertRaises(ValueError):
            extended.order((Bundle(days), s, t[:-1]))
