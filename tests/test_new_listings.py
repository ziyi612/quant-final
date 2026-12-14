"""核对证券代码隔离、成交日前的许可范围及资金品种。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import auction_guard
import new_listings as study


class ListingTests(TestCase):
    def test_all_rules_at_fixed_fee_and_both_capitals(self):
        keys = ["auction", "rule", "capital", "cost_bps", "severe"]
        rows = [(method, rule, capital, 5, stress) for method in ("standard", "rounded")
                for rule in ("unified", "net", "joint", "guarded")
                for capital, stress in ((100_000_000, False), (300_000_000, True))]
        table = pd.DataFrame(rows, columns=keys)
        study.validate_accounts(table)
        for bad in (table.iloc[1:], table.assign(cost_bps=15), table.assign(severe=False),
                    pd.concat([table.iloc[1:], table.iloc[1:2]])):
            with self.assertRaises(ValueError):
                study.validate_accounts(bad)

    def test_old_volume_and_old_eligible_names_both_excluded(self):
        days = pd.DatetimeIndex(["2019-12-31", "2020-01-02"])
        b = SimpleNamespace(
            dates=days, codes=np.array(list("ABCDE")),
            ipo=np.array(["2020-01-02", "2022-01-01", "2020-01-02", "2019-12-31", "NaT"], dtype="datetime64[D]"),
            frames={"vol": pd.DataFrame([[1, 0, 0, 0, 0], [0, 1, 1, 0, 1]], index=days)})
        first = SimpleNamespace(eligible=np.array([0, 1, 0, 0, 0], bool), date=days[0])
        second = SimpleNamespace(eligible=np.array([1, 1, 1, 0, 0], bool), date=days[1])
        old = study.previously_seen((b, [first], [second]))
        self.assertEqual(old, {"A", "B"})
        np.testing.assert_array_equal(study.admission(b, old), [False, False, True, False, False])

    def test_restrictions_cannot_enable_a_trade_or_block_funds(self):
        b = SimpleNamespace(codes=np.array(["A", "B", "C", "D", "E"]))
        who = np.array([1, 1, 1, 0, 0], bool)
        flags = auction_guard.BITS
        table = {1: (True, np.array([flags["sell"], flags["buy"], 0])),
                 2: (False, np.array([flags["next_open"], 0, flags["next_close"]]))}
        bound, *_ = study.constrain((b, [], [], {}, {}), who, table)
        allowed = np.array([True, True, False, True, True])
        np.testing.assert_array_equal(bound.restrict_auction(1, "buy", allowed), [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(bound.restrict_auction(1, "sell", allowed), [0, 1, 0, 1, 1])
        np.testing.assert_array_equal(bound.restrict_auction(2, "next_open", allowed), [0, 1, 0, 1, 1])
        np.testing.assert_array_equal(bound.restrict_auction(3, "buy", allowed), allowed)
        with self.assertRaises(ValueError):
            bound.restrict_auction(2, "buy", allowed)
        self.assertFalse(hasattr(b, "restrict_auction"))
        np.testing.assert_array_equal(allowed, [1, 1, 0, 1, 1])

    def test_duplicate_and_misaligned_metadata(self):
        b = SimpleNamespace(codes=np.array(["A", "A"]), ipo=np.array(["2020", "2021"], dtype="datetime64[D]"))
        with self.assertRaises(ValueError):
            study.admission(b, set())
        with self.assertRaises(ValueError):
            study.constrain((b, [], [], {}, {}), np.array([True]))

    def test_account_with_no_mid_field_uses_regular_calendar(self):
        dates = pd.to_datetime(["2023-02-28", "2023-03-15"])
        rows = pd.DataFrame(dict(signal_date=dates, date=dates+pd.Timedelta(days=1),
                                 completion=dates+pd.Timedelta(days=2), selected=100, max_participation=.02,
                                 turnover=.14, sh=50, sz=24, chinext=26))
        regular = [SimpleNamespace(date=dates[0])]
        table = study.order_summary(rows, regular)
        self.assertEqual(table.mid.tolist(), [False, True])
        other = study.order_summary(rows.assign(mid=[False, True], scale=.95), regular)
        pd.testing.assert_frame_equal(table, other)
        with self.assertRaises(ValueError):
            study.order_summary(rows.assign(mid=True), regular)
