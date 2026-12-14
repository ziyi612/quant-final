"""分时边界、聚合、打包与逐笔核对。"""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bar_average
import bar_inputs
import minute_check as check
import minute_inputs as minute
import reference_check
import depth_study


class Vector:
    null_count = 0

    def __init__(self, x):
        self.x = np.asarray(x)

    def to_numpy(self, **_):
        return self.x

    def dictionary_encode(self):
        unique, codes = np.unique(self.x, return_inverse=True)
        return SimpleNamespace(dictionary=Vector(unique), indices=Vector(codes))


def batch(rows):
    fields = {}
    for name, col in zip(("stock_code", "datetime", "high", "low", "volume", "amount"), zip(*rows), strict=True):
        fields[name] = Vector(np.array(col, "datetime64[us]") if name == "datetime" else col)
    return SimpleNamespace(column=fields.__getitem__)


class InputTest(TestCase):
    def setUp(self):
        self.days = pd.to_datetime(["2025-02-14", "2025-02-17"])
        self.codes = pd.Index(["000001", "302132"])
        self.rows = [
            ("000001", "2025-02-14T09:30", 10., 10., 100, 1000.),
            ("000001", "2025-02-14T09:31", 10.02, 10., 200, 2001.),
            ("000001", "2025-02-14T09:32", 10., 9.99, 100, 1000.),
            ("000001", "2025-02-14T09:34", 1., .1, 0, 0.),
            ("000001", "2025-02-14T09:36", 10., 10., 50, 50.),
            ("000001", "2025-02-14T13:00", 10., 10., 60, 600.),
            ("000001", "2025-02-14T13:01", 10., 10., 40, 400.),
            ("000001", "2025-02-14T14:57", 10., 10., 70, 700.),
            ("000001", "2025-02-14T14:58", 10., 10., 80, 800.),
            ("000001", "2025-02-14T15:00", 10., 10., 120, 1200.)]

    def test_session_boundaries(self):
        ids, slots = minute.slots(np.array([570, 571, 575, 576, 690, 780, 781, 785, 786, 896, 897, 898, 899, 900]))
        self.assertEqual(len(np.unique(ids)), len(ids))
        np.testing.assert_array_equal(slots, [-1, 0, 0, 1, 23, 24, 24, 24, 25, 47, 47, -1, -1, -1])
        self.assertEqual(len(minute.ARCHIVES), 60)
        for v in (-1, 569, 691, 779, 901, 1000):
            with self.assertRaises(ValueError):
                minute.slots(np.array([v]))

    def test_batches_and_conservative_missing_average(self):
        b, v, totals = minute.aggregate(self.days, self.codes, [batch(self.rows[:2]), batch(self.rows[2:])])
        np.testing.assert_array_equal(b[0, 0], [1002, 999, 300])
        np.testing.assert_array_equal(b[0, [1, 24, 47], 2], [50, 100, 70])
        self.assertEqual(v[0, 0], 4)
        self.assertEqual(v[0, 1], 0)
        self.assertEqual(v[0, 24], 1)
        self.assertEqual(totals[0], 820)
        self.assertEqual(b[0, :, 2].sum(), 520)
        self.assertFalse(b[1:].any())
        other = list(self.rows)
        other[-1] = (*other[-1][:4], 10_000_000, 100_000_000.)
        q, w, revised = minute.aggregate(self.days, self.codes, [batch(other)])
        np.testing.assert_array_equal(b, q)
        np.testing.assert_array_equal(v, w)
        self.assertGreater(revised[0], totals[0])

    def test_invalid_inputs_and_out_of_scope(self):
        for row in [("000001", "2025-02-14T09:31", 10., 10., -1., 0.),
                    ("000001", "2025-02-14T09:31", 10., 10., 3.5, 35.),
                    ("000001", "2025-02-14T09:31", 10., 10.01, 5, 50.),
                    ("000001", "2025-02-14T09:31", 10.006, 10., 5, 50.),
                    ("000001", "2025-02-15T09:31", 10., 10., 5, 50.),
                    ("000001", "2025-02-14T09:31:10", 10., 10., 5, 50.)]:
            with self.assertRaises(ValueError):
                minute.aggregate(self.days, self.codes, [batch([row])])
        for blocks in ([batch(self.rows), batch(self.rows)], [batch(self.rows+self.rows)]):
            with self.assertRaises(ValueError):
                minute.aggregate(self.days, self.codes, blocks)
        ignored = [("920001", "2025-02-14T09:31", 10., 10., -100., 0.),
                   ("000001", "2025-02-18T09:31", 10., 10., 100., 1000.)]
        self.assertFalse(minute.aggregate(self.days, self.codes, [batch(ignored)])[2].any())

    def test_alias_and_duplicates(self):
        rows = [("300114", "2025-02-14T09:31", 10., 10., 200., 2000.),
                ("300114", "2025-02-17T09:31", 10., 10., 250., 2500.),
                ("302132", "2025-02-17T09:31", 10., 10., 300., 3000.)]
        _, _, total = minute.aggregate(self.days, self.codes, [batch(rows)])
        np.testing.assert_array_equal(total, [0, 200, 0, 300])
        with self.assertRaises(ValueError):
            minute.aggregate(self.days, self.codes, [batch(rows+[("302132", *rows[0][1:])])])

    def test_lossless_exception_values_and_day_gaps(self):
        b = np.zeros((2, 48, 3), np.uint32)
        b[0, 0] = [155001, 150000, 4000000019]
        b[1, :3] = [[1001, 1000, 6553500], [1127, 1127, 99], [1254, 999, 1]]
        source = bar_inputs.Tape(self.days, np.array(["000001.SZ"]), np.array([1000, 1000], np.int32),
                                 np.zeros(2, bool), b, used=np.ones(2, bool))
        with TemporaryDirectory() as folder:
            path = Path(folder)/"sample.npz"
            minute.compress(source, path)
            result = minute.expand(path)
            np.testing.assert_array_equal(result.bars, b)
            np.testing.assert_array_equal(result.index, [0, 1])
        with self.assertRaises(ValueError):
            minute.widen(np.array([127], np.int8), np.array([], np.int64))

    def test_sparse_pack_reuses_tick_observations(self):
        b, values, _ = minute.aggregate(self.days, self.codes, [batch(self.rows)])
        names = np.array(["000001.SZ", "302132.SZ"])
        raw = bar_inputs.Tape(self.days, names, np.full(4, 1000, np.int32), np.zeros(4, bool), b,
                              used=np.array([True, False, True, True]))
        pricing = bar_average.Pricing(raw, values)
        pricing.used[[0, 2]] = True
        old = bar_inputs.Tape(self.days[1:], names[:1], raw.previous[2:3], raw.st[2:3], b[2:3],
                              index=np.array([0], np.uint32))
        known = bar_average.Pricing(old, values[2:3])
        with TemporaryDirectory() as folder:
            minute.pack(pricing, Path(folder), known=known)
            self.assertEqual(len(minute.expand(Path(folder)/minute.CAPACITY).index), 2)
            x = minute.read(Path(folder), known=known)
            np.testing.assert_array_equal(x.tape.index, [0, 2, 3])
            np.testing.assert_array_equal(x.values[:2], values[[0, 2]])
            self.assertTrue((x.values[-1] == bar_average.UNAVAILABLE).all())
            with self.assertRaises(ValueError):
                x.tape.lookup(0, np.array([1]))

    def test_direct_prior_takes_precedence_and_invalid_pairs_fall_back(self):
        previous = np.array([901, 990, 980, 0, 960, 950, 0], np.int32)
        st = np.array([0, 1, 0, 0, 0, 1, 1], bool)
        quotes = np.array([9., np.nan, 9.8, 9.11, 0., 10., 0.])
        flags = np.array([1., 0., 2., 1., 1., np.nan, 0.])
        prices, risk = minute.restore(previous, st, quotes, flags)
        np.testing.assert_array_equal(prices, [900, 990, 980, 911, 960, 950, 0])
        np.testing.assert_array_equal(risk, [1, 1, 0, 1, 0, 1, 1])
        np.testing.assert_array_equal(previous, [901, 990, 980, 0, 960, 950, 0])
        with self.assertRaises(ValueError):
            minute.restore(previous, st, quotes, flags[:-1])
        with self.assertRaises(ValueError):
            minute.restore(previous, st, quotes+np.inf, flags)

    def test_market_status_independent_of_trading_and_quote_availability(self):
        labels = pd.DataFrame(dict(date=self.days, name="000001.SZ"))
        prior, st = np.array([0., 4.]), np.array([0., 1.])
        active, size = np.array([1., 0.]), np.array([300., 0.])
        audit = reference_check.audit(labels, prior, st, active, size)
        np.testing.assert_array_equal(audit.available, [False, True])
        np.testing.assert_array_equal(audit.trading, [True, False])
        np.testing.assert_array_equal(audit.flagged, [False, True])
        with self.assertRaises(ValueError):
            reference_check.audit(labels.iloc[[0, 0]], prior, st, active, size)

    def test_reuse_observation_without_prior_price(self):
        b, values, _ = minute.aggregate(self.days, self.codes, [batch(self.rows)])
        names = np.array(["000001.SZ", "302132.SZ"])
        raw = bar_inputs.Tape(self.days, names, np.full(4, 1000, np.int32), np.zeros(4, bool), b,
                              used=np.array([True, True, False, False]))
        pricing = bar_average.Pricing(raw, values)
        pricing.used[0] = True
        old = bar_inputs.Tape(self.days[:1], names[:1], raw.previous[:1], raw.st[:1], b[:1],
                              index=np.array([0], np.uint32))
        known = bar_average.Pricing(old, np.full((1, 48), bar_average.UNAVAILABLE, np.uint16))
        with TemporaryDirectory() as folder:
            minute.pack(pricing, Path(folder), known=known)
            x = minute.read(Path(folder), known=known)
            np.testing.assert_array_equal(x.tape.index, [0, 1])
            np.testing.assert_array_equal(x.values[0], values[0])
            self.assertTrue((x.values[1] == bar_average.UNAVAILABLE).all())
            pricing.used[2] = True
            with self.assertRaises(ValueError):
                minute.pack(pricing, Path(folder), known=known)

    def test_blank_last_quote_does_not_change_prior_data(self):
        b, v, _ = minute.aggregate(self.days, self.codes, [batch(self.rows)])
        names = np.array(["000001.SZ", "302132.SZ"])
        for index in (None, np.arange(4, dtype=np.uint32)):
            tape = bar_inputs.Tape(self.days, names, np.full(4, 1000, np.int32), np.zeros(4, bool), b, index=index)
            initial = bar_average.Pricing(tape, v)
            altered = depth_study.missing_reference(initial, self.days[-1])
            np.testing.assert_array_equal(initial.tape.previous, [1000]*4)
            np.testing.assert_array_equal(altered.tape.previous, [1000, 1000, 0, 0])
            self.assertIs(altered.tape.bars, initial.tape.bars)
            with self.assertRaises(ValueError):
                depth_study.missing_reference(initial, pd.Timestamp("2018-01-02"))

    def test_day_counts_include_two_auctions_and_exclude_outside(self):
        daily = np.array([620, 0, 20], np.int64)
        ticks = np.array([[620, 100, 20, 50], [0, 0, 0, 3], [20, 10, 10, 1]], np.int64)
        q = np.zeros((3, 48, 3), np.uint32)
        q[0, 2, 2] = 500
        a = check.counts_report(daily, q, ticks)
        self.assertEqual((a["mismatched"], a["unclassified"], a["active"], a["outside"]), (0, 0, 2, 54))
        daily[2] += 1
        q[0, 1, 2] += 1
        b = check.counts_report(daily, q, ticks)
        self.assertEqual((b["mismatched"], b["unclassified"]), (1, 1))
        with self.assertRaises(ValueError):
            check.counts_report(daily, q, ticks[:, :3])

    def test_volume_conflicts_are_labelled_and_new_differences_fail(self):
        ref = np.array([400, 700, 800])
        counts = np.array([[400, 0, 0, 0], [650, 10, 0, 1], [900, 0, 0, 0]])
        rows = check.differences(self.days[0], self.codes, ref[:2], counts[:2], np.array([1]))
        self.assertEqual(rows[0][2:], (700, 650, 10, 0, 1, True))
        check.reconcile([], 0)
        with self.assertRaisesRegex(ArithmeticError, "Unreviewed"):
            check.reconcile(rows, 0)
        with self.assertRaisesRegex(ArithmeticError, "Unclassified"):
            check.reconcile([], 1)
        over = check.differences(self.days[0], self.codes, ref[1:], counts[1:], np.array([0]))
        with self.assertRaisesRegex(ArithmeticError, "exceeds"):
            check.reconcile(over, 0)

    def test_quality_includes_missing_and_excess(self):
        v = check.quality(np.array([0, 1, 1_000, 2_000, 5_000]), np.array([10, 0, 1_000, 2_030, 500_000]))
        self.assertEqual((v["active"], v["missing"], v["extra"]), (4, 1, 1))
        self.assertEqual((v["exact"], v["within_lot"], v["times_100"], v["over_101"]), (1, 2, 1, 2))
        q = np.zeros((1, 48, 3), np.uint32)
        q[0, 1] = [100, 100, 500]
        raw = q.copy()
        raw[0, 1, 2] -= 50
        raw[0, 2] = [100, 100, 50]
        a = check.continuous(q, raw)
        self.assertEqual(a["abs_error"], 100)
        self.assertEqual(a["equal"], 0)
        self.assertEqual(a["extra"], 1)
