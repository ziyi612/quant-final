"""美元股票日历、拆分、成交额度和报价时点。测试不依赖策略收益。"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import dollar_study as study
import us_execution as us

DATA = ROOT/"data"


class DollarInputs(TestCase):
    def test_schedule_and_missing_month(self):
        days = pd.bdate_range("2005-02-25", "2016-12-30").difference(pd.to_datetime(["2006-04-14"]))
        ix = us.schedule(days)
        self.assertEqual(len(ix), 258)
        self.assertEqual(days[ix[0]], pd.Timestamp("2006-03-31"))
        self.assertEqual(days[ix[1]], pd.Timestamp("2006-04-13"))
        self.assertTrue((np.diff(ix) >= 2).all())
        for calendar in (days[300:], days[days.to_period("M") != pd.Period("2008-11")], days[:ix[-1]+2]):
            with self.assertRaises(ValueError):
                us.schedule(calendar)

    def test_archive_keeps_last_valid_price_and_excludes_duplicate_directory(self):
        days = pd.bdate_range("2005-02-25", "2016-12-30")
        i = us.schedule(days)[0]
        names = ["symbol"+str(n) for n in range(100)]
        included = next(k for k in names if us.part(k) == 0)
        other = next(k for k in names if us.part(k) == 4)
        skipped = next(k for k in names if us.part(k) % 4)
        rows = [us.us_panel.HEADER]
        for offset, line in [
                (-3, "10,11,9,10,1000,0"), (-2, "11,12,10,11,1000,0"),
                (-1, "11,12,10,11,0,0"), (0, "11,12,10,12,1000,0"),
                (1, "12,12,11,14,1000,0"), (2, "13,15,13,14,1000,0")]:
            rows.append(f"{days[i+offset].date()},{line}".encode("ascii"))
        source = BytesIO()
        with ZipFile(source, "w") as z:
            for name in (included, other, skipped):
                z.writestr("Stocks/"+name+".us.txt", b"\n".join(rows))
            z.writestr("Data/Stocks/"+included+".us.txt", b"invalid duplicate")
        raw = source.getvalue()
        out = BytesIO()
        calendar = (days, days.strftime("%Y-%m-%d").to_numpy("S10"))
        with patch.object(us, "open", create=True, side_effect=lambda *_: BytesIO(raw)):
            with self.assertRaises(ValueError):
                us.pack(source, out)
            with patch.object(us.us_panel, "SHA256", sha256(raw).hexdigest()), \
                    patch.object(us.us_panel, "_calendar", return_value=calendar):
                us.pack(source, out)
        out.seek(0)
        with np.load(out, allow_pickle=False) as f:
            self.assertEqual(set(f["codes"]), {included.upper()+".US", other.upper()+".US"})
            np.testing.assert_array_equal(f["traded"][i-3:i+4, 0], [1, 1, 0, 1, 0, 1, 0])
            self.assertFalse(f["traded"][i+3:].any())
            np.testing.assert_allclose(f["growth"][i-3:i+4, 0], [0, .1, 0, 12/11-1, 0, 14/12-1, 0])
            np.testing.assert_allclose(f["opening"][0], 13/12)
            np.testing.assert_array_equal(f["mean"][0], [1, 1])
            np.testing.assert_array_equal(f["median"][0], [0, 0])

    def test_capacity_cutoff(self):
        days = pd.bdate_range("2005-02-25", "2016-12-30")
        order = us.schedule(days)
        i = order[0]
        amount = np.ones((len(days), 2))
        amount[i-20] = 1e8
        amount[i-19:i+1, 0] = np.arange(1, 21)
        amount[i, 1] = 201
        amount[i+1] = 1e9
        out = BytesIO()
        us.compress(out, days, np.array(["A.US", "B.US"]), np.zeros_like(amount),
                    amount, np.ones((len(order), 2)))
        out.seek(0)
        with np.load(out, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["mean"][0], [10, 11])
            np.testing.assert_array_equal(f["median"][0], [10, 1])

    def test_eligibility_and_twenty_day_tradability(self):
        prices = np.ones((253, 64))
        traded = np.ones_like(prices, dtype=bool)
        mean, median = np.full(64, 100.), np.full(64, 80.)
        mean[:2] = 5.
        prices[0, 4] = 0.
        traded[0, 4] = False
        traded[-1, 5] = False
        traded[1:14, 6] = False
        traded[1:13, 7] = False
        traded[-20, 8] = False
        traded[-21, 12] = False
        prices[-2:, 9] = 1.31
        prices[-22:, 10] = 1.1
        prices[-1, 10] = 1.21
        now = pd.Timestamp("2016-02-29")

        def compute(strict):
            return us.signal(252, now, prices, traded, mean, median if strict else mean, strict)

        regular, _, _ = compute(False)
        strict, forecast, _ = compute(True)
        self.assertEqual(set(np.flatnonzero(~regular.eligible)), {0, 1, 4, 5, 6})
        self.assertEqual(set(np.flatnonzero(~strict.eligible)), {0, 1, 4, 5, 6, 9})
        self.assertEqual(strict.date, now)
        self.assertEqual(strict.execute_index, 253)
        self.assertTrue(strict.eligible[8])
        np.testing.assert_array_equal(strict.adv[[5, 7, 8, 12]], [0., 80., 0., 80.])
        self.assertEqual(regular.adv[12], 100.)
        self.assertAlmostEqual(strict.raw[10, 2], .1)
        self.assertAlmostEqual(strict.volatility[10], np.std([.1, .1]+[0.]*61, ddof=1))
        self.assertTrue(np.isfinite(forecast.scores["tilt"]).all())
        with self.assertRaises(ValueError):
            us.signal(252, now, prices[1:], traded[1:], mean, median, True)
        with self.assertRaises(ValueError):
            us.signal(252, now, prices, np.zeros_like(traded), mean, median, True)

    def test_future_shock_changes_quotes_not_signal(self):
        days = pd.bdate_range("2011-01-03", periods=260)
        names = np.array([f"X{k:02d}.US" for k in range(48)])
        ids = np.array([252, 257])
        p = np.ones((len(days), len(names)))
        p[240:, 0] = 1.01
        ok = np.ones_like(p, bool)
        op = np.ones((2, len(names)))
        size = np.full_like(op, 100.)

        def make():
            rows = days, names, p.copy(), ok.copy(), op.copy(), size.copy(), size.copy()
            with patch.object(us, "load", return_value=rows), patch.object(us, "schedule", return_value=ids):
                panels, stats = us.prepare(DATA, "all")
            _, main, mid, fc, quotes = panels[0]
            return main[0], mid[0], fc[252], quotes[days[254]], stats.loc[days[252]]

        before, later, original, quote, stats = make()
        # 信号次日才出现价格突变，另有股票从次日起缺报，第二次报价同步失效。
        p[253:, 0] *= 1.12
        ok[253:, 1] = False
        op[0, :2] = [1.06, 0.]
        size[1, 2] = 1.
        after, changed, revised, new_quote, new_stats = make()
        for field in ("eligible", "volatility", "adv", "raw"):
            np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
        for name in original.scores:
            np.testing.assert_array_equal(original.scores[name], revised.scores[name])
        pd.testing.assert_series_equal(stats, new_stats, check_exact=True)
        self.assertTrue(later.eligible[1] and not changed.eligible[1])
        self.assertNotEqual(quote[0][0], new_quote[0][0])
        self.assertEqual(new_quote[1][1], 0)


class DollarCalendar(TestCase):
    def test_paired_returns_require_exactly_one_fee_for_all_groups(self):
        calendar = pd.bdate_range("2006-04-03", "2016-12-30")
        days = calendar[np.linspace(0, len(calendar)-1, 2707, dtype=int)]
        daily = pd.MultiIndex.from_product(
            [days, us.GROUPS, (False, True), study.PAIRS, (5,), study.RULES],
            names=["date", *study.KEYS, "rule"]).to_frame(index=False)
        daily["return_net"] = 0.
        bands, omitted = study.time_checks(daily)
        comparisons = len(us.GROUPS)*2*len(study.PAIRS)*len(study.REFS)
        self.assertEqual(len(bands), 3*comparisons)
        self.assertEqual(len(omitted), 12*comparisons)
        for table in (bands, omitted):
            self.assertEqual(set(table.cost_bps), {5})
        for invalid in (daily.iloc[1:], daily.assign(cost_bps=15)):
            with self.assertRaises(ValueError):
                study.time_checks(invalid)

    def test_cached_dates_and_complementary_universes(self):
        days, codes, marks, traded, op, mean, median = us.load(DATA, "all")
        self.assertEqual(marks.shape, (2984, 1623))
        self.assertEqual(days[0], pd.Timestamp("2005-02-25"))
        self.assertEqual(days[-1], pd.Timestamp("2016-12-30"))
        self.assertEqual(len(set(codes)), len(codes))
        ix = us.schedule(days)
        months = pd.period_range("2006-04", "2016-12", freq="M")
        for month, (start, mid) in zip(months, ix.reshape(-1, 2), strict=True):
            dates = days[days.to_period("M") == month]
            self.assertEqual(days[start+1], dates[0])
            self.assertEqual(days[start+2], dates[1])
            self.assertEqual(days[mid], dates[dates.day <= 15][-1])
            self.assertEqual(days[mid+2].to_period("M"), month)
        np.testing.assert_array_equal(marks > 0, np.maximum.accumulate(traded, axis=0))
        np.testing.assert_array_equal(marks[1:][~traded[1:]], marks[:-1][~traded[1:]])
        np.testing.assert_array_equal(op > 0, traded[ix+2] & (marks[ix+1] > 0))
        ids = np.array([sha256(s[:-3].lower().encode("ascii")).digest()[0] % 8 for s in codes])
        for group, bucket, count in (("a", 0, 806), ("b", 4, 817)):
            mask = ids == bucket
            subdays, names, *subsets = us.load(DATA, group)
            self.assertEqual(len(names), count)
            self.assertTrue(days.equals(subdays))
            np.testing.assert_array_equal(names, codes[mask])
            for actual, full in zip(subsets, (marks, traded, op, mean, median), strict=True):
                np.testing.assert_array_equal(actual, full[:, mask])
        with self.assertRaises(ValueError):
            us.load(DATA, "unknown")
