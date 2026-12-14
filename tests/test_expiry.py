"""交易所归档、期权现金账户、交割观察和单向时间。"""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import cffex_archive as archive
import expiry_study as expiry
import option_cover as cover


def compressed(name, text):
    data = BytesIO()
    with ZipFile(data, "w") as z:
        z.writestr(name, text.encode("gb18030"))
    return data.getvalue()


def panel(days):
    candles = []
    for day in days:
        for k in range(4):
            ym = (day.to_period("M")+k).strftime("%y%m")
            candles.append(dict(date=day, delivery=ym, symbol="IF", code="IF"+ym, volume=200,
                                close=4000.+(day.day % 5)-2., settle=4000.))
    return pd.DataFrame(candles)


def hedge_market():
    days = pd.bdate_range("2023-01-02", "2023-02-20")
    rows = []
    for d in days:
        for month in ("2302", "2303"):
            future = 3700. if d == pd.Timestamp("2023-02-17") and month == "2302" else 4000.
            item = dict(date=d, delivery=month, volume=500., high=21., low=19., close=20.)
            rows.append(dict(**item, code="IF"+month, symbol="IF", strike=0, settle=future))
            for k in (3750, 3850):
                settlement = k-future if future < 4000. else 20.
                rows.append(dict(**item, code=f"IO{month}-P-{k}", symbol="IO", strike=k, settle=settlement))
    path = pd.DataFrame(dict(stock=.6, stock_capital=95_000_000), index=days)
    return path, pd.DataFrame(rows)


class ArchiveTest(TestCase):
    def test_expiry_rolls_forward(self):
        d = pd.bdate_range("2023-01-02", "2023-02-28").difference(pd.to_datetime(["2023-01-20", "2023-01-23"]))
        self.assertListEqual(archive.maturities(d).tolist(), pd.to_datetime(["2023-01-24", "2023-02-17"]).tolist())
        self.assertFalse(len(archive.maturities(d[-3:])))
        with self.assertRaises(ValueError):
            archive.maturities(d[::-1])

    def test_offline_spread_and_readiness(self):
        data = Path(__file__).resolve().parents[1]/"data"
        a = expiry.load(data)
        self.assertEqual(len(a), 3818)
        self.assertEqual(a.index.max(), pd.Timestamp("2025-12-31"))
        self.assertEqual(a.ready.to_numpy().argmax(), 62)
        self.assertFalse(a.strength.iloc[:62].any())
        self.assertTrue(np.isfinite(a.strength).all())
        self.assertTrue(a.index[a.expiry].equals(archive.maturities(a.index)))
        with self.assertRaises(ValueError):
            expiry.load(data, fetch=True)

    def test_archive(self):
        header = archive.COLS+",extra\n"
        s = header+"IF2302,1,4005,3995,700,0,800,0,4000,4002,4001,\nIO2302-P-3800,1,2,1,800,1,0,1,2,1,1,"
        raw = compressed("20230118_1.csv", s)
        archive.check(raw, sha256(raw).hexdigest())
        with self.assertRaises(ValueError):
            archive.check(raw, "0"*64)
        x = archive.table(archive.parse(raw, "202301", puts=True))
        self.assertEqual(x.strike.tolist(), [0, 3800])
        self.assertEqual(len(archive.parse(raw, "202301", puts=False)), 1)
        for bad in [compressed("../20230118_1.csv", s), compressed("20230118_1.csv", ""),
                    compressed("20230118_1.csv", header+"IF2302,4")]:
            with self.assertRaises(ValueError):
                archive.parse(bad, "202301", puts=True)

    def test_reconciliation(self):
        days = pd.bdate_range("2023-01-02", periods=2)
        x = panel(days).assign(strike=0, previous=4000., open_interest=20., high=4010., low=3990.)
        archive.validate(x, days, puts=False)
        x.iloc[-1, x.columns.get_loc("previous")] += 1.
        with self.assertRaises(ArithmeticError):
            archive.validate(x, days, puts=False)


class OptionTest(TestCase):
    def test_tied_strikes_choose_lower(self):
        _, q = hedge_market()
        d = pd.Timestamp("2023-01-20")
        self.assertEqual(cover.select(q[q.date == d], d, "IO"), ("IO2302-P-3750", "IF2302", 3750))
        with self.assertRaises(ValueError):
            cover.select(q, d, "IO")

    def test_bid_constraints(self):
        px = SimpleNamespace(volume=2000., settle=20.)
        bid = cover.order(px, 4000., 1.e8, 0, 1.e6, 0.)
        self.assertEqual((bid.lots, bid.ticks), (10, 150))
        self.assertEqual(bid.reserve, 30015.)
        self.assertEqual(cover.order(px, 4000., 1.e8, 0, 3001., 0.).lots, 0)
        self.assertEqual(cover.order(px, 4000., 1.e8, 0, 1.e6, cover.MONTHLY).lots, 0)
        self.assertEqual(cover.order(px, 4000., 1.e6, 1, 1.e6, 0.).lots, 1)
        with self.assertRaises(ValueError):
            cover.order(px, 4000., 1.e8, 0, -1., 0.)

    def test_fill_and_no_quote(self):
        bid = cover.Bid(4, 150, 12006.)
        quote = SimpleNamespace(volume=250., low=19., close=20., high=30.)
        self.assertEqual(cover.fill(bid, quote, False), (2, 4040.*1.0005))
        self.assertEqual(cover.fill(bid, quote, True), (0, 0.))
        quote.high = np.nan
        self.assertEqual(cover.fill(bid, quote, False), (0, 0.))

    def test_expiry_cash(self):
        path, q = hedge_market()
        x = cover.insure(path, q, "IO")
        self.assertEqual(x.loc["2023-01-20", "ordered"], 0)
        self.assertEqual(x.loc["2023-01-23", "lots"], 5)
        self.assertEqual(x.loc["2023-02-17", "credited"], 25*5000.*.9995)
        self.assertEqual(x.loc["2023-02-17", "held"], 0)
        self.assertEqual(x.loc["2023-02-20", "contract"], "IO2303-P-3750")
        self.assertAlmostEqual(x.cash.iat[-1], cover.RESERVE+x.credited.sum()-x.paid.sum())

    def test_terms_ignore_future_price_updates_and_validate_roll(self):
        path, q = hedge_market()
        first = cover.market_terms(q, "IO")
        cover.validate(first, "IO")
        day = pd.Timestamp("2023-02-01")
        q.loc[(q.date >= day) & q.symbol.eq("IO") & (q.date < "2023-02-17"), "settle"] *= 1.2
        later = cover.market_terms(q, "IO")
        pd.testing.assert_frame_equal(first[first.index < day], later[later.index < day], check_exact=True)
        self.assertFalse(first.valuation.equals(later.valuation))
        a = cover.insure(path, {"IO": later}, "IO")
        b = cover.insure(path, q, "IO")
        pd.testing.assert_frame_equal(a, b)
        later.at[day, "cap"] = 100
        with self.assertRaises(ValueError):
            cover.validate(later, "IO")

    def test_offline_contract_inputs(self):
        panels = cover.load(Path(__file__).resolve().parents[1]/"data")
        self.assertEqual(set(panels), {"IO", "MO"})
        for product, frame in panels.items():
            self.assertEqual(frame.index.max(), pd.Timestamp("2025-12-31"))
            self.assertTrue(frame.redemption.ge(0.).all())
            self.assertGreater((frame.redemption > 0).sum(), 0)
            self.assertEqual(set(frame), set(cover.COLUMNS))
            self.assertTrue((frame.normal <= frame.adverse).all())

    def test_volume_known_only_at_fill(self):
        path, q = hedge_market()
        x = cover.insure(path, q, "IO")
        day = pd.Timestamp("2023-01-23")
        q.loc[q.date == day, "volume"] = 0
        y = cover.insure(path, q, "IO")
        self.assertEqual(x.at[day, "ordered"], y.at[day, "ordered"])
        self.assertEqual(y.at[day, "lots"], 0)
        self.assertEqual(y.at[pd.Timestamp("2023-01-24"), "ordered"], 0)


class SignalTest(TestCase):
    def test_no_future_dependence(self):
        days = pd.bdate_range("2023-01-02", periods=120)
        q = panel(days)
        a = expiry.features(q)
        self.assertFalse(a.ready.iloc[:62].any())
        self.assertTrue(a.ready.iloc[62:].all())
        q.loc[q.date >= days[90], "close"] += 30
        b = expiry.features(q)
        pd.testing.assert_frame_equal(a.iloc[:90], b.iloc[:90])
        pd.testing.assert_frame_equal(expiry.align(days, a).iloc[:90], expiry.align(days, b).iloc[:90])
        with self.assertRaises(ValueError):
            expiry.features(q.iloc[1:])

    def test_signal_lifetime(self):
        days = pd.bdate_range("2023-01-02", periods=35)
        a = pd.DataFrame(dict(strength=1., expiry=days == days[3], ready=True), index=days)
        x = expiry.align(days, a)
        for k, n in (("short", 5), ("expiry", 10), ("long", 21)):
            self.assertEqual(x[k].sum(), n)
            self.assertEqual(x[k].iat[2], 0.)
            self.assertEqual(x[k].iat[3+n], 0.)
        self.assertTrue(x.reverse.eq(-x.expiry).all())
        with self.assertRaises(ValueError):
            expiry.align(days, a.drop(index=days[-1]))

    def test_limits(self):
        t = pd.DataFrame(dict(strength=[0., .5, 3., 1., -1.]))
        a = pd.Series([1., .4], index=[0, 3])
        y = expiry.targets(t, a)
        np.testing.assert_allclose(y.limit, [.98, .855, .73, .25, .392])
        a.iloc[-1] = .9
        pd.testing.assert_frame_equal(y.iloc[:3], expiry.targets(t, a).iloc[:3])
