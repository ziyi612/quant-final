"""逐笔逆回购、实际到账、期权预算和保护边界。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import cash_dates as dates
import cash_protection as study
import funding_review as review
import income_cover as cover
import option_extension


BUDGET = 100_000_000


def account(index):
    path = pd.DataFrame(0., index=index, columns=cover.FIELDS)
    path["cash"] = .3
    path["stock"] = .7
    path["nav"] = 1.
    path.iloc[0, path.columns.get_loc("bought")] = .7
    return path


def stream(index):
    quotes = pd.DataFrame(dict(name="P1", limit=5, cap=5, notional=100_000., normal=4, adverse=6,
                               valuation=70., redemption=0., roll=False), index=index)
    quotes.loc[index[0], "roll"] = True
    return quotes


class FundingTest(TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2023-02-01", periods=24, name="date")
        self.path = account(self.index)
        self.base = pd.DataFrame(dict(free=30.e6, locked=0., closing_cash=30.e6), index=self.index)
        self.blocked = np.zeros(len(self.index), bool)
        self.blocked[:2] = True
        self.quotes = dict(open=np.full((len(self.index), 5), 25.), low=np.full((len(self.index), 5), 20.))
        self.calendar = (self.index, self.quotes, [])

    def run_cash(self, style="open"):
        return dates.increments(self.path, self.base, BUDGET, self.calendar, self.blocked, style)

    def test_wrong_ledger_or_multi_day_order_cannot_release_cash(self):
        with self.assertRaises(ValueError):
            study.run(None, None, holdings="depth")
        with self.assertRaises(ValueError):
            study.run(None, None, holdings="week")
        with self.assertRaises(ValueError):
            next(study.intraday(None, None, "proceeds"))
        with self.assertRaises(ValueError):
            next(study.intraday(None, None, "depth_proceeds"))

    def test_available_only_within_half(self):
        t = dates.slots(self.index)
        np.testing.assert_array_equal(np.flatnonzero(t), [9, 11, 18, 20])
        self.blocked[11:13] = True
        self.blocked[20:22] = True
        ledger, requests = self.run_cash()
        self.assertListEqual(requests.date.tolist(), self.index[[9, 18]].tolist())
        self.assertEqual(requests.principal.iat[0], 29_900_000)
        self.assertAlmostEqual(ledger.surplus.iat[9], -14_950.)
        self.assertAlmostEqual(ledger.surplus.iat[10], 29.9e6*25./36500-14_950.)
        self.assertEqual(ledger.locked.iat[10], 0.)
        self.assertEqual(ledger.locked.iat[-1], 0.)
        self.assertTrue((ledger.free >= 0.).all())
        expected = (requests.gain-requests.fee).sum()
        self.assertAlmostEqual(expected, ledger.surplus.iat[-1])
        np.testing.assert_allclose(review.cash_path(self.path, requests), ledger.surplus)

    def test_no_future_order_sizing(self):
        _, old = self.run_cash()
        self.path.loc[self.index[9]:, "cash"] = .5
        self.base.loc[self.index[10]:, ["free", "closing_cash"]] = 50.e6
        _, new = self.run_cash()
        pd.testing.assert_series_equal(old.iloc[0], new.iloc[0])
        self.assertGreater(new.principal.iat[1], old.principal.iat[1])
        self.quotes["open"][9, 0] = 18.24
        _, skipped = self.run_cash()
        self.assertEqual(skipped.principal.iat[0], 0.)
        self.assertEqual(skipped.requested.iat[0], old.requested.iat[0])
        self.assertEqual(dates.MIN_RATE, 18.25)
        self.quotes["open"][9, 0] = np.nan
        _, missing = self.run_cash()
        self.assertTrue(missing.missing.iat[0])
        self.assertEqual(missing.principal.iat[0], 0.)

    def test_late_payment_and_budget_conflicts(self):
        ledger, transactions = self.run_cash("joint")
        self.assertEqual(transactions.principal.iat[0], 14_900_000)
        self.assertEqual(transactions.quote.iat[0], 20.)
        self.assertEqual(transactions.available.iat[0], self.index[11])
        self.assertEqual(ledger.locked.iat[10], 14.9e6)
        self.assertEqual(ledger.gain.iat[10], 0.)
        self.assertGreater(ledger.gain.iat[11], 0.)
        self.blocked[10] = True
        with self.assertRaises(ArithmeticError):
            self.run_cash("late")
        self.blocked[10] = False
        self.base.loc[self.index[10], "locked"] = 100_000.
        with self.assertRaises(ArithmeticError):
            self.run_cash("late")
        self.base.loc[self.index[10], "locked"] = 0.
        self.base.loc[self.index[10], "closing_cash"] = np.nan
        with self.assertRaises(ValueError):
            self.run_cash()

    def test_calendar_known_at_order_time(self):
        announced = pd.bdate_range("2020-01-02", "2020-02-12")
        announced = announced[(announced < "2020-01-24") | (announced >= "2020-01-31")]
        actual = announced[announced != "2020-01-31"]
        self.assertNotIn(pd.Timestamp("2020-01-31"), actual)
        before = actual < "2020-01-27"
        np.testing.assert_array_equal(dates.slots(actual)[before], dates.slots(announced)[announced < "2020-01-27"])
        self.assertFalse(dates.slots(actual)[actual.get_loc("2020-01-23")])

    def test_order_days_include_unfilled_instructions(self):
        flags = pd.Series(False, index=self.index)
        pair = self.index[[0, 1, 11, 12, 20, 21]]
        blocked, _ = study.audit(self.path, pair, flags, self.index, BUDGET)
        np.testing.assert_array_equal(blocked, self.index.isin(pair))
        for choice in ([0, 1, 12, 13, 20, 21], [0, 1, 10, 11, 20, 21], [0, 1, 11, 12], [0, 2, 20, 21]):
            with self.assertRaises(ValueError):
                study.audit(self.path, self.index[choice], flags, self.index, BUDGET)
        with self.assertRaises(ValueError):
            dates.original(self.path, BUDGET, self.calendar, np.zeros(len(self.index), bool), intraday=True)


class IncomeTest(TestCase):
    def setUp(self):
        self.index = pd.bdate_range("2022-08-19", periods=8)
        self.path = account(self.index)
        self.quotes = stream(self.index)
        self.flags = pd.Series(True, index=self.index)
        self.extra = pd.Series(500_000., index=self.index)

    def insure(self, adverse=False, timing="regular"):
        return cover.protect(self.path, self.quotes, self.flags, BUDGET, timing, adverse, surplus=self.extra)

    def test_unpaid_coupon_not_available(self):
        p = self.path
        p.loc[self.index[1], "entitlement"] = .001
        p.loc[self.index[1:3], "receivable"] = .001
        p.loc[self.index[3]:, "uninvested_income"] = .001
        p["nav"] += p.entitlement.cumsum()
        income, cleared = cover.account_flow(p, BUDGET)
        np.testing.assert_array_equal(income[:4], [0., 0., 0., 100_000.])
        np.testing.assert_allclose(cleared[:5], [0., 0., 0., 0., 50_000.])
        p.loc[self.index[2], "uninvested_income"] = .001
        with self.assertRaises(AssertionError):
            cover.account_flow(p, BUDGET)
        p.loc[self.index[2], "nav"] = np.nan
        with self.assertRaises(ValueError):
            cover.account_flow(p, BUDGET)

    def test_premium_cap_and_prior_quote(self):
        self.quotes.loc[self.index[2], "cap"] = 2
        result = self.insure()
        self.assertEqual(result.next_order.iat[0], 0)
        self.assertEqual(result.next_order.iat[1], 5)
        self.assertEqual(result.lots.iat[2], 2)
        self.assertEqual(result.lots.iat[3], 2)
        self.assertEqual(result.paid.iat[2], 160.*1.0005)
        self.assertEqual(result.held.iat[-1], 14)
        self.assertEqual(result.next_order.iat[5], 0)
        self.assertEqual(self.insure(adverse=True).paid.sum(), 0.)
        self.quotes.loc[self.index[2], "normal"] = 6
        other = self.insure()
        pd.testing.assert_frame_equal(result.iloc[:2], other.iloc[:2])
        self.assertEqual(other.lots.iat[2], 0)
        self.extra[:] = 50_100.
        self.assertEqual(self.insure().paid.sum(), 0.)
        self.extra[:] = 50_101.
        self.assertEqual(self.insure().paid.sum(), 80.*1.0005)

    def test_roll_resets_order_not_budget(self):
        self.flags.iloc[:] = False
        self.flags.iloc[1:3] = True
        self.quotes.loc[self.index[3]:, "name"] = "P2"
        self.quotes.loc[self.index[3], ["roll", "redemption"]] = [True, 2_500.]
        self.extra[:] = 50_501.
        alarm = self.insure(timing="alarm")
        self.assertEqual(alarm.lots.iat[2], 5)
        self.assertEqual(alarm.credited.iat[3], 12_500.)
        self.assertEqual(alarm.held.iat[3], 0)
        self.assertEqual(alarm.mark.iat[3], 0.)
        self.assertEqual(alarm.pnl.iat[-1], 12_500.-400.*1.0005)
        self.assertEqual(self.insure().lots.sum(), 6)  # 新合约仍可用未花完的 100.8 元下一手单
        self.assertAlmostEqual(alarm.wealth.iat[-1], 1.+(50_501.+12_500.-400.*1.0005)/BUDGET)
        self.quotes.loc[self.index[3], "roll"] = False
        with self.assertRaises(ArithmeticError):
            self.insure()

    def test_first_small_contract_still_redeems_prior_index(self):
        days = pd.bdate_range("2022-07-15", "2022-08-22")
        io = stream(days).drop(columns="roll")
        io.loc[days[-2]:, "name"] = "IO2"
        io.loc[days[-2], "redemption"] = 17.
        mo = io.loc["2022-08-01":].copy()
        mo["name"] = "-"
        mo.loc[days[-2]:, "name"] = "MO2"
        mo.loc[days[-2], "redemption"] = 3.
        x = cover.chain(dict(IO=io, MO=mo), days, "small_when_available")
        self.assertEqual(x.name.iat[-2], "MO2")
        self.assertEqual(x.redemption.iat[-2], 17.)
        self.assertListEqual(list(x.index[x.roll]), [days[0], days[-2]])

    def test_wealth_reconciliation_and_exercise_ceiling(self):
        self.quotes.loc[self.index[3]:, "name"] = "P2"
        self.quotes.loc[self.index[3], ["roll", "redemption"]] = [True, 1_000.]
        self.quotes.loc[self.index[4]:, "valuation"] = 200.
        transactions = review.opportunities(self.quotes, 7)
        self.assertEqual(len(transactions), 6)
        self.assertAlmostEqual(review.fractional(transactions, 80.04), 1000.-80.04)
        self.assertAlmostEqual(review.fractional(transactions, 11*80.04), 10200.-11*80.04)
        result = self.insure()
        free = pd.DataFrame(dict(free=1.e6, closing=1.e6, surplus=self.extra))
        study.verify_log(result, self.path.nav, free, BUDGET)
        path = pd.DataFrame(dict(base=[1., 1.1, 1.08, 1., .99, .98, .95, .90], surplus=self.extra))
        bound = review.upper(path, [self.quotes, self.quotes], BUDGET)
        self.assertGreaterEqual(bound["gain_ceiling"], result.pnl.iat[-1])
        self.assertAlmostEqual(bound["gain_ceiling"], 14000.-30*80.04)
        self.assertTrue(bound["excluded"])
        free.loc[self.index[-1], "closing"] = 0.
        with self.assertRaises(ArithmeticError):
            study.verify_log(result, self.path.nav, free, BUDGET)

    def test_monthly_budget_and_no_reinvestment(self):
        self.quotes[["normal", "limit"]] = 1_000
        result = self.insure()
        self.assertEqual(result.lots.sum(), 4)
        self.assertLessEqual(result.paid.sum(), BUDGET*.01/12.)
        self.assertEqual(result.next_order.iat[3], 0)
        self.assertTrue(result.above_equity.eq(False).all())

    def test_pack_days_and_maturities(self):
        data = Path(__file__).resolve().parents[1]/"data"
        panels = option_extension.load(data)
        self.assertEqual(len(panels["MO"]), 227)
        self.assertTrue(panels["IO"].index.equals(panels["MO"].index))
        self.assertEqual(panels["MO"].index[-1], pd.Timestamp("2026-12-10"))
        self.assertTrue((panels["IO"].normal <= panels["IO"].adverse).all())
