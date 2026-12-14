"""逆回购的交易日、资金与报价测试，使用合成订单和仓库中的报价日历。"""
from io import BytesIO
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import repo_cash as cash
import repo_inputs as rates


class RepoCalendarTests(TestCase):
    def test_weekend_maturity_and_actual_interest_days(self):
        days = pd.bdate_range("2022-06-09", periods=8)
        stamps = days.to_numpy("datetime64[D]").astype(int)
        # 周四出借一天，周五可用，周五到周一之间占用三天。
        valid, end, span = cash.horizon(stamps, 0)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(end, [1, 2, 2, 2, 5])
        np.testing.assert_array_equal(span, [3, 4, 4, 4, 7])
        _, end, span = cash.horizon(stamps, 1)
        self.assertEqual((end[0], span[0]), (2, 1))
        self.assertFalse(cash.horizon(stamps, len(days)-2)[0].any())

    def test_spring_festival_extension_is_not_known_in_advance(self):
        days = pd.bdate_range("2019-12-02", "2020-02-14")
        days = days[(days < "2020-01-24") | (days >= "2020-02-03")]
        opening = np.full((len(days), 5), 3.65)
        plan = {days[j]: (k, days[end], span, fc)
                for j, k, end, span, fc in cash.plans(days, opening, overnight=True)}
        k, end, span, forecast = plan[pd.Timestamp("2020-01-22")]
        self.assertEqual((k, end, span), (0, pd.Timestamp("2020-01-23"), 11))
        # 预计 1 月 31 日开市，申报按 8 天估算。休市延长后实际按 11 天结算。
        self.assertAlmostEqual(forecast, 3.65/36500-.0005/8, places=14)
        self.assertNotIn(pd.Timestamp("2020-01-23"), plan)
        self.assertNotIn(pd.Timestamp("2020-02-03"), plan)
        self.assertNotIn(pd.Timestamp("2020-02-04"), plan)
        self.assertNotIn(pd.Timestamp("2020-02-05"), plan)  # 一日利息不足以覆盖万五

    def test_lagged_quote_history_and_reserved_sessions(self):
        days = pd.bdate_range("2022-03-01", "2022-05-31")
        opening = np.full((len(days), 5), np.nan)
        j = days.get_loc("2022-04-07")
        opening[j-20:j, 0] = np.arange(2, 22)
        opening[j-20:j, 1] = 4.
        opening[j:] = 3.
        plan = cash.plans(days, opening)
        entry = next(row for row in plan if row[0] == j)
        self.assertEqual(entry[1:4], (0, j+1, 3))
        self.assertAlmostEqual(entry[4], 6.75/36500-.0005/3)
        opening[j:] = np.nan
        opening[j:, 1] = 100.
        other = cash.plans(days, opening)
        self.assertEqual([row for row in plan if row[0] <= j], [row for row in other if row[0] <= j])
        for i, _, end, _, _ in plan:
            half = (days.year == days[i].year) & (days.month == days[i].month) & ((days.day > 15) == (days[i].day > 15))
            self.assertGreaterEqual(half[:i].sum(), 2)
            self.assertTrue(half[end+1])
        opening[:j] = np.nan
        opening[j-14:j] = 2.
        self.assertFalse(any(row[0] == j for row in cash.plans(days, opening)))


class RepoLedgerTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2023-03-06", periods=5)
        self.mark = pd.DataFrame(dict(cash_before=1., cash=1., reserved=0., bought=0., sold=0., nav=1.),
                                 index=self.days)
        self.quotes = {"open": np.full((5, 5), 3.65), "low": np.full((5, 5), .01)}
        self.plan = [(i, 0, i+1, 1, 9e-5) for i in range(3)]

    def test_release_rollover_delay_and_cash_cap(self):
        def run(stress):
            return cash.sweep(self.mark, self.days, self.quotes, self.plan, 550_000., stress)

        d, t = run("open")
        np.testing.assert_array_equal(t.principal, [500_000.]*3)
        np.testing.assert_allclose(d.locked, [500_000.]*3+[0., 0.])
        np.testing.assert_allclose(d.fee, [250., 250., 250., 0., 0.])
        np.testing.assert_allclose(d.interest, [0., 50., 50., 50., 0.])
        self.assertAlmostEqual(d.nav.iat[-1], 1-600/550_000.)
        late, delayed = run("late")
        np.testing.assert_array_equal(delayed.date, self.days[[0, 2]])
        np.testing.assert_array_equal(delayed.available, self.days[[2, 4]])
        np.testing.assert_allclose(late.interest, [0., 0., 50., 0., 50.])
        np.testing.assert_array_equal(run("thin")[1].principal, [200_000.]*3)
        _, big = cash.sweep(self.mark, self.days, self.quotes, self.plan, 300_000_000.)
        np.testing.assert_array_equal(big.principal, [100_000_000.]*3)

    def test_fee_buffer_low_fill_and_missing_quote(self):
        # 首单本金和佣金恰好占满余额，成交利率低于保本点，下一笔只能出借一手。
        self.quotes["low"][2, 0] = np.nan
        d, t = cash.sweep(self.mark, self.days, self.quotes, self.plan, 200_100., "low")
        np.testing.assert_array_equal(t.principal, [200_000., 100_000.])
        self.assertAlmostEqual(d.free.iat[0], 0.)
        self.assertLess(d.nav.iat[-1], 1.)
        self.assertAlmostEqual(d.interest.sum(), 300_000.*.01/36500)
        self.assertAlmostEqual(d.fee.sum(), 150.)
        self.assertTrue((d.free >= -.01).all())
        _, tiny = cash.sweep(self.mark, self.days, self.quotes, self.plan, 100_000.)
        self.assertTrue(tiny.empty)
        # 正收益不增加下一笔的本金预算。
        _, earned = cash.sweep(self.mark, self.days, self.quotes, self.plan, 200_001.)
        np.testing.assert_array_equal(earned.principal, [100_000.]*3)

    def test_order_conflict_and_cutoff(self):
        self.mark.loc[self.days[1], "reserved"] = .9
        # 正常到期资金在交易日开盘可用，延迟到下一交易日就会与股票委托冲突。
        d, _ = cash.sweep(self.mark, self.days, self.quotes, self.plan[:1], 300_000.)
        self.assertAlmostEqual(d.free.iat[1], 29_920.)
        with self.assertRaises(ArithmeticError):
            cash.sweep(self.mark, self.days, self.quotes, self.plan[:1], 300_000., "late")
        with self.assertRaises(ValueError):
            cash.sweep(self.mark.iloc[:2], self.days, self.quotes, self.plan[:1], 300_000., "late")
        with self.assertRaises(ValueError):
            cash.sweep(self.mark.drop(self.days[2]), self.days, self.quotes, self.plan, 300_000.)


class RepoInputTests(TestCase):
    def test_rates_and_bad_cache(self):
        days, quotes = rates.read(ROOT/"data")
        with np.load(ROOT/"data"/"market.npz", allow_pickle=False) as f:
            ref = pd.DatetimeIndex(f["dates"])
        i = ref.searchsorted("2018-01-01")
        self.assertTrue(days.equals(ref[i-20:]))
        self.assertEqual(rates.TERMS, (1, 2, 3, 4, 7))
        np.testing.assert_array_equal(np.isnan(quotes["open"]).sum(0), [13, 12, 13, 13, 11])
        self.assertTrue(np.array_equal(np.isnan(quotes["open"]), np.isnan(quotes["low"])))
        for change in ("date", "term", "gap", "low", "zero"):
            with self.subTest(change=change):
                d = days.to_numpy("datetime64[D]").copy()
                terms = np.array(rates.TERMS)
                op, low = quotes["open"].copy(), quotes["low"].copy()
                r, c = np.argwhere(np.isfinite(op))[0]
                if change == "date":
                    d[2] = d[1]
                elif change == "term":
                    terms[1] = 5
                elif change == "gap":
                    low[r, c] = np.nan
                elif change == "low":
                    low[r, c] = op[r, c]+1
                else:
                    op[r, c] = 0.
                out = BytesIO()
                np.savez(out, dates=d, terms=terms, open=op, low=low)
                out.seek(0)
                with patch.object(rates.np, "load", return_value=np.load(out, allow_pickle=False)):
                    with self.assertRaises(ValueError):
                        rates.read(ROOT/"data")
