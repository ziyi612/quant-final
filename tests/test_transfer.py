"""深市股票池的完整性、交易日对齐、单位与退出处理。"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import research as r
from replication import portfolio_models, predict, simulate
from transfer import START, load_panel, period_indices


class WindowTests(unittest.TestCase):
    def test_sleeve_changes_only_after_execution_close(self):
        from robustness import sleeve_statistics
        prices = np.array([2., 3., 4., 2., 1.])
        first = np.array([0, 2])
        late = sleeve_statistics(prices, first, np.array([0., 1.]), 4)
        self.assertAlmostEqual(late["annualized_return"], -.75)
        self.assertAlmostEqual(late["max_drawdown"], -.75)
        early = sleeve_statistics(prices, first, np.array([1., 0.]), 4)
        self.assertAlmostEqual(early["annualized_return"], 1.)
        self.assertAlmostEqual(early["max_drawdown"], 0.)
        # 半仓时只在两个月初恢复到 50%，不做每日再平衡。
        half = sleeve_statistics(prices, first, np.array([.5, .5]), 4)
        self.assertAlmostEqual(half["annualized_return"], 1.5*.625-1)
        with self.assertRaisesRegex(ValueError, "sleeve"):
            sleeve_statistics(prices, first, np.array([1., 1.05]), 4)

    def test_rolling_uses_all_days_and_omission_preserves_compounding(self):
        from robustness import CANDIDATE, CONTROL, window_checks
        idx = pd.to_datetime(["2023-11-01", "2023-11-15", "2023-12-05", "2024-01-08"])
        gains = pd.DataFrame({CANDIDATE: [.1, -.1, .05, .2], CONTROL: [0., 0., 0., .1]}, index=idx)
        windows, omission = window_checks(gains, annual=3, months=2)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["sessions"], 3)
        self.assertAlmostEqual(windows[0]["candidate_annualized"], 1.1*.9*1.05-1)
        self.assertAlmostEqual(omission[0]["difference"], 1.2**3-1.1**3)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            window_checks(gains.drop(idx[2]), annual=3, months=2)


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = ROOT / "data"
        cls.b, cls.adv, cls.opening = load_panel(root/"transfer.npz", root/"market.npz")
        cls.cfg = dict(r.DEFAULT_CONFIG, backtest_start=START)
        cls.signals = [s for s in r.build_signals(cls.b, cls.cfg, adv20=cls.adv) if s.execute_index is not None]

    def test_stock_pools_are_disjoint_and_prior_exits_retained(self):
        with np.load(ROOT/"data"/"market.npz", allow_pickle=False) as data:
            self.assertFalse(set(self.b.codes).intersection(data["codes"]))
        self.assertEqual(len(self.b.codes), 1590)
        self.assertEqual(np.isfinite(self.b.out).sum(), 100)
        self.assertEqual(len(self.signals), 119)
        for s in self.signals:
            self.assertFalse((self.b.out[s.eligible] <= s.date.to_datetime64()).any())
            self.assertTrue((s.adv[s.eligible] >= 20000).all())
            self.assertIn(self.b.dates[s.execute_index], self.opening)

    def test_changed_tickers_have_one_continuous_position(self):
        from market_data import CODE_CHANGES, listed_as
        for code, (former, first) in CODE_CHANGES.items():
            if not code.startswith("sz.00"):
                continue
            label = code[3:]+".SZ"
            self.assertEqual((self.b.codes == label).sum(), 1)
            self.assertNotIn(former[3:]+".SZ", self.b.codes)
            j = pd.Index(self.b.codes).get_loc(label)
            i = self.b.dates.get_loc(first)
            self.assertEqual(listed_as(code, first), code)
            self.assertEqual(listed_as(code, str(self.b.dates[i-1].date())), former)
            self.assertTrue(np.isnat(self.b.out[j]))
            self.assertTrue((self.b.marks[i-1:i+1, j] > 0).all())
        # 两个生效日均应按新代码的当日涨跌幅连续计价，不能将旧证券份额清零。
        for first, label, pct in (("2018-12-26", "001872.SZ", .486038),
                                  ("2019-12-16", "001914.SZ", -4.8889)):
            i, j = self.b.dates.get_loc(first), pd.Index(self.b.codes).get_loc(label)
            self.assertAlmostEqual(self.b.marks[i, j]/self.b.marks[i-1, j]-1, pct/100, places=11)

    def test_duplicate_vendor_quotes_are_not_extra_securities(self):
        import sqlite3
        from contextlib import closing
        from market_data import dated_rows
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE quotes (code TEXT, d TEXT, amount REAL)")
            db.executemany("INSERT INTO quotes VALUES (?, ?, ?)", [
                ("sz.000043", "2019-12-13", 4.), ("sz.001914", "2019-12-13", 99.),
                ("sz.000043", "2019-12-16", 9.), ("sz.001914", "2019-12-16", 8.),
                ("sz.000043", "2019-12-17", 500.)])
            rows = dated_rows(db, "SELECT d, amount FROM quotes WHERE code=? ORDER BY d", "sz.001914")
        self.assertEqual(rows, [("2019-12-13", 4.), ("2019-12-16", 8.)])

    def test_reject_unconsolidated_panel(self):
        from transfer import from_arrays
        path = ROOT/"data"/"transfer.npz"
        with np.load(path, allow_pickle=False) as data:
            panel = dict(data)
        panel["codes"][0] = "000043.SZ"
        with self.assertRaisesRegex(ValueError, "aliases"):
            from_arrays(panel, panel["dates"], self.b.benchmark.to_numpy(), path)

    def test_active_session_during_delisting_period_is_marked(self):
        j = pd.Index(self.b.codes).get_loc("002087.SZ")
        i = self.b.dates.get_loc("2024-06-13")
        self.assertAlmostEqual(self.b.marks[i, j]/self.b.marks[i-1, j]-1, -.058824, places=11)
        self.assertFalse(any(s.eligible[j] for s in self.signals if s.date >= pd.Timestamp("2024-05-31")))

    def test_calendar_and_return_units_match_snapshot(self):
        signals, execution = period_indices(self.b.dates)
        with np.load(ROOT/"data"/"transfer.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(signals+1, execution)
            previous, current = self.b.marks[signals], self.b.marks[execution]
            valid = (previous > 0) & (current > 0)
            actual = current[valid]/previous[valid]-1
            np.testing.assert_allclose(actual, data["returns_e8"].T[execution][valid]/1e8, atol=1e-12)
            available = data["capital_available"]
            self.assertFalse((available > data["dates"][signals]).any())
            np.testing.assert_allclose(data["adv20"].T, self.adv.iloc[signals].to_numpy(), equal_nan=True)
        with self.assertRaisesRegex(ValueError, "20-day"):
            r.build_signals(self.b, dict(self.cfg, adv_window=21), adv20=self.adv)

    def test_terminal_event_does_not_change_selection_before_exit(self):
        b, signal = self.b, self.signals[0]
        cfg = dict(self.cfg, backtest_end=str(b.dates[signal.execute_index+1].date()))
        spec = portfolio_models(cfg)["peer_breadth"]
        forecasts = {signal.index: predict(b, signal)}

        def run(panel, policy):
            return simulate(panel, [signal], forecasts, dict(spec, terminal=policy),
                            cfg, self.opening, "staged")[0]

        base = run(b, "zero")
        # 第一次建仓后的交易日假设全部同时退出，分别核对归零和末价收回。
        terminal = np.full(len(b.codes), np.datetime64(base.date.iloc[1].date()), dtype="datetime64[D]")
        alternate = replace(b, out=terminal)
        zero = run(alternate, "zero")
        recovery = run(alternate, "last_mark_cash")
        self.assertAlmostEqual(zero.nav.iloc[0], base.nav.iloc[0])
        self.assertAlmostEqual(recovery.nav.iloc[0], base.nav.iloc[0])
        self.assertAlmostEqual(zero.nav.iloc[1], zero.cash.iloc[0])
        self.assertAlmostEqual(recovery.nav.iloc[1], base.nav.iloc[0])
        self.assertEqual(recovery.holdings.iloc[1], 0)
        self.assertGreater(zero.ended_value.iloc[1], 0.)

    def test_future_extension_preserves_all_historical_signals(self):
        from followup import CLUSTER, END, extend
        extended, adv, prices = extend(ROOT/"data")
        boundary = len(self.b.dates)
        self.assertEqual(extended.dates[-1], pd.Timestamp(END))
        self.assertEqual(len(extended.dates)-boundary, 97)
        self.assertEqual(np.sum(extended.ipo == np.datetime64(CLUSTER)), 19)
        np.testing.assert_array_equal(extended.marks[:boundary], self.b.marks)
        np.testing.assert_array_equal(extended.codes, self.b.codes)
        signals = [s for s in r.build_signals(extended, dict(self.cfg, backtest_end=END), adv20=adv)
                   if s.execute_index is not None]
        self.assertEqual(len(signals), len(self.signals)+6)
        for original, linked in zip(self.signals, signals):
            self.assertEqual(original.date, linked.date)
            np.testing.assert_array_equal(original.eligible, linked.eligible)
            np.testing.assert_allclose(original.raw, linked.raw, equal_nan=True, atol=1e-12)
            np.testing.assert_allclose(original.adv, linked.adv, equal_nan=True, atol=1e-12)
        self.assertEqual(signals[-6].date, pd.Timestamp("2025-12-31"))
        self.assertEqual(signals[-1].date, pd.Timestamp("2026-05-29"))
        for s in signals[-6:]:
            day = extended.dates[s.execute_index+1]
            self.assertIn(day, prices)
            quotes, flags = prices[day]
            np.testing.assert_array_equal(np.isfinite(quotes), flags > 0)

    def test_followup_does_not_force_exit_at_data_boundary(self):
        from followup import extend
        extended, _, _ = extend(ROOT/"data")
        previous = ~np.isnat(self.b.out)
        np.testing.assert_array_equal(self.b.out[previous], extended.out[previous])
        added = ~previous & ~np.isnat(extended.out)
        self.assertEqual(int(added.sum()), 1)
        self.assertEqual(int(np.isnat(extended.out).sum()), 1489)
        self.assertLess(extended.out[added][0], extended.dates[-1].to_datetime64())


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import history as h
        cls.h = h
        cls.path = ROOT/"data"/"history.npz"
        cls.cfg = dict(r.DEFAULT_CONFIG, backtest_start=h.FIRST, backtest_end=h.LAST)
        cls.b, cls.adv, cls.prices = h.load(cls.path, "sh")
        cls.signals = [s for s in r.build_signals(cls.b, cls.cfg, adv20=cls.adv) if s.execute_index is not None]

    def test_archive_dates_and_no_duplicate_issuer(self):
        self.assertEqual(len(self.signals), 132)
        self.assertEqual(self.signals[0].date, pd.Timestamp("2005-01-31"))
        self.assertEqual(len(self.b.codes), 1114)
        self.assertNotIn("600849.SH", self.b.codes)
        self.assertEqual((self.b.codes == "601607.SH").sum(), 1)
        self.assertEqual(np.isfinite(self.b.out).sum(), 41)
        for s in self.signals:
            self.assertGreaterEqual(s.index, self.cfg["history_window"])
            day = self.b.dates[s.execute_index+1]
            quotes, flags = self.prices[day]
            np.testing.assert_array_equal(flags > 0, np.isfinite(quotes))
        dates = self.b.dates[[s.execute_index for s in self.signals]]
        self.assertEqual(list(self.h.samples(dates)), ["archive"]*119+["bridge"]*13)

    def test_archive_does_not_fill_the_portfolio_with_ineligible_names(self):
        s = min(self.signals, key=lambda signal: signal.eligible.sum())
        model = next(x for x in r.make_specs(self.cfg) if x["strategy"] == "research_iv_capacity")
        held = np.ones(len(self.b.codes), dtype=bool)
        _, ids, w, _, _ = r.allocation(s, held, model, self.cfg, self.b, {})
        self.assertEqual(len(ids), 23)
        np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(s.eligible))
        self.assertLessEqual(w.max(), .02)
        self.assertAlmostEqual(w.sum(), .46)

    def test_shared_warmup_quotes_match_separate_source_window(self):
        with np.load(self.path) as x, np.load(ROOT/"data"/"transfer.npz") as y:
            shared = np.intersect1d(x["dates"], y["dates"])
            self.assertEqual(len(shared), 264)
            np.testing.assert_array_equal(x["dates"][-len(shared):], y["dates"][:len(shared)])
            names, old, new = np.intersect1d(x["sz_codes"], y["codes"], return_indices=True)
            self.assertEqual(len(names), 1236)
            np.testing.assert_array_equal(x["sz_returns_e8"][old, -len(shared):],
                                          y["returns_e8"][new, :len(shared)])

    def test_archive_rejects_unpublished_capital(self):
        idx, first = period_indices(self.b.dates, self.h.FIRST)
        counts = self.h.coverage("sh", self.b, self.signals, self.cfg)
        with np.load(self.path) as data:
            fields = {k: data[k] for k in ("sh_first", "sh_last", "sh_total_mv", "sh_capital_available",
                                           "sh_adv20", "sh_pb", "sh_status")}
            dates = data["dates"]
        self.h.check_coverage(counts, fields, "sh", dates, first, self.cfg)
        j = np.flatnonzero(self.signals[0].eligible)[0]
        fields["sh_capital_available"][j, 0] = dates[idx[0]+1]
        with self.assertRaisesRegex(ValueError, "Future capital"):
            self.h.check_coverage(counts, fields, "sh", dates, first, self.cfg)

    def test_bridge_starts_from_prior_close_and_is_not_annualized(self):
        dates = pd.to_datetime(["2014-12-30", "2014-12-31", "2015-01-05", "2015-01-06"])
        daily = pd.DataFrame({"market": "sh", "strategy": self.h.CONTROL, "cost_bps": 15,
                              "sample": self.h.samples(dates), "date": dates, "cash": .2,
                              "return_net": [0., 1., -.5, .1], "prior": [1., 1., 2., 1.],
                              "nav": [1., 2., 1., 1.1]})
        logs = daily.iloc[[0, 2]].assign(turnover=.2, below_target=0)
        levels = pd.Series([1., 1., 2., 2., 1.], index=dates.insert(0, pd.Timestamp("2014-12-29")))
        result = self.h.summarize(daily, logs, levels, logs, 252).set_index("sample")
        self.assertAlmostEqual(result.loc["bridge", "starting_nav"], result.loc["archive", "ending_nav"])
        self.assertAlmostEqual(result.loc["bridge", "total_return"], -.45)
        self.assertAlmostEqual(result.loc["bridge", "max_drawdown"], -.5)
        self.assertAlmostEqual(result.loc["bridge", "sse_composite_price_total"], -.5)
        self.assertTrue(np.isnan(result.loc["bridge", "annualized_return"]))

    def test_event_pnl_excludes_positions_bought_after_jump(self):
        from types import SimpleNamespace
        dates = pd.to_datetime(["2005-01-31", "2005-02-01", "2005-02-02"])
        panel = SimpleNamespace(marks=np.array([[1., 1.], [2., 3.], [2., 3.]]), dates=dates,
                                out=np.array(["2005-02-02", "NaT"], dtype="datetime64[D]"),
                                codes=np.array(["held", "new"]))
        daily = pd.DataFrame({"date": dates[1:], "prior": [1., 1.2]})
        events = self.h.opening_events(panel, [np.array([.2, 0.]), np.array([.2, .1])], daily, {})
        self.assertEqual(events.event.tolist(), ["jump", "write_off"])
        self.assertEqual(events.code.tolist(), ["held", "held"])
        np.testing.assert_allclose(events.contribution, [.2, -.4/1.2])


if __name__ == "__main__":
    unittest.main()
