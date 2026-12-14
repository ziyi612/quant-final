"""公告滞后、风险路径、交易容量与新增现金账的合成检查。"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import disclosures
import market_data
import research
import resilience as rs
import resilience_inputs as ri
import resilience_study as study


def records(rows):
    x = pd.DataFrame(rows, columns=["ticker", "period", "known", "assets", "profit"])
    x.period, x.known = pd.to_datetime(x.period), pd.to_datetime(x.known)
    return x


class TradingCostTests(TestCase):
    def test_entry_exit_and_round_trip_costs(self):
        daily = pd.DataFrame(dict(bought=[100000., 0., 100000., 0.], sold=[0., 100000., 100000., 0.],
                                  trading_cost=[50., 50., 100., 0.], cost_bps=5))
        study.check_costs(daily)
        for costs in ([50., 50., 50., 0.], [50., 50., 200., 0.], [50., 50., 100., 1.]):
            with self.assertRaises(ArithmeticError):
                study.check_costs(daily.assign(trading_cost=costs))
        with self.assertRaises(ValueError):
            study.check_costs(daily.assign(cost_bps=15))
        with self.assertRaises(ValueError):
            study.check_costs(daily.assign(sold=np.nan))

    def test_market_impact_and_stress_labels(self):
        daily = pd.DataFrame(dict(bought=[0., 100000., 0.], sold=[100000., 100000., 0.],
                                  trading_cost=[50., 107., 0.], severe=[False, True, True]))
        study.check_costs(daily)
        full = daily.assign(buy_impact=[0., 2., 0.], sell_impact=[0., 5., 0.])
        study.check_costs(full)
        with self.assertRaises(ValueError):
            study.check_costs(daily, severe=False)
        with self.assertRaises(ValueError):
            study.check_costs(full.drop(columns="buy_impact"))
        with self.assertRaises(ValueError):
            study.check_costs(full.assign(buy_impact=[0., 2., 1.]))
        with self.assertRaises(ArithmeticError):
            study.check_costs(full.assign(trading_cost=[50., 108., 0.]))
        with self.assertRaises(ArithmeticError):
            study.check_costs(daily.assign(trading_cost=[50., 99., 0.]))
        with self.assertRaises(ArithmeticError):
            study.check_costs(daily.assign(trading_cost=[50., 107., 1.]))


class FinancialTests(TestCase):
    def test_disclosure_is_not_same_day_and_expires(self):
        frame = records([("a", "2017-12-31", "2018-03-01", 80., -1.),
                         ("a", "2018-12-31", "2019-02-12", 100., 7.)])
        dates = ["2019-02-11", "2019-02-12", "2019-02-13", "2019-07-09", "2019-07-10"]
        score, known = disclosures.snapshots(frame, dates, ["b", "a"])
        np.testing.assert_allclose(score[:, 1], [np.nan, np.nan, .1, .1, np.nan])
        self.assertTrue(np.isnat(known[:, 0]).all())
        self.assertEqual(known[2, 1], np.datetime64("2019-02-12"))
        self.assertTrue(np.isnan(score[:, 0]).all())

    def test_late_annual_does_not_replace_quarter(self):
        frame = records([("a", "2017-12-31", "2018-02-28", 100., 12.),
                         ("a", "2018-03-31", "2018-04-19", 200., 2.),
                         ("a", "2018-12-31", "2019-04-30", 300., 20.),
                         ("a", "2019-03-31", "2019-04-12", 400., 8.)])
        dates = ["2019-04-12", "2019-04-13", "2019-05-01"]
        x, _ = disclosures.snapshots(frame, dates, ["a"])
        np.testing.assert_allclose(x[:, 0], [np.nan, .03, .03])
        y, _ = disclosures.snapshots(frame.iloc[:2], dates, ["a"])
        self.assertTrue(np.isnan(y).all())

    def test_missing_new_period_is_neutral(self):
        frame = records([("a", "2017-12-31", "2018-02-28", 100., 12.),
                         ("a", "2018-12-31", "2019-03-01", 300., 20.),
                         ("a", "2019-03-31", "2019-04-12", 400., 8.)])
        dates = ["2019-04-12", "2019-04-13"]
        x, _ = disclosures.snapshots(frame, dates, ["a"])
        np.testing.assert_allclose(x[:, 0], [.08, np.nan])

    def test_unseen_ticker_and_future_record(self):
        frame = records([("a", "2019-03-31", "2019-04-25", 80., -1.)])
        scores, known = disclosures.snapshots(frame, ["2018-01-01"], ["a", "b"])
        self.assertTrue(np.isnan(scores).all() and np.isnat(known).all())

    def test_complete_reports_and_historical_symbols(self):
        tables = {}
        for j, (name, fields) in enumerate(disclosures.SOURCES.items()):
            tab = pd.DataFrame({"code": ["sz.000022", "sz.001872", "sz.001872"],
                                "day": [f"2018-04-{10+j}", "2018-04-03", "2019-08-31"],
                                "period": ["2018-03-31", "2018-03-31", "2019-03-31"]})
            for key in fields:
                tab[key] = [5., 90., 2.]
            tables[name] = tab
        data = disclosures.reports(tables, ["001872.SZ"])
        self.assertEqual(len(data), 1)
        self.assertEqual(data.known.iloc[0], pd.Timestamp("2018-04-12"))
        self.assertEqual(data.profit.iloc[0], 5.)

    def test_ties_and_neutrality(self):
        z = np.array([[1., np.nan, 2.], [1., np.nan, 2.], [3., 9., 2.]])
        a = rs.composite(z)
        self.assertEqual(a[0], a[1])
        self.assertGreater(a[2], 0.)
        np.testing.assert_array_equal(rs.composite(np.full((10, 3), np.nan)), np.zeros(10))


class RiskTests(TestCase):
    def test_as_of_prices(self):
        rng = np.random.default_rng(105)
        p = np.exp(np.cumsum(rng.normal(0., .04, (130, 25)), axis=0))
        def path(marks):
            days = pd.bdate_range("2019-01-01", periods=len(marks))
            signals = [SimpleNamespace(index=i, date=days[i], eligible=(np.arange(25) >= j),
                                       raw=np.column_stack([np.ones(25), np.arange(25)]))
                       for j, i in enumerate([63, 86, 102]) if i < len(days)]
            return rs.risk_path(SimpleNamespace(marks=marks, dates=days), signals)
        a, b = path(p[:95]), path(p)
        pd.testing.assert_frame_equal(a, b.loc[:94], check_exact=True)
        p[95:] *= 20
        pd.testing.assert_frame_equal(a, path(p).loc[:94], check_exact=True)

    def test_basket_scalar_reference(self):
        rng = np.random.default_rng(12)
        prices = np.exp(rng.normal(0., .02, (62, 10)))
        result = rs.basket(prices)
        for t in (21, 25, 61):
            value = result.iloc[t-21]
            window = np.log(prices[t-21:t+1])
            r = np.diff(window, axis=0).mean(axis=1)
            estimates = [np.std(r), 1.4826*np.median(abs(r-np.median(r))),
                         np.sqrt(np.pi/2*np.mean(abs(r[1:]*r[:-1])))]
            self.assertAlmostEqual(value.vol, np.median(estimates))
            self.assertAlmostEqual(value.breadth, (prices[t] > prices[t-5]).mean())
            self.assertAlmostEqual(value.drawdown, window[-1].mean()-window[-11:].mean(axis=1).max())

    def test_recovery_is_bounded_and_expires(self):
        frame = pd.DataFrame(dict(vol=.04, fast=.04, slow=.04, daily=-.01, breadth=.4, drawdown=0.),
                             index=range(12))
        frame.loc[0, "drawdown"] = -.12
        frame.loc[[2, 7], "daily"] = .01
        result = rs.corridor(frame, frame)
        np.testing.assert_array_equal(result.floor, np.r_[0., 0., np.full(5, .75), np.zeros(5)])
        np.testing.assert_allclose(result.ceiling, .5)
        controller = rs.Controller(None, result, .02)
        target = controller.rebalance(SimpleNamespace(index=2, date="x"), np.full(100, .0025))
        self.assertAlmostEqual(target.sum(), .5)
        self.assertAlmostEqual(controller.aim(7), .25)
        frame.loc[8, ["fast", "breadth"]] = [.03, .7]
        self.assertAlmostEqual(rs.corridor(frame, frame).ceiling.iloc[8], np.sqrt(.5))

    def test_one_way_resize(self):
        held = np.array([.03, .015, 0., 0., .002])
        aim = np.array([.01, .01, .02, .01, 0.])
        valid = np.array([True, True, False, True, True])
        out = rs.resize(held, .75, aim, valid, .02)
        np.testing.assert_allclose(out, [.03, .02, 0., .02, .002])
        np.testing.assert_allclose(rs.resize(held, .01, aim, valid, .02), held*.01/held.sum())

    def test_partial_history_and_missing_volume(self):
        x = np.ones((7, 55, 3))
        x[3] *= 20_050_000
        x[6] = 0.
        x[6, 22, 0] = 1.
        x[5, 22, 1] = 0.
        x[6, 22, 2] = np.nan
        state, blocks = ri.trading(x)
        np.testing.assert_array_equal(state[22], [3, 0, 0])
        self.assertTrue((blocks[:19] == 0).all())
        self.assertTrue((blocks[22:42, 1:] == 0).all())
        self.assertTrue((blocks[42:] == 200).all())
        np.testing.assert_array_equal(ri.trading(x[:, :30])[1], blocks[:30])


class OrderTests(TestCase):
    def setUp(self):
        self.n = 100
        self.prices = np.ones((70, self.n))
        flags = np.ones_like(self.prices, dtype=np.uint8)
        capacity = np.full_like(flags, 200, dtype=np.uint16)
        self.source = ri.Inputs(flags, capacity, {}, pd.DataFrame())
        self.risk = pd.DataFrame(dict(ceiling=1., floor=0.), index=range(70))
        self.spec = dict(impact_coefficient=1., cost_bps=50, initial_capital=1e8)
        self.cfg = dict(research.DEFAULT_CONFIG, capacity_participation=.025)
        self.upper = np.full(self.n, 1.1)
        self.bands = market_data.auction_bands(np.full(self.n, "600000.SH"))
        self.target = np.full(self.n, .009)
        self.ended = np.zeros(self.n, bool)

    def controller(self, risk=None):
        c = rs.Controller(self.source, self.risk if risk is None else risk, .02)
        c.rebalance(SimpleNamespace(index=63, date="2021-01-01"), self.target)
        return c

    def prepare(self, c, i, held, cash):
        return c.prepare(i, held, cash, self.prices[:i+1], self.spec, self.cfg, self.upper)

    def fill(self, c, ticket, i, mark):
        return c.execute(ticket, i, pd.Timestamp("2021-01-06"), mark, self.prices[i-1], self.ended,
                         self.bands, self.cfg, .005)

    def test_no_same_day_or_second_session_conflict(self):
        c = self.controller()
        h = np.zeros(self.n)
        self.assertIsNone(self.prepare(c, 64, h, 1.))
        self.assertIsNone(self.prepare(c, 65, self.target, .1))
        t = self.prepare(c, 65, h, 1.)
        with self.assertRaises(ValueError):
            self.fill(c, t, 65, self.prices[65])
        self.assertIsNone(self.prepare(c, 66, h, 1.))

    def test_submission_precedes_flags_and_execution(self):
        c = self.controller()
        ticket = self.prepare(c, 65, np.zeros(self.n), 1.)
        self.source.status[66, :2] = [3, 0]
        self.ended[2] = True
        mark = self.prices[66].copy()
        mark[3] = 1.10
        checked = self.prepare(self.controller(), 65, np.zeros(self.n), 1.)
        np.testing.assert_array_equal(ticket.funded.units, checked.funded.units)
        fill = self.fill(c, ticket, 66, mark)
        np.testing.assert_array_equal(fill.change[:4], 0.)
        self.assertTrue((fill.change[4:] > 0).all())
        self.assertLessEqual(fill.bought*1.005+fill.buy_impact, fill.reserved+1e-12)
        self.assertLessEqual(c.log[-1]["max_participation"], .025+1e-12)
        self.assertAlmostEqual(fill.sold, 0.)

    def test_reject_duplicate_or_unrelated_order(self):
        c = self.controller()
        t = self.prepare(c, 65, np.zeros(self.n), 1.)
        other = self.controller()
        self.prepare(other, 65, np.zeros(self.n), 1.)
        with self.assertRaises(ValueError):
            self.fill(other, t, 66, self.prices[66])
        self.fill(c, t, 66, self.prices[66])
        with self.assertRaises(ValueError):
            self.fill(c, t, 66, self.prices[66])

    def test_missing_capacity_and_price_limit_sales(self):
        risk = self.risk.copy()
        risk.loc[65, "ceiling"] = .5
        c = self.controller(risk)
        self.source.capacity[65, 0] = 0
        self.source.status[66, 1] = 0
        mark = self.prices[66].copy()
        mark[2] = .90
        ticket = self.prepare(c, 65, self.target, .1)
        fill = self.fill(c, ticket, 66, mark)
        np.testing.assert_array_equal(fill.change[:3], 0.)
        self.assertLess(fill.change[3], 0.)
        self.assertAlmostEqual(fill.bought, 0.)

    def test_multi_day_repo_rejected(self):
        day = pd.Timestamp("2020-01-01")
        with self.assertRaises(ValueError):
            study.overnight(pd.DataFrame(), SimpleNamespace(date=[day], completion=[]), [],
                            ([], {}, [(0, 1, 2, 2, 0.)]), 100_000_000.)
