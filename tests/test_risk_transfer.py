"""外部市场日历、冻结估计、卖单和稀疏成交容量的边界条件。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import common_risk as risk
from depth_inputs import Capacity
import response_inputs
import risk_action
import risk_transfer as transfer


class MinuteCalendar(TestCase):
    @staticmethod
    def frame():
        # 冬季半日市、夏时制。开市前一笔、早休市后一笔和常规收盘后一笔均不得使用。
        minutes = pd.to_datetime(["2023-11-22 20:59", "2023-11-22 14:30", "2023-11-24 14:29",
                                  "2023-11-24 14:30", "2023-11-24 17:59", "2023-11-24 18:00",
                                  "2024-06-03 13:30", "2024-06-03 19:59", "2024-06-03 20:00"], utc=True)
        close = np.array([100., 99., 10., 101., 105., 20., 102., 103., 30.])
        return pd.DataFrame(dict(symbol="IWM", ts=minutes, low=close-1., high=close+1.,
                                 close=close, volume=np.ones(len(close))))

    def test_half_day_and_dst(self):
        dates, values, counts = transfer.bars(self.frame(), "IWM")
        np.testing.assert_array_equal(dates, pd.to_datetime(["2023-11-24", "2024-06-03"]))
        np.testing.assert_array_equal(counts, [[210, 2, 2, 210], [390, 2, 2, 390]])
        self.assertEqual(values.shape, (2, 79))
        np.testing.assert_allclose(values.sum(axis=1), [.05, 103./105.-1.])
        self.assertAlmostEqual(values[0, 0], .01)
        self.assertAlmostEqual(values[0, 41], .04)
        self.assertFalse(values[0, 42:].any())

    def test_reject_ambiguous_minute_or_inconsistent_quotes(self):
        f = self.frame()
        for sample in (f.drop(index=3), f.assign(symbol="SPY"), pd.concat([f, f.iloc[:1]]),
                       f.assign(ts=f.ts.dt.tz_localize(None)), f.assign(low=f.close+1.),
                       f.assign(volume=0), f.assign(ts=f.ts+pd.Timedelta(seconds=1))):
            with self.subTest():
                with self.assertRaises(ValueError):
                    transfer.bars(sample, "IWM")

    def test_archive_and_coverage(self):
        days, stats, counts = transfer.read(ROOT/"data")
        year = transfer.audit(days, counts).groupby("symbol").sum()
        self.assertEqual(len(days), 2717)
        self.assertEqual(stats.shape, (len(days), 4, 3))
        self.assertTrue(year.half_days.eq(21).all())
        self.assertTrue(year.incomplete_close.eq(1).all())
        self.assertEqual(year.missing.sum(), 213)
        self.assertTrue((year.days == len(days)).all())


class FrozenTransfer(TestCase):
    def test_aggregation_matches_full_paths_and_future_does_not_affect_forecast(self):
        rng = np.random.default_rng(719)
        days = pd.bdate_range("2016-02-01", "2022-02-28")
        home = .001*rng.normal(size=(len(days), 2, 49))
        abroad = .001*rng.normal(size=(len(days), 2, 79))
        models = risk.fit(days, home)
        raw = risk.inputs(risk.WEIGHTS@abroad)
        compressed = transfer.prepared(transfer.aggregate(abroad))
        for a, b in zip(raw, compressed, strict=True):
            np.testing.assert_array_equal(a, b)
        forecast = risk.apply(days, compressed, models)
        until = 200
        after = risk.apply(days[:-until], transfer.prepared(transfer.aggregate(abroad[:-until])), models)
        self.assertTrue(after[0].equals(forecast[0][:-until]))
        for name, array in after[2].items():
            np.testing.assert_array_equal(forecast[2][name][:-until], array)
        with self.assertRaises(ValueError):
            risk.apply(days, compressed, models[:-1])
        with self.assertRaises(ValueError):
            transfer.aggregate(home)

    def test_monthly_reset_cost_and_earliest_sale(self):
        dates = pd.to_datetime(["2022-01-26", "2022-01-27", "2022-01-28", "2022-01-31", "2022-02-01"])
        change = np.array([.33, 0., -.25, .50, -.1])
        fraction = np.array([0., .5, .5, 1., 0.])
        baseline = transfer.hold(dates, change, fraction, 0.)
        np.testing.assert_allclose(baseline.sold, [0., 0., .375, 0., 0.])
        np.testing.assert_allclose(baseline.bought, [1., 0., 0., 0., .375])
        np.testing.assert_allclose(baseline.nav, [1., 1., .75, .9375, .88125])
        paid = transfer.hold(dates, change, fraction, .005)
        np.testing.assert_allclose(paid.cost, (paid.bought+paid.sold)*.005)
        np.testing.assert_allclose(paid.nav, paid.cash+paid.equity)
        np.testing.assert_allclose(paid.nav, paid.nav.shift(fill_value=1.)
                                   +paid.equity.shift(fill_value=0.)*change-paid.cost)
        self.assertGreater(paid.sold[2], 0.)
        self.assertLess(paid.nav.iloc[-1], baseline.nav.iloc[-1])
        fraction[2] = 0.
        changed = transfer.hold(dates, change, fraction, 0.)
        pd.testing.assert_frame_equal(changed[:3], baseline[:3])
        self.assertGreater(changed.sold[3], 0.)
        with self.assertRaises(ValueError):
            transfer.hold(dates[::-1], change, fraction, 0.)


class Supplements(TestCase):
    def test_capacity_reindexes_both_tables_without_duplicates(self):
        days = pd.bdate_range("2020-02-03", periods=2)

        def table(names, index):
            return Capacity(days, np.array(names), np.array([101, 102], np.int32),
                            np.array([[1, 5], [2, 9]], np.uint32), np.array(index, np.uint32))

        left = table(["b", "d"], [0, 3])
        right = table(["a", "b"], [0, 3])
        result = response_inputs.append(left, right)
        np.testing.assert_array_equal(result.names, ["a", "b", "d"])
        np.testing.assert_array_equal(result.index, [0, 1, 4, 5])
        np.testing.assert_array_equal(result.previous, [101, 101, 102, 102])
        with self.assertRaises(ValueError):
            response_inputs.append(left, left)
        with self.assertRaises(ValueError):
            response_inputs.locations(left, days, right.names)

    def test_risk_order_only_sells_after_settlement(self):
        days = pd.bdate_range("2020-01-02", periods=7)
        forecast = np.ones((len(days), 4))
        intraday = forecast.copy()
        intraday[:, 0] = 4.
        archive = days, None, dict(year=forecast, quarter=forecast, intraday_low=intraday)
        inputs = SimpleNamespace(status=np.ones((len(days), 5), np.int8), capacity=np.full((len(days), 5), 1000))
        trader = risk_action.Continuous(inputs, days, archive, "intraday")
        raw = np.zeros((7, 4))
        raw[0, 1] = 1.
        schedule = SimpleNamespace(index=0, raw=raw, eligible=np.array([True]*5+[False, False]))
        trader.start([schedule])
        units = np.array([.4, .2, 0., 0., 0., .1, .1])
        history = np.ones((len(days), 7))
        spec = dict(initial_capital=10_000_000, cost_bps=0)
        cfg = dict(capacity_participation=.05)
        upper = np.full(7, 1.1)
        trader.observe(0, 1.)
        trader.set_goal(0, units, .2, history[0], units)
        trader.observe(1, 1.)
        with self.assertRaises(ArithmeticError):
            trader.prepare(1, units, .2, history[:2], spec, cfg, upper)
        trader.observe(2, 1.)
        ticket = trader.prepare(2, units, .2, history[:3], spec, cfg, upper)
        np.testing.assert_allclose(ticket.sell, [.2, 0., 0., 0., 0., 0., 0.])
        empty = np.zeros(5)
        sell = ticket.sell[:-2].copy()
        with self.assertRaises(ValueError):
            trader.settle_session(ticket, 2, days[2], 0., (empty, sell, empty, sell))
        with self.assertRaises(ArithmeticError):
            trader.settle_session(ticket, 3, days[3], 0., (sell, sell, sell, sell))
        fill = trader.settle_session(ticket, 3, days[3], 0., (empty, sell, empty, sell))
        self.assertAlmostEqual(fill.sold, .2)
        trader.observe(3, 1.)
        self.assertIsNone(trader.prepare(3, units+fill.change, .4, history[:4], spec, cfg, upper))
        self.assertEqual(trader.checks[0]["earliest"], days[3])
        self.assertFalse(trader.checks[1]["ordered"])
