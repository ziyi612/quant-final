"""验证闲置资金安排、股票优先预留、分红归属与交易日历。"""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import etf_inputs
import funds
import reserve


class ReserveTests(TestCase):
    def test_room_after_locked_stock(self):
        held = np.array([.65, 0.])
        goal = np.array([0., .55])
        # 第一只至少剩 35%，第二只目标 55%，剩余 10% 两只基金平分。
        room = reserve.reserve(held, goal, np.array([.30, .6]), np.array([1., .5]))
        np.testing.assert_allclose(room, [.05, .025])
        np.testing.assert_array_equal(reserve.reserve(held, goal, np.zeros(2), np.ones(2)), [0., 0.])
        np.testing.assert_allclose(reserve.reserve(held, goal, np.ones(2), np.array([0., 1.])), [0., .1])
        # 已持有且仍计划保留的部分不重复预留。
        np.testing.assert_allclose(reserve.reserve(held, held, np.zeros(2), np.ones(2)), [.1, .1])
        for invalid in ([0., 1.1], [-.1, 0.], [np.nan, .5], [.5]):
            with self.assertRaises(ValueError):
                reserve.reserve(held, goal, np.ones(2), np.array(invalid))

    def test_orders_and_cutoff(self):
        s = SimpleNamespace(index=2, date=pd.Timestamp("2020-01-02"))
        history = np.ones((3, 4))
        # 交易净值为 2，首只股票按委托价上界可售 0.66 / 1.1 = 0.60。
        units = np.array([1.3, 0., .2, 0.])
        goal = np.array([0., .55, 0., 0.])
        limit = np.array([.66, 2., 2., 2.])
        strength = {s.index: (np.array([.5, .8]), np.ones(2))}
        cases = {"cash": [0., 0.], "static": [.05, .05], "gold": [.025, 0.],
                 "bond": [0., .04], reserve.TRIAL: [.025, .04]}
        for rule, expected in cases.items():
            with self.subTest(rule=rule):
                policy = reserve.FundOrders(strength, rule)
                order = policy(s, history, units, .5, goal, limit, 1.1)
                np.testing.assert_allclose(order, [0., .55, *expected])
                self.assertAlmostEqual(policy.audit[0]["stock_held"], .65)
                self.assertAlmostEqual(policy.audit[0]["stock_target"], .55)
                with self.assertRaises(ValueError):
                    policy(s, np.ones((4, 4)), units, .5, goal, limit, 1.1)
                with self.assertRaises(ValueError):
                    policy(s, history, units, .5, goal+[0., 0., .01, 0.], limit, 1.1)
        np.testing.assert_array_equal(goal, [0., .55, 0., 0.])

    def test_votes_and_cost(self):
        stock = np.full(252, -.01)
        x = np.zeros((252, 2))
        x[-100, 0] = .02
        x[-1, 1] = .01
        np.testing.assert_allclose(funds.tail_multiplier(stock, x, .0005), [2/3, 1.])
        x[-1, 1] = .001  # 覆盖不了买卖各万分之五的往返费用。
        np.testing.assert_allclose(funds.tail_multiplier(stock, x, .0005), [2/3, 0.])
        with self.assertRaises(ValueError):
            funds.tail_multiplier(stock[1:], x[1:], .0005)

    def test_joint_tail_limit(self):
        stock = np.zeros(252)
        stock[:13] = -.02
        x = np.full((252, 2), .003)
        x[:13] = [-.01, -.02]
        # 三个期限均上涨，但股市最差 13 天内同跌幅度分别为一半和全部。
        np.testing.assert_allclose(funds.tail_multiplier(stock, x, .0005), [.5, 0.])

    def test_receivables_and_non_reinvestment(self):
        day = pd.bdate_range("2020-01-02", periods=5)
        nav = [1., .98, .98, .98, .97]
        d = pd.DataFrame(dict(date=day, nav=nav, close_before_trades=nav, cash=.1, trading_cost=0.,
                              intraday=0., entitlement=[0., .02, 0., 0., .01], wait=[0, 2, 0, 0, 1]))
        t = pd.DataFrame(dict(date=[day[2]], first_buys=[.1], first_sales=[.25], second_buys=[.05]))
        reserve.add_income(d, t)
        np.testing.assert_allclose(d.trading_nav, nav)
        np.testing.assert_allclose(d.nav, 1.)
        np.testing.assert_allclose(d.return_net, 0., atol=1e-14)
        np.testing.assert_allclose(d.cash, .1)
        np.testing.assert_allclose(d.receivable, [0., .02, .02, 0., .01])
        np.testing.assert_allclose(d.paid, [0., 0., 0., .02, 0.])
        np.testing.assert_allclose(d.uninvested_income, [0., 0., 0., .02, .02])
        self.assertAlmostEqual(t.turnover.iat[0], .2)


class FundCalendarTests(TestCase):
    def test_cached_events(self):
        series = funds.read(ROOT/"data")
        for j, name in enumerate(funds.CODES):
            listing, size = etf_inputs.LISTING[name]
            dates = series.dates[series.traded[:, j]]
            self.assertEqual(len(dates), size)
            self.assertEqual(dates[0], pd.Timestamp(listing))
            self.assertEqual(dates[-1], pd.Timestamp("2025-12-31"))
        self.assertFalse(series.income[:, 0].any())
        ex = np.flatnonzero(series.income[:, 1] > 0)
        self.assertEqual(len(ex), 4)
        for i, (record, day, paid, _) in zip(ex, etf_inputs.CASH, strict=True):
            self.assertEqual(series.dates[i-1], pd.Timestamp(record))
            self.assertEqual(series.dates[i], pd.Timestamp(day))
            self.assertEqual(series.dates[i+series.wait[i, 1]], pd.Timestamp(paid))
        with self.assertRaises(ValueError):
            series.align(series.dates[[0, 2]])
