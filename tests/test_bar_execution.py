from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import bar_execution as broker
import bar_inputs as bars
import bar_study as bars_study
import research
import settlement


class IntradayTests(TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2024-06-17", periods=3)
        self.codes = np.array(["000001.SZ", "688001.SH"])
        self.rows = np.zeros((6, 48, 3), np.uint32)
        self.rows[:] = [101, 99, 10_000]
        self.market = bars.Tape(self.days, self.codes, np.full(6, 100, np.int32), np.zeros(6, bool),
                                self.rows, used=np.zeros(6, bool))
        self.b = SimpleNamespace(dates=self.days, codes=np.array([*self.codes, "518880.SH", "511010.SH"]))
        self.spec = dict(initial_capital=100_000, cost_bps=15)
        self.cfg = dict(research.DEFAULT_CONFIG, backtest_start=self.days[1], backtest_end=self.days[2],
                        capacity_participation=.05)
        self.prior = np.ones(4)
        self.order = settlement.ReservedBuy(np.array([.005, 0., 0., 0.]), np.full(4, 1.1), 1., .0056)
        self.held = np.array([0., .00354, 0., 0.])

    def ticket(self, last=False):
        session = broker.Session(self.market, .05, last=last)
        session.start(self.b, self.spec, self.cfg, "next_close")
        return session

    def execute(self, session):
        return session.match_equity(1, "first", self.prior, self.order, self.held, self.held, np.zeros(4, bool))

    def test_pessimistic_valuation_and_order_funding(self):
        session = self.ticket()
        bought, sold, out, back = self.execute(session)
        np.testing.assert_allclose(bought, [.005, 0.])
        np.testing.assert_allclose(sold, [0., .00354])
        np.testing.assert_allclose(out, bought*1.01)
        np.testing.assert_allclose(back, sold*.99)
        self.assertEqual(session.events[0]["filled_bars"], 2)
        with self.assertRaises(ValueError):
            self.execute(session)

    def test_closed_intervals_suspension_st_and_adjustment(self):
        self.market.st[2] = True
        self.market.previous[3] = 0
        for leg in self.execute(self.ticket()):
            np.testing.assert_array_equal(leg, 0.)
        self.market.st[2] = False
        self.market.previous[2] = 50
        self.rows[2] = [51, 50, 10000]
        self.rows[2, -3:, 2] = 0
        bought, _, out, _ = self.execute(self.ticket())
        self.assertAlmostEqual(bought[0], .005)
        self.assertAlmostEqual(out[0], .0051)
        self.assertEqual(self.execute(self.ticket(last=True))[0][0], 0.)
        self.rows[2, :, 0] = 55
        self.assertEqual(self.execute(self.ticket())[0][0], 0.)

    def fill(self, raw, request=80_000., last=False, star=False):
        return broker.breakdown(raw, np.array([100]), np.array([.098]), np.array([star]), .05,
                                np.array([request]), np.array([False]), np.array([False]), np.array([110]),
                                last=last)[0][0]

    def test_no_future_volume_or_price_leakage_across_intervals(self):
        raw = self.rows[:1].copy()
        raw[0, :4, 2] = [2_000, 10_000, 4_500, 1_000]
        initial = self.fill(raw)
        np.testing.assert_array_equal(initial[:4], [0., 100., 200., 0.])
        self.assertEqual(initial[24], 0.)
        raw[0, 10:, :] = [120, 101, 2_000_000]
        changed = self.fill(raw)
        np.testing.assert_array_equal(initial[:10], changed[:10])
        np.testing.assert_array_equal(changed[10:], 0.)
        self.assertEqual(self.fill(raw, last=True).sum(), 0.)
        self.assertEqual(self.fill(raw, star=True).sum(), 225.+5*500.)

    def test_order_never_expands_or_uses_partial_lots_to_buy(self):
        raw = self.rows[:1]
        self.assertEqual(self.fill(raw, 730.).sum(), 700.)
        self.assertEqual(self.fill(raw, 530., star=True).sum(), 500.)
        self.assertEqual(self.fill(raw, 201.6, star=True).sum(), 201.)
        self.assertEqual(self.fill(raw, 730., last=True).sum(), 500.)
        self.assertEqual(self.fill(raw, 0.).sum(), 0.)
        with self.assertRaises(ValueError):
            self.fill(raw, -1.)
        with self.assertRaises(ValueError):
            self.fill(raw[:, :-1])
        with self.assertRaises(ValueError):
            broker.Session(self.market, 1.5, last=True)

    def test_compact_table_rejects_missing_or_duplicate_orders(self):
        self.execute(self.ticket())
        self.market.lookup(0, np.array([0]))
        with TemporaryDirectory() as folder:
            bars.pack(self.market, Path(folder)/bars.FILE)
            saved = bars.read(Path(folder))
            self.assertEqual(len(saved.index), 3)
            for x, y in zip(self.market.lookup(1, np.array([1, 0])), saved.lookup(1, np.array([1, 0])), strict=True):
                np.testing.assert_array_equal(x, y)
            with self.assertRaises(ValueError):
                saved.lookup(0, np.array([1]))
            with self.assertRaises(ValueError):
                saved.lookup(-1, np.array([0]))
            with self.assertRaises(ValueError):
                replace(saved, index=saved.index[[0, 1, 1]])
            with self.assertRaises(ValueError):
                bars.pack(saved, Path(folder)/bars.FILE)

    def test_settlement_does_not_reject_earlier_trades_using_close(self):
        b = self.b
        b.marks = np.ones((3, 4))
        b.marks[1:, 0] = 1.1
        b.out = np.full(4, np.datetime64("NaT", "D"))
        sig = SimpleNamespace(date=self.days[0], index=0, execute_index=1, adv=np.full(4, 5000.),
                              z=np.zeros((4, 2)), volatility=np.full(4, .02))
        # 盘中可买但收盘涨停。第一天只成交 500 股。次日按当日除权参考价重估。
        self.rows[2, 2:, :] = 0
        self.rows[4] = [110, 109, 10000]
        self.market.previous[4] = 110
        rates = {self.days[2]: (np.ones(4), np.ones(4))}
        auction = broker.Session(self.market, .05, last=False)
        pick = (None, np.array([0]), np.array([.01]), None, None)
        with patch("research.allocation", return_value=pick), patch("research.trade_masks",
                   return_value=(np.zeros(4, bool), np.zeros(4, bool))):
            daily, _, final = settlement.replay(b, [sig], None, self.spec, self.cfg, rates, "next_close",
                                                 auction=auction)
        self.assertAlmostEqual(daily.bought.iloc[0], .00505)
        self.assertAlmostEqual(daily.intraday.iloc[0], .00045)
        self.assertAlmostEqual(daily.bought.iloc[1], .0055)
        self.assertAlmostEqual(final[0][0], .01)
        self.assertAlmostEqual(daily.nav.iloc[-1], 1.+.00045-.01055*.0015)
        self.assertEqual(len(auction.events), 2)

    def test_position_weight_explains_same_basket_different_sizes(self):
        def attribution(a, changes):
            net = a*np.asarray(changes)
            x = pd.DataFrame(0., columns=bars_study.attribution.LEGS, index=self.days)
            x["market"], x["net"] = net, net
            nav = (1.+net).cumprod()
            frame = pd.DataFrame(dict(nav=nav, stock=a*nav, interest=0.), index=self.days)
            frame.attrs["attribution"] = x
            return frame
        first = dict(sample="review", capital=100000000, cost_bps=15, severe=False,
                     window="last", level="five", rule="guarded")
        next_case = {**first, "window": "session"}
        recorder = bars_study.Attribution()
        for key, size in [(first, .2), (next_case, .6)]:
            frame = attribution(size, [0., .02, -.04])
            recorder(key, frame)
            self.assertFalse(frame.attrs)
        with self.assertRaises(ValueError):
            recorder.summarize(pd.DataFrame([first]))
        result = recorder.summarize(pd.DataFrame([first, next_case]))
        comparison = result["differences"]
        self.assertEqual(len(result["attribution"]), 6)
        np.testing.assert_allclose(comparison.total, comparison.exposure, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(comparison.composition, 0., atol=1.e-13, rtol=0.)
        drawdowns = comparison[comparison.measure == "original_drawdown_log"].set_index("window")
        self.assertAlmostEqual(drawdowns.loc["last", "total"], np.log(.976/.992))
        self.assertAlmostEqual(drawdowns.loc["session", "total"], np.log(.992/.976))

    def test_incremental_quotes_use_disjoint_keys(self):
        self.execute(self.ticket())
        with TemporaryDirectory() as folder:
            base = Path(folder)
            bars.pack(self.market, base/bars.FILE)
            first = bars.read(base)
            self.market.lookup(2, np.array([0, 1]))
            bars.supplement(self.market, first, base/"extra.npz")
            other = bars.read(base, "extra.npz")
            combined = bars.combine(first, other)
            self.assertEqual(len(combined.index), 4)
            for i, day in enumerate(self.days[1:], start=1):
                expected = self.market.lookup(i, np.arange(2))
                got = combined.lookup(combined.dates.get_loc(day), pd.Index(combined.codes).get_indexer(self.codes))
                for a, b in zip(got, expected, strict=True):
                    np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                bars.combine(first, first)

    def test_uniform_schedule_and_volume_causality(self):
        raw = self.rows[:2].copy()
        def replay():
            return broker.breakdown(raw, np.full(2, 100), np.full(2, .098), np.array([False, True]), .05,
                                    np.array([4600., 9205.]), np.zeros(2, bool), np.zeros(2, bool), np.full(2, 110),
                                    last=False, paced=True)[0]
        fills = replay()
        np.testing.assert_allclose(fills.sum(1), [4600., 9205.])
        np.testing.assert_array_equal(fills[:, [0, 24]], 0.)
        np.testing.assert_array_equal(fills[0, fills[0] > 0.], 100.)
        self.assertTrue((fills[1, fills[1] > 0.] >= 200.).all())
        raw[:, 8:11, 2] = 0
        stopped = replay()
        np.testing.assert_array_equal(stopped[:, :8], fills[:, :8])
        np.testing.assert_array_equal(stopped[:, 8:12], 0.)
        self.assertGreater(stopped[0, 12], 100.)
        self.assertAlmostEqual(stopped[0].sum(), 4600.)
        with self.assertRaises(ValueError):
            broker.Session(self.market, .05, last=True, paced=True)

    def test_retry_sales_are_not_funding_buy_orders(self):
        # 账户共 1 元净值，先卖掉一部分，第二天可继续卖。第二天委托不能预支新卖款。
        b = self.b
        b.marks = np.ones((3, 4))
        b.out = np.full(4, np.datetime64("NaT", "D"))
        sig = SimpleNamespace(date=self.days[0], index=0, execute_index=1, adv=np.full(4, 5000.),
                              z=np.zeros((4, 2)), volatility=np.full(4, .02))
        self.rows[2, 2:, :] = 0
        rates = {self.days[2]: (np.ones(4), np.ones(4))}
        pick = (None, np.array([1]), np.array([.1]), None, None)
        initial = np.array([.02, 0., 0., .98]), 0.
        spec = dict(self.spec, impact_coefficient=1.)
        def trial(again):
            venue = broker.Session(self.market, .05, last=False, retry_sales=again)
            with patch("research.allocation", return_value=pick), patch("research.trade_masks",
                       return_value=(np.zeros(4, bool), np.zeros(4, bool))):
                return settlement.replay(b, [sig], None, spec, self.cfg, rates, "next_close", initial,
                                         auction=venue)
        one, _, first = trial(False)
        two, log, second = trial(True)
        self.assertAlmostEqual(two.sold.iat[0], .005*.99)
        self.assertAlmostEqual(two.sold.iat[1], .015*.99)
        self.assertAlmostEqual(log.second_sales.iat[0], two.sold.iat[1])
        self.assertAlmostEqual(first[0][0], .015)
        self.assertAlmostEqual(second[0][0], 0.)
        np.testing.assert_array_equal(one.bought, two.bought)
        np.testing.assert_array_equal(one.reserved, two.reserved)
        self.assertEqual(two.bought.iat[0], 0.)
        self.assertGreater(two.bought.iat[1], 0.)
        self.assertLess(two.bought.iat[1], two.sold.iat[0])
        self.assertAlmostEqual(two.sell_impact.sum(), .0198*.02*np.sqrt(.0198/50))
        self.assertAlmostEqual(two.cash.iat[1], two.sold.sum()-two.bought.sum()-two.trading_cost.sum())
        self.assertAlmostEqual(two.nav.iat[1], second[1]+second[0].sum())
        self.rows[4, :, :] = 0
        halted, _, account = trial(True)
        np.testing.assert_allclose(halted.nav, one.nav)
        np.testing.assert_allclose(account[0], first[0])

    def test_offline_quota_files(self):
        data = Path(__file__).resolve().parents[1]/"data"
        first = bars.read(data)
        extended = bars.read(data, "staggered_capacity.npz")
        joined = bars.combine(first, extended)
        self.assertEqual(len(joined.index), len(first.index)+len(extended.index))
        self.assertTrue((joined.bars[:, :, 0] >= joined.bars[:, :, 1]).all())
        self.assertTrue((joined.previous >= 0).all())
        self.assertTrue((joined.bars[:, :, 2][joined.bars[:, :, 1] == 0] == 0).all())
