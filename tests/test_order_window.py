from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import order_window as study
import research
from resilience_inputs import Inputs
import standing_ticks
import tick_session as ticks
import volume_check


class StandingTests(TestCase):
    def setUp(self):
        self.status = np.ones((264, 4), dtype=np.uint8)
        self.adv = np.full((264, 4), 2000, dtype=np.uint16)
        self.inputs = Inputs(self.status, self.adv, {}, pd.DataFrame())
        self.days = pd.bdate_range("2021-01-04", periods=264)
        self.history = np.ones((264, 6))
        self.hold = np.array([.03, .01, 0., 0., .1, .1])
        self.goal = np.array([.01, .02, .02, .02, 0., 0.])
        self.cash = 1.-self.hold.sum()
        self.upper = np.array([1.1]*3+[1.2, 1.1, 1.1])
        self.cfg = dict(research.DEFAULT_CONFIG, capacity_participation=.05)
        self.spec = dict(cost_bps=15, initial_capital=1.e8)
        self.fee = .0015

    def controller(self, cls, *, enabled=True, active_from=0):
        account = cls(self.inputs, SimpleNamespace(active_from=active_from), enabled)
        account.start([SimpleNamespace(index=252)])
        account.observe(252, 1.)
        account.set_goal(252, self.hold, self.cash, self.history[252], self.goal)
        returns = SimpleNamespace(returns=np.zeros((264, 2)))
        account.budget((252, np.arange(6), np.ones(4)), self.history[:253], returns)
        account.observe(253, 1.)
        account.settled(254, np.full(6, .03), np.array([.026, .025, 0., 0., 0., 0.]))
        account.observe(254, 1.)
        return account

    def ticket(self, account, i=254):
        return account.prepare(i, self.hold, self.cash, self.history[:i+1], self.spec, self.cfg, self.upper)

    def test_cumulative_limit_and_check_cash_before_sale(self):
        q = self.controller(study.Proceeds)
        q.credit_sale(254, .003)
        ticket = self.ticket(q)
        self.assertAlmostEqual(ticket.sell[0]*1.1, .004)
        self.assertLessEqual(ticket.funded.reserve, .003+1.e-12)
        bought, sold = ticket.funded.units[:4], ticket.sell[:4]
        spend, received = bought*1.003, sold*.98
        session = bought, sold, spend, received
        fill = q.settle_session(ticket, 255, self.days[255], self.fee, session)
        self.assertAlmostEqual(fill.sold, received.sum())
        self.assertAlmostEqual(fill.bought, spend.sum())
        self.assertAlmostEqual(q.remaining[0], .004-received[0])
        self.assertAlmostEqual(q.credit, .003+fill.sold*(1.-self.fee)-fill.bought*(1.+self.fee))
        with self.assertRaises(ValueError):
            q.settle_session(ticket, 255, self.days[255], self.fee, session)

    def test_zero_credit_cannot_borrow_a_sale_or_extra_time(self):
        q = self.controller(study.Proceeds)
        with self.assertRaises(ValueError):
            q.credit_sale(255, 1.)
        q.credit_sale(254, 0.)
        with self.assertRaises(ValueError):
            q.credit_sale(254, .02)
        order = self.ticket(q)
        self.assertFalse(order.funded.units.any())
        self.assertGreater(order.sell.sum(), 0.)
        zeros = tuple(np.zeros(4) for _ in range(4))
        for bad_day in (254, 258):
            with self.assertRaises(ValueError):
                q.settle_session(order, bad_day, self.days[bad_day], self.fee, zeros)
        self.assertIsNotNone(q.dealer.pending)
        q.settle_session(order, 255, self.days[255], self.fee, zeros)
        self.assertEqual(q.credit, 0.)
        for i in (255, 256, 257):
            q.observe(i, 1.)
        self.assertIsNone(self.ticket(q, 257))
        progress = q.paired(self.days)
        self.assertEqual(len(progress), 1)
        self.assertAlmostEqual(progress.pending5.iat[0], progress.pending2.iat[0])
        self.assertEqual(progress.recent5.iat[0], -1.)

    def test_reject_enlarged_or_unfunded_trade_before_booking(self):
        q = self.controller(study.Remainder)
        order = self.ticket(q)
        buy, sell = order.funded.units[:4], order.sell[:4]
        for session in ((buy, sell, buy, sell*2.), (buy*2., sell, buy, sell),
                        (buy, sell, buy*1.5, sell), (buy, sell, buy*np.nan, sell),
                        (buy, sell, 0.*buy, sell), (buy, sell, buy, 0.*sell)):
            with self.assertRaises(ArithmeticError):
                q.settle_session(order, 255, self.days[255], self.fee, session)
            self.assertIs(q.dealer.pending, order)
            self.assertFalse(q.log)

    def test_fees_reserved_at_full_impact_rate(self):
        self.history[253, :4] = 1.02
        self.spec["impact_coefficient"] = 1.
        q = self.controller(study.Remainder)
        order = self.ticket(q)
        buy, sell = order.funded.units[:4]/2., order.sell[:4]/2.
        session = buy, sell, buy, sell
        fill = q.settle_session(order, 255, self.days[255], self.fee, session)
        self.assertGreater(fill.buy_impact, 0.)
        self.assertAlmostEqual(fill.buy_impact, order.impact.rate_cap[:4]@buy)
        self.assertAlmostEqual(fill.sell_impact, order.impact.rate_cap[:4]@sell)
        self.assertLessEqual(fill.bought*(1.+self.fee)+fill.buy_impact, fill.reserved)

    def test_no_orders_before_activation_or_in_observation_mode(self):
        for account in (self.controller(study.Proceeds, active_from=259),
                        self.controller(study.Remainder, enabled=False)):
            self.assertIsNone(self.ticket(account))
            self.assertIsNone(account.dealer.pending)
            self.assertEqual(len(account.vintages), 1)

    def test_combine_quotes_without_duplicating_earlier_inputs(self):
        days = standing_ticks.DATES
        self.assertEqual(len(days), 15)
        n = len(days)
        quotes = np.zeros((n, 48, 3), np.uint32)
        quotes[:] = [102, 100, 1000]
        prior = ticks.calls.SESSIONS
        values = np.full((n, 48), 3, np.uint16)
        def make(dates):
            size = len(dates)
            table = ticks.bars.Tape(dates, np.array(["600000.SH"]), np.full(size, 101, np.int32),
                                    np.zeros(size, bool), quotes[:size], used=np.ones(size, bool))
            return ticks.average.Pricing(table, values[:size])
        with TemporaryDirectory() as directory:
            data = Path(directory)
            ticks.pack(make(prior), data/ticks.FILE)
            standing_ticks.pack(make(days), data)
            saved = standing_ticks.read(data)
            self.assertEqual(len(saved.tape.index), 15)
            observed = volume_check.totals(saved.tape)
            self.assertEqual(observed.stock_code.unique().tolist(), ["600000"])
            self.assertTrue(observed.shares.eq(48_000).all())
            np.testing.assert_array_equal(saved.values, values)
            np.testing.assert_array_equal(saved.tape.bars, quotes)
            self.assertEqual(len(ticks.read(data, standing_ticks.FILE, days).tape.index), 9)

    def test_volumes_distinguish_one_sided_records_and_discrepancies(self):
        x = pd.DataFrame(dict(volume=[100., 100., 100., 100., np.nan, 0.], shares=[100, 98, 112, 0, 1, 0]))
        report = volume_check.report(x)
        self.assertEqual(report["records"], 6)
        self.assertEqual(report["comparable"], 3)
        for k in ("day_only", "bars_only", "over_101", "over_110", "under_99"):
            self.assertEqual(report[k], 1)
        self.assertEqual(report["median_ratio"], 1.)
        for values in (x.assign(shares=-1), x.assign(shares=0), x.assign(volume=np.inf)):
            with self.assertRaises(ValueError):
                volume_check.report(values)
