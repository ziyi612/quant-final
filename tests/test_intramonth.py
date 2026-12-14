"""月中触发、两套成交界面与海外时序的独立小算例。"""
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import extra_mid
import half_month
import intramonth as im


class AdditionalTrades(TestCase):
    def test_trigger_uses_inclusive_boundary_and_previous_month_end(self):
        dates = pd.bdate_range("2017-01-02", periods=100)

        def signal(i):
            return SimpleNamespace(index=i, date=dates[i], execute_index=i+1)

        regular = [signal(i) for i in (0, 20, 40)]
        mid = [signal(i) for i in (10, 30, 50)]
        by = dict(zip([s.date for s in regular+mid], [.4, .8, .5, .65, .55, .74999], strict=True))
        up = im.routine(regular, mid, by, 1)
        down = im.routine(regular, mid, by, -1)
        self.assertEqual([s.index for s in up], [0, 10, 20, 40])
        self.assertEqual([s.index for s in down], [0, 20, 30, 40])
        fully = im.routine(regular, mid, by)
        self.assertEqual([s.index for s in fully], [0, 10, 20, 30, 40])
        by[mid[-1].date] = .25
        self.assertEqual(im.routine(regular, mid, by)[:-1], fully)
        with self.assertRaises(ValueError):
            im.routine(regular, [signal(1), *mid[1:]], by)

    def test_monthly_mark_when_no_rebalance(self):
        whole = pd.DataFrame({"ret": [.1, .1, .1], "ret_zero": [.03, .03, .03]})
        left = pd.DataFrame({"ret": [.2]*3, "ret_zero": [.05]*3, "ordered": [.5]*3})
        right = pd.DataFrame({"ret": [-.1]*3, "ret_zero": [-.1]*3, "ordered": [.75, .65, .75],
                              "can_trade": [True, True, False]})
        with self.assertRaises(ValueError):
            im.probe_returns(whole, left, right, "ordered_trigger", 50)
        normal, severe, count = im.probe_returns(whole, left, right, "ordered_trigger", 5)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(normal, [(1+.5*.199)*(1-.75*.101)-1, .0495, .0495])
        np.testing.assert_allclose(severe, [(1+.5*.049)*(1-.75*.101)-1, .0145, .0145])
        self.assertEqual(im.probe_returns(whole, left, right, "ordered_monthly", 5)[2], 0)

    def test_earlier_signals(self):
        days = pd.bdate_range("2015-01-01", "2025-12-31")
        ix = extra_mid.months(days)
        self.assertEqual(len(ix), 23)
        self.assertTrue((days[ix].day <= 15).all())
        self.assertTrue((days[ix+1].day > 15).all())
        self.assertEqual(days[ix[0]], pd.Timestamp("2016-02-15"))
        with self.assertRaises(ValueError):
            extra_mid.months(days[::-1])

    def test_preserve_unavailable_months(self):
        frame = half_month.read(ROOT/"data", complete=True)
        self.assertEqual(frame.shape[0], 2*1495)
        self.assertTrue(frame[~frame.mid].can_trade.all())
        self.assertEqual((~frame.can_trade).sum(), 1)
        self.assertTrue((frame.exit < pd.Timestamp("2026-01-01")).all())
        self.assertTrue(np.array_equal(frame.exit.iloc[::2], frame.entry.iloc[1::2]))
        costless = half_month.carry((.05, -.5, .4), (.08, -.2, .2))
        self.assertAlmostEqual((1+costless[0][0])*(1+costless[1][0]), 1.08)
        self.assertAlmostEqual((1+costless[0][1])*(1+costless[1][1]), .8)

    def test_severe_account_has_complete_fields_and_correct_capital(self):
        dates = pd.to_datetime(["2023-02-28", "2023-03-01"])
        d = pd.DataFrame(dict(date=dates, nav=[1.01, .9999], prior=[1., 1.01], cash_before=1.,
                              cash=.6, holdings=40, trading_cost=.001, return_net=[.01, -.01]))
        t = pd.DataFrame(dict(turnover=[.3], max_participation=[.025]))
        standard = im.ps.st.account(d, t, False)
        cfg = dict(im.ps.r.DEFAULT_CONFIG, initial_capital_rmb=300_000_000)
        tight = im.ps.st.account(d, t, False, cfg=cfg)
        self.assertEqual(set(standard), set(tight))
        self.assertEqual(tight["positive_month_share"], .5)
        self.assertEqual(tight["starting_assets_rmb"], 300_000_000)
        self.assertEqual(tight["trading_cost_rmb"], 600_000)
        self.assertEqual(tight["after_product_fees"], standard["after_product_fees"])
