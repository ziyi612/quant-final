"""逐段剔除策略的独立时间推演。"""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))

import followup as f
import persistence as p
import persistence_forward as forward


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.signals, cls.prices = forward.prepare(ROOT/"data", "chinext")

    def test_no_repricing_or_reordering_when_next_year_is_appended(self):
        base, _, old_quotes = p.growth_panel(ROOT/"data")
        live = self.panel
        self.assertEqual(len(live.dates)-len(base.dates), 97)
        self.assertEqual(len(self.prices)-len(old_quotes), 6)
        np.testing.assert_array_equal(base.codes, live.codes)
        np.testing.assert_array_equal(base.dates, live.dates[:len(base.dates)])
        np.testing.assert_array_equal(base.marks, live.marks[:len(base.dates)])
        for key, values in old_quotes.items():
            for old, new in zip(values, self.prices[key]):
                np.testing.assert_array_equal(old, new)

    def test_missing_terminal_and_last_session_are_distinct(self):
        b = self.panel
        use = (b.out >= np.datetime64("2026-01-01"))
        self.assertEqual(dict(zip(b.codes[use], b.out[use].astype(str))), forward.EXITS)
        short = b.ipo == np.datetime64(f.CLUSTER)
        self.assertEqual(short.sum(), 6)
        self.assertTrue(np.isnat(b.out[short]).all())
        self.assertEqual(b.dates[-1], pd.Timestamp(f.END))

    def test_first_purchase_uses_december_information_only(self):
        recent = [s for s in self.signals if s.date >= pd.Timestamp("2025-12-31")]
        self.assertEqual(len(recent), 6)
        s, b = recent[0], self.panel
        self.assertEqual(s.date, pd.Timestamp("2025-12-31"))
        self.assertEqual(b.dates[s.execute_index], pd.Timestamp("2026-01-05"))
        inputs, budgets = forward.portfolio_inputs(b, recent, self.prices, 0)
        d, t = forward.account(inputs, budgets, "both", 15, "cash")
        self.assertEqual(t.completion.iat[-1], pd.Timestamp("2026-06-02"))
        self.assertEqual(d.cash_before.iat[0], 1.)
        self.assertEqual(len(d), 97)
        self.assertLessEqual(t.max_participation.max(), .05+1e-12)
        altered = b.marks.copy()
        altered[s.execute_index:] *= 2.
        second = replace(b, marks=altered)
        new, changed = forward.portfolio_inputs(second, [s], self.prices, 0)
        self.assertEqual(budgets[s.index], changed[s.index])
        for k in ("confirmed", "peer5"):
            np.testing.assert_array_equal(inputs[0][2][s.index].scores[k], new[0][2][s.index].scores[k])

    def test_sensitive_history_is_excluded_before_both_signals(self):
        b = self.panel
        recent = self.signals[-6:]
        masked, _ = forward.portfolio_inputs(b, recent, self.prices, 6)
        group = b.ipo == np.datetime64(f.CLUSTER)
        for s in masked[0][1]:
            self.assertFalse(s.eligible[group].any())
            self.assertTrue(np.isnan(s.z[group]).all())
            for model in ("peer5", "confirmed"):
                self.assertTrue((masked[0][2][s.index].scores[model][group] == 0).all())
        with self.assertRaisesRegex(ValueError, "short-history count"):
            forward.portfolio_inputs(b, recent, self.prices, 19)


    def test_ledger_disallows_a_wrong_cash_book_or_calendar(self):
        from types import SimpleNamespace
        from capacity import summarize
        recent = self.signals[-6:]
        inputs, budgets = forward.portfolio_inputs(self.panel, recent, self.prices, 0)
        d, t = forward.account(inputs, budgets, "both", 15, "cash")
        stats = summarize(d, t, p.r.DEFAULT_CONFIG, "recent")
        net = (1+stats["total_return"])*(1-.009/252)**len(d)-1
        summary = SimpleNamespace(**stats, after_product_fees=net, origin="cash", cost_bps=15)
        forward.reconcile(d, t, summary)
        broken = d.copy()
        broken.loc[4, "cash"] += .01
        with self.assertRaises((ValueError, AssertionError, ArithmeticError)):
            forward.reconcile(broken, t, summary)
        altered = t.copy()
        altered.loc[2, "signal_date"] = t.date.iat[2]
        with self.assertRaisesRegex(ValueError, "calendar"):
            forward.reconcile(d, altered, summary)
        summary.max_drawdown = 0.
        with self.assertRaises(AssertionError):
            forward.reconcile(d, t, summary)


if __name__ == "__main__":
    unittest.main()
