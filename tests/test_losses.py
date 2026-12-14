from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))


from types import SimpleNamespace

import balanced_study as study
import joint
import losses


class LossBudgetTests(TestCase):
    def setUp(self):
        self.reference = np.tile([-.02, .02], 126)
        self.proposal = np.zeros(252)
        self.proposal[-1] = -.03
        self.base = np.zeros(252)

    def test_loss_averages_and_positive_returns(self):
        actual = losses.curve(self.reference)
        self.assertEqual(len(actual), 319)
        np.testing.assert_allclose(actual[:4], joint.risk(self.reference))
        self.assertAlmostEqual(actual[4], .02)
        self.assertAlmostEqual(actual[-1], .01)
        self.assertAlmostEqual(actual[4+62], 31*.02/63)
        self.assertFalse(losses.curve(np.ones(252)*.01)[4:].any())
        with self.assertRaises(ValueError):
            losses.curve(self.reference[:-1])

    def test_single_bad_day_hidden_by_average(self):
        at_four, _, _ = losses.contract(self.base, self.proposal, joint.risk(self.reference), four=True)
        scale, _, report = losses.contract(self.base, self.proposal, losses.curve(self.reference))
        self.assertEqual(at_four, 1.)
        self.assertAlmostEqual(scale, 2/3., places=8)
        self.assertAlmostEqual(report["excess_before"], .01)
        self.assertLessEqual(report["excess_after"], 1.e-10)

    def test_locked_inventory_has_priority(self):
        fixed = self.proposal
        scale, cap, detail = losses.contract(fixed, 2*fixed, losses.curve(self.reference))
        self.assertLess(scale, 1.e-9)
        self.assertAlmostEqual(detail["locked_above_reference"], .01)
        self.assertTrue((cap >= joint.risk(fixed)).all())
        scale, _, _ = losses.contract(fixed, .8*fixed, losses.curve(self.reference))
        self.assertEqual(scale, 1.)

    def test_convexity_and_largest_feasible_point(self):
        rng = np.random.default_rng(888)
        for _ in range(12):
            a, b, c = rng.normal(size=(3, 252))
            a, b, c = a*.005, b*.04, c*.015
            v, w = losses.curve(a), losses.curve(b)
            self.assertLessEqual((losses.curve(a*.35+b*.65)-v*.35-w*.65).max(), 1.e-12)
            cap = losses.curve(c)
            scale, _, _ = losses.contract(a, b, cap)
            self.assertTrue(0. < scale < 1.)
            self.assertLessEqual((losses.curve(a+scale*(b-a))-np.maximum(v, cap)).max(), 1.e-10)
            self.assertGreater((losses.curve(a+(scale+1.e-6)*(b-a))-np.maximum(v, cap)).max(), 0.)

    def test_pairing_is_chronological_and_future_limit_cannot_change_today(self):
        result = []
        for multiplier in (0., 10.):
            book = losses.Benchmark()
            book.record(280, pd.Timestamp("2010-02-01"), self.reference)
            book.record(300, pd.Timestamp("2010-03-01"), self.reference*multiplier)
            with self.assertRaises(ValueError):
                book.take(300, pd.Timestamp("2010-03-01"))
            result.append(book.take(280, pd.Timestamp("2010-02-01")))
            with self.assertRaises(ArithmeticError):
                book.complete()
            with self.assertRaises(ValueError):
                book.record(310, pd.Timestamp("2010-04-01"), self.proposal)
            book.take(300, pd.Timestamp("2010-03-01"))
            book.complete()
            with self.assertRaises(ValueError):
                book.take(300, pd.Timestamp("2010-03-01"))
        np.testing.assert_array_equal(*result)

    def test_order_tightening_and_unmodified_control(self):
        idx = np.arange(3)
        cap, upper = np.ones(3), np.ones(3)
        bound = np.ones(4)*.05
        state = SimpleNamespace(index=260, date=pd.Timestamp("2010-01-05"))
        target = np.array([.5, .1, 0.])

        def controller(path):
            x = np.column_stack([2*path, self.base, self.base])
            return SimpleNamespace(units=[], tickets={1: (state.index, idx, bound)}, rows=[{}],
                                   pending=(x, x, idx, bound, cap, np.zeros(3), 1.))

        book = losses.Benchmark()
        original = controller(self.reference)
        self.assertIs(book.apply(original, state, target, cap, upper, record=True), target)
        self.assertEqual(original.rows, [{}])
        other = controller(self.proposal)
        new = book.apply(other, state, target, cap, upper, record=False)
        book.complete()
        np.testing.assert_allclose(new, target*2/3.)
        np.testing.assert_array_equal(target, [.5, .1, 0.])
        np.testing.assert_array_equal(other.tickets[1][2], other.pending[3])
        self.assertTrue((other.pending[3] <= bound).all())

    def test_input_calendar_and_full_diagnostics(self):
        self.assertIn("jitter", study.calendars("losses"))
        controls = {"selection_only", "four_limits", "no_substitution"}
        jobs = list(study.jobs("regular", rule="losses"))
        self.assertEqual(sum(j[0] in controls for j in jobs), 6)
        self.assertTrue(all(pd.Timestamp(j[2]).year <= 2025 for j in jobs))
        for bad in (np.zeros(4), np.ones(319)*np.nan):
            with self.assertRaises(ValueError):
                losses.contract(self.base, self.proposal, bad)
