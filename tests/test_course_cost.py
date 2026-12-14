"""课程默认入口的固定交易费和实际成交额核账。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import history
import research
import trading_cost


class CourseCost(TestCase):
    def test_all_default_specs_use_the_same_five_basis_points(self):
        settings = research.load_config(None, None, None)
        self.assertEqual(trading_cost.RATE, .0005)
        self.assertEqual(history.COSTS, (5,))
        self.assertEqual(settings["one_way_cost_bps"], 5)
        models = research.make_specs(settings)
        self.assertEqual({s["cost_bps"] for s in models}, {5})
        self.assertFalse(any("_cost" in s["strategy"] for s in models))

    def test_alternative_costs_are_rejected_before_simulation(self):
        with TemporaryDirectory() as directory:
            file = Path(directory)/"config.json"
            for overrides in ({"one_way_cost_bps": 0}, {"one_way_cost_bps": 15},
                              {"cost_scenarios_bps": [5, 50]}):
                file.write_text(json.dumps(overrides), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "fixed"):
                    research.load_config(file, None, None)
                with self.assertRaisesRegex(ValueError, "fixed"):
                    research.make_specs(dict(research.DEFAULT_CONFIG, **overrides))

    def test_actual_sale_and_purchase_are_both_charged_once(self):
        units, cash, bought, sold, cost = research.rebalance(
            np.array([1., 0.]), 100_000., np.full(2, 100_000.), np.array([1]),
            np.ones(2, bool), np.ones(2, bool), trading_cost.RATE, np.array([.5]))
        np.testing.assert_allclose(units, [0., 1.])
        self.assertEqual(sold.sum(), 100_000.)
        self.assertEqual(bought.sum(), 100_000.)
        self.assertAlmostEqual(cost, 100.)
        self.assertAlmostEqual(cash, 99_900.)

    def test_no_commission_on_unfilled_orders(self):
        for ceiling, expected in [(0., 0.), (20_000., 20.)]:
            _, _, buys, sells, cost = research.rebalance(
                np.array([1., 0.]), 100_000., np.full(2, 100_000.), np.array([1]),
                np.ones(2, bool), np.ones(2, bool), trading_cost.RATE, np.array([.5]),
                np.full(2, ceiling))
            self.assertAlmostEqual(buys.sum(), ceiling)
            self.assertAlmostEqual(sells.sum(), ceiling)
            self.assertAlmostEqual(cost, expected)
