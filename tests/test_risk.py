"""固定风险上界、限额与两阶段下单的合成反例。"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from risk import Budget, POLICIES, project, remaining_fraction, risk_matched, risk_matrices, risks
from settlement import reserve_buy


class BoundTests(unittest.TestCase):
    def test_exact_ordinary_covariance_and_monotone_upper_bound(self):
        rng = np.random.default_rng(761)
        daily = rng.normal(size=(252, 8))*.012
        prices = np.vstack([np.ones(8), (1+daily).cumprod(axis=0)])
        cov, bound = risk_matrices(prices, 252, (63, 252))
        self.assertTrue((bound >= 0).all())
        for _ in range(12):
            w = rng.dirichlet(np.ones(8))
            direct = [np.std(daily[-n:] @ w, ddof=1)*np.sqrt(252) for n in (63, 252)]
            np.testing.assert_allclose(risks(cov, w), direct, atol=1e-12)
            self.assertTrue((risks(bound, w) >= risks(cov, w)-1e-12).all())
            self.assertTrue((risks(bound, w) >= risks(bound, w*rng.random(8))).all())

    def test_offsets_and_single_stock(self):
        d = np.array([.01, -.02, .01, -.01])
        p = np.vstack([np.ones(2), (1+np.c_[d, -d]).cumprod(axis=0)])
        cov, upper = risk_matrices(p, 252, (2, 4))
        balanced = np.array([.5, .5])
        np.testing.assert_allclose(risks(cov, balanced), 0., atol=1e-8)
        self.assertTrue((risks(upper, balanced) > .1).all())
        one = np.array([0., 1.])
        np.testing.assert_allclose(risks(cov, one), risks(upper, one))
        with self.assertRaisesRegex(ValueError, "complete"):
            risk_matrices(p[1:], 252, (2, 4))

    def test_locked_unsold_weight_and_gross_constraint(self):
        m = np.array([np.eye(2)*.04])
        scale, ok = project(np.array([.8, 0.]), np.array([0., .2]), m, .5)
        self.assertTrue(ok)
        self.assertAlmostEqual(scale, .75)
        k, ok = project(np.array([1., 0.]), np.array([0., .3]), m, .1)
        self.assertTrue(ok)
        self.assertAlmostEqual(k, .4)
        # 原有旧仓占用预算时只发卖单，不能把想卖出的股票当成已退出。
        self.assertEqual(project(np.array([.1, 0.]), np.array([0., .4]), m, .18), (0., False))
        self.assertEqual(project(np.array([.9, 0.]), np.array([0., .4]), m, .05), (0., False))
        with self.assertRaises(ValueError):
            project(np.array([.5, 0.]), np.zeros(2), -m, .18)

    def test_second_order_counts_purchase_cost(self):
        matrices = np.array([np.eye(2)*.01])
        held = np.array([.3, .1])
        request = np.array([.1, .4])
        scale, ok = remaining_fraction(held, request, matrices, .01, .6, .18)
        self.assertTrue(ok)
        self.assertAlmostEqual(scale, (.6-.4)/(.5+.6*.005))
        self.assertEqual(remaining_fraction(held, request, matrices, .01, .3, .18), (0., False))
        with self.assertRaises(ValueError):
            remaining_fraction(held, request*2, matrices, .01, 1., .18)

    def test_signal_cannot_see_the_first_trading_day(self):
        cfg = dict(annual_trading_days=252, annual_risk_budget=.18, volatility_window=2, history_window=4)
        rule = Budget("recheck", cfg)
        prices = np.ones((5, 2))
        signal = SimpleNamespace(date=pd.Timestamp("2020-01-31"), index=4)
        args = (np.array([0., .45]), .55, np.array([.6, 0.]), np.ones(2), np.ones(2))
        with self.assertRaisesRegex(ValueError, "ending at the signal"):
            rule(signal, np.vstack([prices, [1., 2.]]), *args)
        target = rule(signal, prices, *args)
        np.testing.assert_allclose(target, [.6, 0.])
        # 旧仓实际未卖。补买只能动用剩下的风险额度，不能按原计划全额买入。
        order = reserve_buy(np.array([.4, 0.]), np.ones(2), .55, np.ones(2), 0.)
        corrected = rule.after_close(args[0], prices[-1], .55, order, 0.)
        self.assertAlmostEqual(corrected.units.sum(), .15)
        self.assertAlmostEqual(corrected.reserve, .15)
        self.assertAlmostEqual(order.units.sum(), .4)
        self.assertAlmostEqual(rule.log[0]["second_projected_weight"], .6)

    def test_equal_volatility_control_never_uses_leverage(self):
        days = pd.date_range("2026-01-05", periods=4, freq="B")
        ret = np.array([.03, -.01, .01, -.02])
        data = pd.concat([pd.DataFrame({"market": "sh", "sample": "cash", "date": days,
                                        "policy": policy, "cost_bps": 15, "return_net": ret/(i+1)})
                          for i, policy in enumerate(POLICIES)])
        result = risk_matched(data, 252)
        self.assertTrue((result.measure == "total").all())
        np.testing.assert_allclose(result.difference, 0., atol=1e-12)
        np.testing.assert_allclose(result.original_multiplier, 1./np.arange(2, len(POLICIES)+1))
        np.testing.assert_allclose(result.policy_multiplier, 1.)

    def test_truncating_history_preserves_decisions_and_two_session_ledger(self):
        from dataclasses import replace
        import history
        import research as r
        from adaptive import Forecast, peer_score
        from settlement import replay

        path = Path(__file__).resolve().parents[1]/"data"/"history.npz"
        full, adv, opening = history.load(path, "sz")

        def run(end):
            # 截断全部可用行情、开盘记录和未来退市日期，从原始输入重建信号。
            stop = full.dates.get_loc(end)+1
            sample = replace(full, dates=full.dates[:stop], marks=full.marks[:stop],
                             adjusted=full.adjusted.iloc[:stop], benchmark=full.benchmark.iloc[:stop],
                             frames={name: frame.iloc[:stop] for name, frame in full.frames.items()},
                             out=np.where(full.out <= np.datetime64(end), full.out, np.datetime64("NaT")))
            prices = {k: v for k, v in opening.items() if k <= sample.dates[-1]}
            cfg = dict(r.DEFAULT_CONFIG, backtest_start=history.FIRST, backtest_end=end)
            signals = [s for s in r.build_signals(sample, cfg, adv20=adv.iloc[:stop])
                       if s.execute_index is not None]
            forecasts = {s.index: Forecast({"peer5": peer_score(sample, s)}, {}, np.nan) for s in signals}
            spec = next(s for s in r.make_specs(cfg) if s["strategy"] == "peer_breadth")
            rule = Budget("recheck", cfg)
            daily, trades, _ = replay(sample, signals, forecasts, spec, cfg, prices, "next_open",
                                      target_rule=rule)
            return daily, trades, pd.DataFrame(rule.log)

        for prefix, extended in zip(run("2008-12-31"), run("2009-12-31"), strict=True):
            self.assertGreater(len(extended), len(prefix))
            pd.testing.assert_frame_equal(prefix, extended.iloc[:len(prefix)], rtol=1e-11, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
