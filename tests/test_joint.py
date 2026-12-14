"""检验整体风险、成交后漂移和历史情景边界。"""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import funds
import gold_scenarios as gold
import joint
import joint_study as study
import net_study
import resilience_study


class JointTests(TestCase):
    def test_uniform_reduction_at_binding_constraint(self):
        rng = np.random.default_rng(109)
        base = rng.normal(0, .012, 252)
        w, limit = joint.scale(.15*base, 1.35*base, .75*base)
        self.assertAlmostEqual(w, .5, places=8)
        self.assertTrue((joint.risk(.75*base) <= limit+1e-10).all())
        self.assertTrue((joint.risk(.751*base) > limit).any())

    def test_no_added_risk_and_zero_floor(self):
        a = np.tile([-.03, .01, .01, .01], 63)
        w, _ = joint.scale(a, np.zeros(252), .5*a)
        self.assertEqual(w, 1.)
        w, _ = joint.scale(np.zeros(252), a, np.zeros(252))
        self.assertLess(w, 1e-8)
        with self.assertRaises(ValueError):
            joint.scale(a[:-1], a, a)

    def test_all_positive_quarter_has_negative_mean_loss(self):
        # 尾部损失定义为最差一组日收益的相反数，整季每天都涨时允许为负。
        returns = np.r_[np.full(48, -.03), np.full(204, .01)]
        self.assertAlmostEqual(joint.risk(returns)[1], -.01)
        scale, _ = joint.scale(returns, np.zeros(252), .5*returns)
        self.assertAlmostEqual(scale, .5, places=8)

    def test_no_later_fund_return_in_risk_forecast(self):
        price = np.ones((260, 5))
        returns = np.zeros((260, 2))
        returns[10, 1] = .02
        series = SimpleNamespace(returns=returns)
        idx = np.array([1, 3, 4])
        before = joint.trailing(price[:253], series, idx)
        returns[253:] = 500
        price[253:] = np.nan
        after = joint.trailing(price[:253], series, idx)
        np.testing.assert_array_equal(before, after)
        self.assertAlmostEqual(before[:, -1].sum(), .02)
        with self.assertRaises(ValueError):
            joint.trailing(price[:252], series, idx)

    def test_post_trade_drift_measured_separately(self):
        n = 100
        dates = pd.bdate_range("2017-01-01", periods=255)
        series = SimpleNamespace(returns=np.zeros((len(dates), 2)), dates=dates,
                                 traded=np.ones((len(dates), 2), dtype=bool))
        table = pd.DataFrame(dict(signal_date=[dates[252]], dispersion=[.012]))
        forecast = {252: SimpleNamespace(scores={"net": np.zeros(n+2)})}
        controller = joint.Budget(series, forecast, table, 1e8, 15, True)
        price = np.ones((255, n+2))
        price[:252:2, :n] = .98
        units = np.zeros(n+2)
        limits = np.full(n+2, 1.)
        signal = SimpleNamespace(index=252, date=dates[252], eligible=np.r_[np.ones(n, bool), False, False])
        target = np.r_[np.full(n, .005), 0., 0.]
        controller.append(units)
        planned = controller(signal, price[:253], units, 1., target, limits, np.ones(n+2))
        self.assertAlmostEqual(planned.sum(), 1.)
        self.assertLessEqual(controller.rows[-1]["risk_excess"], 1.e-10)
        # 人为制造超配，复核应识别成交偏差，但不能反向修改原指令。
        controller.append(units)
        realized = np.r_[np.full(n, .009), 0., 0.]
        d = pd.DataFrame({"nav": [1., 1.], "cash": [1., .1], "receivable": 0.,
                          "uninvested_income": 0.}, index=dates[-2:])
        orders = pd.DataFrame({"signal_date": [dates[252]]})
        controller.after_trading(d, orders, (realized, .1))
        controller.measure(price, d, orders)
        self.assertTrue(orders.drift_above_one_bp.iat[0])
        np.testing.assert_allclose(planned[:-2], target[:-2])

    def test_substitution_changes_only_eligible_gold_dates(self):
        series = funds.read(ROOT/"data")
        orig = series.price.copy()
        shifts = gold.read(ROOT/"data")
        self.assertEqual(len(shifts), 516)
        for year in (1973, 1980, 2010):
            s = gold.substitute(series, shifts, year)
            np.testing.assert_array_equal(orig, series.price)
            np.testing.assert_array_equal(s.price[:, 1], orig[:, 1])
            np.testing.assert_array_equal(s.price[s.dates.year < 2020], orig[s.dates.year < 2020])
            self.assertIs(s.opening, series.opening)
            self.assertIs(s.adv, series.adv)
            use = s.dates.year >= 2020
            np.testing.assert_allclose(s.returns[use, 0], (s.price[1:, 0]/s.price[:-1, 0]-1)[use[1:]],
                                       rtol=0, atol=1e-12)
        for year in (1972, 2011):
            with self.assertRaises(ValueError):
                gold.substitute(series, shifts, year)
        absent = replace(series, traded=series.traded.copy())
        absent.traded[-1, 0] = False
        with self.assertRaises(ValueError):
            gold.substitute(absent, shifts, 1973)

    def test_delayed_buys_leave_other_orders_intact(self):
        b = SimpleNamespace()
        c, = joint.delayed((b,))
        self.assertFalse(hasattr(b, "restrict_auction"))
        ok = np.array([True, False])
        self.assertFalse(c.restrict_auction(None, "buy", ok).any())
        for side in ("sell", "next_open", "next_close"):
            np.testing.assert_array_equal(c.restrict_auction(None, side, ok), ok)

    def test_all_historical_starts_required(self):
        rows = pd.DataFrame([dict(first=y, last=y+5, cost_bps=5, annualized_return_change=.01,
                                  sharpe_rf0_change=.1, max_drawdown_change=.02, worst_5pct_loss_change=0., joint=True)
                             for y in gold.STARTS])
        self.assertTrue(study.stress_checks(rows)["5"]["passed"])
        with self.assertRaises(ValueError):
            study.stress_checks(rows.assign(cost_bps=15))
        with self.assertRaises(ValueError):
            study.stress_checks(rows.iloc[1:])
        with self.assertRaises(ValueError):
            study.stress_checks(rows.assign(max_drawdown_change=-.1))
        rows.loc[:, ["annualized_return_change", "joint"]] = [-.01, False]
        self.assertFalse(study.stress_checks(rows)["5"]["passed"])

    def test_same_cash_only_evaluation_windows(self):
        for key in net_study.ORDER[1:]:
            self.assertEqual(list(resilience_study.scenarios(key, trial="joint")),
                             list(resilience_study.scenarios(key, trial="net")))
