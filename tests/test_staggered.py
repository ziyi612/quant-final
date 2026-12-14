"""分批账户资金、限额共享与重置错误检查。"""
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import staggered
from breadth_study import validate_design, REFERENCES
import global_check
import pressure_study as ps


def block(dates, nav, first=0):
    n = len(dates)
    cash = [1.]*first+[0.]*(n-first)
    buys = np.zeros(n)
    buys[first] = 1.
    d = pd.DataFrame(dict(date=dates, nav=nav, prior=np.r_[1., nav[:-1]], cash=cash, cash_before=[1.]+cash[:-1],
                          bought=buys, sold=0., trading_cost=0.))
    t = pd.DataFrame(dict(date=[dates[first]], completion=[dates[first+1]], max_participation=[.05]))
    return d, t


class StaggeredTests(TestCase):
    def test_inactive_tranche_is_cash_then_active_wealth_drifts(self):
        days = pd.bdate_range("2024-01-02", periods=5)
        a = block(days, [1., 1.25, 1.35, 1.4, 1.54])
        b = block(days[2:], [1., .8, .72])
        d, cap = staggered.combine([a, b])
        self.assertEqual(cap, .05)
        np.testing.assert_allclose(d.nav, [1., 1.125, 1.175, 1.1, 1.13])
        np.testing.assert_allclose(d.cash, [.5, .5, 0., 0., 0.])
        self.assertAlmostEqual(d.return_net.iat[-1], 1.13/1.1-1.)
        self.assertNotAlmostEqual(d.return_net.iat[-1], 0.)
        self.assertAlmostEqual(staggered.metrics(d, 0)["max_drawdown"], 1.1/1.175-1)

    def test_shared_day_and_overuse_are_rejected(self):
        days = pd.bdate_range("2024-02-01", periods=5)
        a = block(days, np.ones(5))
        b = block(days[1:], np.ones(4))
        with self.assertRaises(ValueError):
            staggered.combine([a, b])
        b = block(days[2:], np.ones(3))
        b[1]["max_participation"] = .051
        with self.assertRaises(ValueError):
            staggered.combine([a, b])

    def test_design_rejects_duplicate_scenarios_and_shallow_tests(self):
        pairs, runs, checks, markets = [], [], [], []
        for ref in REFERENCES:
            for fee in ps.h.COSTS:
                runs.append(dict(reference=ref, cost_bps=fee, phase="all"))
                for m in ps.p.MARKETS:
                    plans = list(ps.periods(m, "regular"))
                    extra = ("mid", "first", "before_end")+(("archive", "early_first") if m == "chinext" else ("fifth",))
                    for sample, start, _ in plans+[(k, "2018", "2018") for k in extra]:
                        pairs.append(dict(reference=ref, cost_bps=fee, market=m, sample=sample, start_year=int(start[:4])))
            for market in ps.p.MARKETS:
                for scene in ("ticks", "delayed", "impact", "tight"):
                    checks.append(dict(reference=ref, market=market, scenario=scene, strategy="combined",
                                       cost_bps=5))
        for market in global_check.MARKETS:
            for loose in (False, True):
                for fee in ps.h.COSTS:
                    markets.append(dict(strategy="combined", market=market, gaps=loose, cost_bps=fee, periods=60))
        frames = list(map(pd.DataFrame, [pairs, checks, runs, markets]))
        validate_design(*frames, "combined")
        wrong_fee = frames[1].copy()
        wrong_fee.loc[wrong_fee.scenario.eq("tight"), "cost_bps"] = 50
        with self.assertRaises(ValueError):
            validate_design(frames[0], wrong_fee, *frames[2:], "combined")
        for i in range(len(frames)):
            temp = [f.copy() for f in frames]
            temp[i].iloc[1] = temp[i].iloc[0]
            with self.assertRaises(ValueError):
                validate_design(*temp, "combined")
        frames[-1].loc[0, "periods"] = 59
        with self.assertRaises(ValueError):
            validate_design(*frames, "combined")
