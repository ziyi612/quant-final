"""运行 python code/test_xueqiu.py。只使用合成数据，核对目标、时序、限仓和交易费用。"""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import xueqiu as x


class XueqiuTest(unittest.TestCase):
    def test_allocation(self):
        self.assertEqual(x.target(pd.Series(dict.fromkeys(x.ETF, 0.))).to_dict(), {"CASH": 100})
        thin = pd.Series({**dict.fromkeys(x.ETF, .1), "600000.SH": .5})
        self.assertEqual(x.target(thin)["CASH"], 78)
        for n in (3, 28, 37, 147):
            rng = np.random.default_rng(n)
            codes = [prefix+str(k).zfill(6-len(prefix))+(".SZ" if j < 2 else ".SH")
                     for k in range(n) for j, (prefix, _) in enumerate(x.BOARDS) if j == k % 4]
            w = pd.Series(rng.random(n+2), index=codes+list(x.ETF))
            for alpha in (.001, .3, .8, 1.):
                weights = w*alpha/w.sum()
                goal = x.target(weights)
                pd.testing.assert_series_equal(goal, x.target(weights.iloc[::-1]))
                self.assertEqual(goal.sum(), 100)
                self.assertTrue((goal >= 0).all())
                equities = goal.drop(["CASH", *x.ETF], errors="ignore")
                self.assertLessEqual(len(equities), 28)
                self.assertTrue(equities.isin([1, 2]).all())

    def test_rolling_uses_month_start_capital(self):
        dates = pd.date_range("2020-01-31", periods=72, freq="ME")
        path = pd.Series(1.01**np.arange(1, 73), index=dates)
        windows = x.windows(path)
        self.assertEqual(len(windows), 37)
        self.assertEqual(windows.index[0], dates[35])
        np.testing.assert_allclose(windows, 1.01**36-1)
        with self.assertRaises(ValueError):
            x.windows(path.drop(dates[15]))

    def test_comparison_does_not_select_by_recent_return(self):
        from contextlib import redirect_stdout
        import io
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        def sources(data, compare):
            for sample in ("history", "shifted", "forward"):
                if compare or sample != "shifted":
                    yield sample, sample, None, None

        def fake(sample, rule):
            start, size = ("2026-01-31", 11) if sample == "forward" else ("2020-01-31", 72)
            dates = pd.date_range(start, periods=size, freq="ME", name="date")
            nav = np.linspace(1., 1.05 if rule == "guarded_daily" else 2., size)
            d = pd.DataFrame(dict(nav=nav, reference_nav=nav), index=dates)
            target = pd.DataFrame([dict(code=rule, date=dates[-1], percent=100)])
            return d, target, target

        with (TemporaryDirectory() as folder, patch.object(x, "sources", sources),
              patch.object(x, "execution_inputs", return_value=None),
              patch.object(x, "reference", side_effect=lambda book, plan, job, rule, inputs: (book, rule)),
              patch.object(x, "replay", fake), redirect_stdout(io.StringIO())):
            out = Path(folder)
            x.run(None, out)
            first = (out/"latest.csv").read_bytes()
            x.run(None, out, compare=True)
            self.assertEqual(first, (out/"latest.csv").read_bytes())
            self.assertEqual(pd.read_csv(out/"latest.csv").code.item(), "guarded_daily")
            rolling = pd.read_csv(out/"rolling.csv")
            self.assertEqual(len(rolling), 74)
            self.assertFalse(rolling.month_end.str.startswith("2026").any())
            self.assertEqual(len(pd.read_csv(out/"comparison.csv")), 15)

    def test_locked_slot(self):
        value = np.r_[np.full(28, .02), 0., 0., 0.]
        can = np.ones(len(value), bool)
        goal = value.copy()
        goal[0], goal[28] = 0., .02
        sell = can.copy()
        sell[0] = False
        held, cash, buys, sales, pending = x.execute(value, .44, goal, can, sell)
        self.assertTrue(pending[0])
        np.testing.assert_array_equal(held, value)
        self.assertEqual(buys+sales, 0.)
        held, cash, buys, sales, _ = x.execute(value, cash, goal, can, can)
        np.testing.assert_allclose(held, goal)
        self.assertAlmostEqual(cash, .44-.04*.0005)

    def test_lag_and_exit(self):
        dates = pd.bdate_range("2024-01-02", periods=7)
        b = SimpleNamespace(codes=np.array(["600000.SH", "600001.SH", *x.ETF]),
                            marks=np.ones((7, 4)), dates=dates,
                            out=np.full(4, np.datetime64("NaT", "D")))
        funds = SimpleNamespace(dates=dates, income=np.zeros((7, 2)), traded=np.ones((7, 2), bool))
        path = pd.DataFrame(dict(nav=1., stock=.02, gold=0., bond=0., interest=0.), index=dates[1:])
        orders = pd.DataFrame(dict(date=dates[1:5], stage=["first", "next_close"]*2))
        units = np.zeros((6, 2))
        units[:3, 0] = units[3:, 1] = .02
        status = np.ones((7, 2), int)
        status[5, 0] = 0
        daily, _, latest = x.replay(b, funds, path, orders, units, status)
        self.assertEqual(daily.bought.iloc[:2].sum(), 0.)
        self.assertAlmostEqual(daily.bought.iloc[2], .02)
        self.assertAlmostEqual(daily.trading_cost.iloc[2], .02*.0005)
        self.assertEqual(daily.blocked.iloc[4], 1)
        self.assertAlmostEqual(daily.sold.iloc[5], .02)
        self.assertEqual(daily.holdings.iloc[-1], 1)
        self.assertIn("600001.SH", latest.code.values)
        # 更换最后一日的初始化名单不会改变此前任何一笔交易。
        units[-1] = [.02, 0.]
        rerun, _, changed = x.replay(b, funds, path, orders, units, status)
        pd.testing.assert_frame_equal(daily, rerun)
        self.assertIn("600000.SH", changed.code.values)


if __name__ == "__main__":
    unittest.main()
