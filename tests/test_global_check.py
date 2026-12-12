"""独立市场择时输入的合成检验，不依赖真实行情或历史收益结果。"""
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import global_check as gc


class GlobalCheckTests(TestCase):
    def test_trade_history_and_liquidity(self):
        p = np.ones((253, 35))
        a = np.tile(np.arange(1., 36.), (252, 1))
        p[0, 31] = np.nan
        a[-1, 32] = np.nan
        a[:13, 33] = a[:12, 34] = np.nan
        # 只在宽松口径保留第 34 列。先筛历史，再按各自股票池取成交额分位数。
        np.testing.assert_array_equal(gc.past(p, a, False)[0], np.arange(6, 31))
        np.testing.assert_array_equal(gc.past(p, a, True)[0], np.r_[7:31, 34])
        self.assertIsNone(gc.past(p[:, :30], a[:, :30], False)[1])

    def test_breadth_and_volatility(self):
        # 5 只涨、15 只跌、5 只平。确认票为 30%，严格上涨比例为 20%。
        slopes = np.repeat([.001, -.001, 0.], [5, 15, 5])
        p = np.exp(np.arange(253)[:, None]*slopes)
        a = np.ones((252, 25))
        _, values = gc.past(p, a, False)
        np.testing.assert_allclose(values, [.2*.8+.8*.45, .2, .2, .2, 0., 0.], atol=1e-14)
        # 只有最后一天波动，组合的平均对数涨幅为 0.01。
        p[:] = 1.
        p[-1, :5] = np.exp(.05)
        _, values = gc.past(p, a, False)
        np.testing.assert_allclose(values[-2:], [.01*np.sqrt(n-1)/n for n in (21, 63)])

    def test_month_end_and_no_lookahead(self):
        dates = pd.bdate_range("2023-01-02", "2024-03-29")
        p = np.ones((len(dates), 30))
        x = dict(dates=dates, codes=np.arange(30), marks=p, amount=p.copy())
        first = next(gc.rows(x, "india"))
        self.assertEqual(first[2:5], tuple(pd.to_datetime(["2023-12-29", "2024-01-01", "2024-02-01"])))
        future = dates > first[2]
        p[future] = np.nan
        x["amount"][future] = 0.
        stop = gc.COLUMNS.index("ret")
        self.assertEqual(first[:stop], next(gc.rows(x, "india"))[:stop])
        with self.assertRaises(ValueError):
            list(gc.rows(dict(x, dates=dates[::-1]), "india"))

    def test_failed_entry_and_blocked_exit(self):
        # 第一只赚 50%，第二只未成交，第三、四只无法卖出，末次估值分别翻倍和持平。
        p = np.array([[2., np.nan, 2., 4.], [2., 3., 4., 4.], [3., 10., np.nan, np.nan]])
        np.testing.assert_allclose(gc.outcome(p, p), [(0.5+1)/4, (0.5-2)/4, 2/4])
