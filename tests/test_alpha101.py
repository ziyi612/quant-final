"""检验 Alpha101 扩展模块的因子构造、筛选与权重口径。

覆盖三处容易出错的地方：
    1. 因子在构造期内不应出现未来信息（用截断行情重算应完全一致）
    2. 相关性去重不会保留同族因子
    3. 权重向量长度与因子列数一致，且各权重非负、合计为一
"""
from pathlib import Path
from unittest import TestCase
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import alpha101 as a


def _frames(periods: int = 120, codes: int = 60, seed: int = 7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=periods, freq="B")
    cols = [f"60{i:04d}.SH" for i in range(codes)]
    base = np.cumprod(1 + rng.normal(0, .01, (periods, codes)), axis=0) * 10
    close = pd.DataFrame(base, index=idx, columns=cols)
    spread = np.abs(rng.normal(0, .01, (periods, codes))) * base
    return {
        "close": close,
        "open": pd.DataFrame(base * (1 + rng.normal(0, .003, (periods, codes))), index=idx, columns=cols),
        "high": pd.DataFrame(base + spread, index=idx, columns=cols),
        "low": pd.DataFrame(base - spread, index=idx, columns=cols),
        "amount": pd.DataFrame(np.abs(rng.normal(1e5, 3e4, (periods, codes))), index=idx, columns=cols),
    }


class _Bundle:
    def __init__(self, frames):
        self.frames = {"close": frames["close"], "amount": frames["amount"],
                       "vol": frames["close"].notna()}
        self.dates = frames["close"].index
        self.codes = np.array(frames["close"].columns)
        self.adjusted = frames["close"]


class FactorTest(TestCase):
    def setUp(self):
        raw = _frames()
        self.bundle = _Bundle(raw)
        self.ohlc = {k: raw[k] for k in ("open", "high", "low")}

    def test_candidates_are_causal(self):
        """截断行情后重算，末尾若干期应与用全部数据算出的完全一致。"""
        full = a.candidate_factors(self.bundle, self.ohlc)
        keep = 90
        cut = _Bundle({k: v.iloc[:keep] for k, v in
                       {"close": self.bundle.frames["close"], "amount": self.bundle.frames["amount"]}.items()})
        cut_ohlc = {k: v.iloc[:keep] for k, v in self.ohlc.items()}
        part = a.candidate_factors(cut, cut_ohlc)
        for name in full:
            left = full[name].iloc[:keep].to_numpy()
            right = part[name].to_numpy()
            both = np.isfinite(left) & np.isfinite(right)
            self.assertTrue(both.any(), name)
            np.testing.assert_allclose(left[both], right[both], rtol=1e-10,
                                       atol=1e-10, err_msg=name)

    def test_selection_drops_redundant_factors(self):
        idx = pd.date_range("2018-01-31", periods=30, freq="ME")
        rng = np.random.default_rng(11)
        # a44 与 a16 高度同族；a23 与它们不相关，但同样具备稳定的正 IC
        common = .10 + rng.normal(0, .01, 30)
        ic = pd.DataFrame({"a44_high_volume": common,
                           "a16_high_vol_cov": common + rng.normal(0, .002, 30),
                           "a23_high_reversal": .05 + rng.normal(0, .01, 30)},
                          index=idx)
        cfg = {"development_end": "2019-12-31", "alpha_icir_min": .20, "alpha_corr_max": .50}
        table, keep, dropped = a.select_factors(ic, cfg)
        pair = {"a44_high_volume", "a16_high_vol_cov"}
        # 同族两个因子只能留一个，另一个必须被记录为相关性剔除
        self.assertEqual(len(pair & set(keep)), 1)
        kept = (pair & set(keep)).pop()
        other = (pair - {kept}).pop()
        self.assertEqual(dropped[other]["correlated_with"], kept)
        self.assertGreater(abs(dropped[other]["correlation"]), cfg["alpha_corr_max"])
        self.assertIn("a23_high_reversal", keep)
        self.assertTrue(table.set_index("factor").loc[kept, "selected"])

    def test_weights_match_factor_count(self):
        cfg = {"research_factor_weights": {"value_bp": .25, "small_size": .25,
                                           "momentum_12_1": .25, "low_volatility": .25}}
        for weight in (0.0, .167, .25, 1.0):
            w = a.alpha_weights(cfg, weight)
            self.assertEqual(len(w), len(a.BASE_FACTORS) + 1)
            self.assertTrue((w >= -1e-12).all())
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertAlmostEqual(w[-1], weight)

    def test_standardize_is_cross_sectional(self):
        raw = pd.DataFrame(np.arange(40.).reshape(4, 10),
                           index=pd.date_range("2021-01-01", periods=4, freq="ME"),
                           columns=[f"c{i}" for i in range(10)])
        cfg = {"mad_multiplier": 3.0, "mad_consistency_factor": 1.4826, "zscore_ddof": 1}
        z = a._standardize(raw, cfg)
        for row in z.to_numpy():
            self.assertAlmostEqual(float(np.nanmean(row)), 0.0, places=10)
            self.assertAlmostEqual(float(np.nanstd(row, ddof=1)), 1.0, places=10)


if __name__ == "__main__":
    import unittest
    unittest.main()
