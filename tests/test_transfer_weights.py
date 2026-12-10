"""跨市场年度决策的时点、投票及真实成交前的权重合并。"""
import sys
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import transfer_weights as w
from adaptive import Forecast


def example():
    rows = []
    for m, y, k in product(w.p.MARKETS, range(2017, 2020), w.FIXED):
        # 沪市支持原趋势，其余两组支持新趋势。所有市场对新广度持反对意见。
        side = -1 if m == "sh" else 1
        gain = .01*side*(k in ("both", "trend_only"))-.02*(k in ("both", "breadth_only"))
        rows.append(dict(market=m, year=y, arm=k, cost_bps=15, end=pd.Timestamp(y, 12, 30), log_return=gain))
    return pd.DataFrame(rows)


class TransferWeightsTests(unittest.TestCase):
    def test_changes_split_interaction_and_ignore_common_market_return(self):
        x = np.array([[.04, .09, .12, .19], [.09, .07, .12, .04]])
        actual = w.contrasts(x)
        np.testing.assert_allclose(actual, [[.06, .09], [-.05, 0.]], atol=1e-12)
        np.testing.assert_allclose(w.contrasts(x+np.array([[.3], [-.2]])), actual, atol=1e-12)
        with self.assertRaises(ValueError):
            w.contrasts(x[:, :3])

    def test_shrinkage_averages_every_start_date_and_rewards_recent_evidence(self):
        votes = np.array([[-1., 1.], [1., -1.], [1., -1.]])
        expected = np.array([(2/3+3/4+3/5)/3, (1/3+1/4+2/5)/3])
        np.testing.assert_allclose(w.support(votes), expected)
        np.testing.assert_allclose(w.support(np.zeros((9, 2))), [.5, .5])
        self.assertLess(w.support(votes[::-1])[0], expected[0])
        for bad in (np.empty((0, 2)), votes*2, votes[:, :1]):
            with self.assertRaises(ValueError):
                w.support(bad)

    def test_exclusion_survives_dropping_or_poisoning_future_and_target(self):
        data = example()
        held = (data.market == "sh") | (data.year >= 2018)
        poison = data.copy()
        poison.loc[held, "log_return"] = np.nan
        for frame in (data, poison, data[~held], data.sample(frac=1., random_state=7)):
            weights = w.decide(frame, "sh", 15, 2018, "cross")
            np.testing.assert_allclose(weights, [2/3, 1/3])
        np.testing.assert_allclose(w.decide(data, "sh", 15, 2018, "own"), [1/3, 1/3])
        np.testing.assert_allclose(w.decide(data, "sz", 15, 2018, "cross"), [.5, 1/3])
        np.testing.assert_allclose(w.decide(data.iloc[:0], "sz", 15, 2018, "half"), [.5, .5])

    def test_incomplete_calendar_late_label_and_wrong_fee_fail(self):
        data = example()
        late = data.copy()
        late.loc[late.year == 2017, "end"] = pd.Timestamp("2018-01-02")
        for block in (late, data.iloc[1:], pd.concat([data, data.iloc[:1]])):
            with self.assertRaises(ValueError):
                w.decide(block, "sh", 15, 2018, "own")
        with self.assertRaises(ValueError):
            w.decide(data, "sh", 50, 2018, "cross")

    def test_january_uses_new_year_and_monthly_breadth_uses_only_current_prices(self):
        dates = pd.bdate_range(end="2018-01-01", periods=254)
        marks = np.ones((len(dates), 3))
        marks[252] = [1., .9, .8]
        b = SimpleNamespace(dates=dates, marks=marks)
        s = SimpleNamespace(index=252, execute_index=253, date=dates[252], eligible=np.ones(3, bool))
        raw = {"peer5": np.array([1., 0., -1.]), "confirmed": np.array([-1., 1., 0.])}
        forecasts = {252: Forecast(raw, {}, np.nan)}
        weights = {2017: (0., 0.), 2018: (.25, .75)}
        for future in (1000., 0.):
            marks[253] = future
            scores, targets = w.mix(b, [s], forecasts, {252: 1.}, weights)
            np.testing.assert_allclose(scores[252].scores["mixed"], [.5, .25, -.75])
            self.assertAlmostEqual(targets[252], .875)
        with self.assertRaises(ValueError):
            w.mix(b, [s], forecasts, {252: 1.}, {2017: (0., 0.)})

    def test_winner_ranking_uses_priors_only(self):
        rows = []
        for year, arm in product(w.TRAIN, w.FIXED):
            rows.append(dict(year=year, market="sh", cost_bps=15, arm=arm,
                             log_return=(1. if year == 2017 else -2.)*w.FIXED.index(arm)))
        x = w.winners(pd.DataFrame(rows))
        self.assertEqual(x.year.tolist(), list(range(2018, 2026)))
        self.assertEqual(x.past_leader.iat[0], "both")
        self.assertEqual(x.next_rank.iat[0], 4)
        self.assertEqual(x.past_leader.iat[1], w.p.CANDIDATE)
        self.assertEqual(x.next_rank.iat[1], 1)


if __name__ == "__main__":
    unittest.main()
