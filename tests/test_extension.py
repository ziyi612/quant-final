from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import extension_inputs as inputs
import extension_study as study
import forward_assets
import snapshot_forward


class ExtensionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Path(__file__).resolve().parents[1]/"data"
        cls.past = study.load(cls.data, snapshot_forward.FILE)
        cls.extra = study.load(cls.data, inputs.FILE)
        cls.days = pd.DatetimeIndex(np.r_[cls.past["days"], cls.extra["days"]])

    def test_attribution_accounts_for_compounding_and_resets_at_cut(self):
        x = pd.DataFrame(0., index=pd.date_range("2026-01-01", periods=4), columns=study.attribution.LEGS)
        x["market"] = [.43, .10, 0., -.05]
        x["gold"] = [0., 0., -.20, .10]
        x["net"] = x.sum(axis=1)
        full, peak = study.decompose(x, 1, 4, "new")
        self.assertAlmostEqual(full["total"], 1.1*.8*1.05-1.)
        self.assertAlmostEqual(full["market"], .10-.05*1.1*.8)
        self.assertAlmostEqual(peak["gold"], -.20)
        self.assertAlmostEqual(peak["market"], 0.)
        self.assertEqual(peak["days"], 1)
        self.assertEqual(study.decompose(x, 0, 2, "prior")[1]["days"], 0)
        with self.assertRaises(ValueError):
            study.decompose(x, 2, 2, "new")
        with self.assertRaises(AssertionError):
            study.decompose(x.assign(net=0.), 0, 3, "new")

    def test_rebalance_calendar_and_incomplete_last_month(self):
        regular, mid = inputs.schedule(self.days)
        self.assertEqual((len(regular), len(mid)), (12, 11))
        self.assertEqual(regular[-1], pd.Timestamp("2026-11-30"))
        self.assertEqual(mid[-1], pd.Timestamp("2026-11-13"))
        self.assertEqual(self.days[431], pd.Timestamp("2026-09-28"))
        self.assertEqual(self.days[-1], pd.Timestamp("2026-12-10"))
        self.assertTrue(np.all(self.days.get_indexer(regular.union(mid))+2 < len(self.days)))
        with self.assertRaises(ValueError):
            inputs.schedule(self.days.delete(-2))

    def test_declared_and_observed_inputs(self):
        new = self.extra
        self.assertEqual(new["returns_e8"].shape, (49, 5412))
        self.assertEqual(new["status"].shape, (49, 5412))
        self.assertEqual(np.count_nonzero(~np.isnat(new["out"])), 6)
        self.assertEqual(np.count_nonzero(new["quoted"] & (new["status"] == 0)), 369)
        self.assertEqual(np.count_nonzero(new["returns_e8"][new["status"] == 0]), 0)
        self.assertEqual(np.count_nonzero(new["capacity"][new["status"] == 0]), 0)
        regular, mid = inputs.schedule(self.days)
        test = regular.union(mid)[-5:].to_numpy()[:, None] > new["announced"]
        np.testing.assert_array_equal(test.sum(1), [0, 8, 3338, 5154, 5157])
        changed = study.perturb(new)
        self.assertFalse(np.shares_memory(new["returns_e8"], changed["returns_e8"]))
        np.testing.assert_array_equal(new["status"], changed["status"])
        self.assertGreater(np.count_nonzero(changed["returns_e8"] != new["returns_e8"]), 200000)

    def test_publication_on_current_date_cannot_enter(self):
        frame = pd.DataFrame(dict(stock_code=["a", "a", "b"],
                                  stat_date=["2026-06-30", "2026-09-30", "2026-09-30"],
                                  pub_date=["2026-08-15", "2026-10-15", "2026-10-20"]))
        known = inputs.reported_dates(frame, pd.Index(["a", "b", "c"]))
        self.assertEqual(known[0], np.datetime64("2026-10-15"))
        self.assertTrue(np.isnat(known[-1]))
        converted = frame.assign(stat_date=pd.to_datetime(frame.stat_date))
        np.testing.assert_array_equal(inputs.reported_dates(converted, ["a", "b", "c"]), known)
        dates = pd.DatetimeIndex(["2026-10-15", "2026-10-16", "2026-10-21"])
        q = np.ones((3, 3))
        ratios = inputs.delayed_ratios(dates, known, np.array([10., 10., 10.]), np.array([2., 2., 2.]),
                                      q*15, q*8, q*10, q*5)
        np.testing.assert_array_equal(ratios, [[3., 3., 3.], [4., 3., 3.], [4., 4., 3.]])
        with self.assertRaises(ValueError):
            inputs.reported_dates(frame.iloc[:1], ["a"])
        with self.assertRaises(ValueError):
            inputs.reported_dates(pd.concat([frame, frame]), ["a"])
        with self.assertRaises(ValueError):
            inputs.reported_dates(frame.assign(pub_date="2026-09-30"), ["a"])

    def test_known_delistings_unchanged_and_future_security_ignored(self):
        symbols = pd.Index(["a", "b", "c"])
        out = np.array(["2025-12-31", "NaT", "NaT"], dtype="datetime64[D]")
        meta = pd.DataFrame(dict(ipo_date=["2001-12-04"]*3, out_date=[None, "2026-12-04", "2026-12-11"]),
                            index=symbols)
        extra, all_dates = inputs.securities(symbols, out, meta)
        self.assertTrue(np.isnat(extra[0]) and np.isnat(extra[2]))
        self.assertEqual(all_dates[0], out[0])
        self.assertEqual(all_dates[1], np.datetime64("2026-12-04"))
        self.assertTrue(np.isnat(all_dates[2]))
        bad = meta.copy()
        bad.loc["b", "out_date"] = "2026-09-01"
        with self.assertRaises(ValueError):
            inputs.securities(symbols, out, bad)

    def test_suspension_then_ex_rights_resume_and_price_rounding(self):
        price = np.array([[10.], [10.], [9.18], [9.24]])
        factor = np.array([[1.], [1.02], [1.1024], [1.1024]])
        active = np.array([[True], [False], [True], [True]])
        prior, change = inputs.observe(price, factor, active)
        self.assertEqual(change[1, 0], 0.)
        self.assertAlmostEqual(prior[2, 0], 9.07)
        self.assertAlmostEqual(change[2, 0], 9.18/9.07-1.)
        shorter = inputs.observe(price[:3], factor[:3], active[:3])
        np.testing.assert_array_equal(change[:3], shorter[1])
        with self.assertRaises(ValueError):
            inputs.observe(price, factor*0., active)

    def test_new_cash_calendar_does_not_extend_an_existing_loan(self):
        old, previous = forward_assets.read(self.data, self.days[:431], overnight=False)
        entire, full = study.instruments(self.data, self.days, self.extra)
        for key in ("price", "opening", "income", "wait", "adv", "returns", "traded"):
            np.testing.assert_array_equal(getattr(entire, key)[:431], getattr(old, key))
        self.assertEqual(previous[2], [row for row in full[2] if row[0] < 431])
        self.assertTrue(all((j >= 431 or end < 431) and j < end for j, _, end, *_ in full[2]))
        self.assertFalse(entire.income[431:].any())
        bad = {**self.extra, "rates": np.zeros_like(self.extra["rates"])}
        with self.assertRaises(ValueError):
            study.instruments(self.data, self.days, bad)

    def test_cutover_includes_first_new_return_and_previous_peak(self):
        x = pd.DataFrame(dict(nav=[1., 1.4, 1.26, 1.47], interest=0., stock=.5, cash=.5,
                              gold=0., bond=0., bought=0., sold=0., small=.25, trading_cost=0.,
                              age=[1, 2, 3, 4], alert=False, left1=0., left5=0.),
                         index=pd.bdate_range("2026-01-01", periods=4))
        row = study.period(x, 2, 4, "new")
        self.assertAlmostEqual(row["starting_wealth"], 1.4)
        self.assertAlmostEqual(row["total_return"], .05)
        self.assertAlmostEqual(row["max_drawdown"], -.1)
        self.assertAlmostEqual(row["worst_5pct_loss"], .1)
