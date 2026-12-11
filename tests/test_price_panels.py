"""独立价量输入的纯离线校验，不下载历史行情。"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
import price_panels as p


class IndependentPrices(TestCase):
    days = np.array([20211201, 20211202, 20211203, 20211206])

    def setUp(self):
        self.quotes = pd.DataFrame(dict(
            ts_code=["430017.BJ", "430017.BJ"], day=[20211202, 20211206], vol=[10., 10.],
            open=[10., 5.], high=[11.5, 5.5], low=[9., 4.5], close=[11., 4.5],
            pre_close=[10., 5.], amount=[129.4321, 81.01]))

    def test_adjusted_prior_and_missing_session(self):
        data = p.encode(self.quotes, self.days)
        digest = p.fingerprint(data["codes"], data["bars"], data["amount"])
        with (TemporaryDirectory() as root,
              patch.dict(p.SCOPE, {"bj": ("BJ", 4, 1)}),
              patch.dict(p.PANEL_SHA, {"bj": digest}),
              patch.object(p, "calendar", return_value=(self.days, {"430017": 20211202})) as cal):
            np.savez(Path(root)/"bj.npz", **data)
            x = p.price_inputs(root, "bj")
            np.testing.assert_allclose(x["marks"][:, 0], [np.nan, 1.1, 1.1, .99])
            np.testing.assert_allclose(x["amount"][:, 0], [np.nan, 129.4321, np.nan, 81.01])
            for field in p.OHLC:
                self.assertTrue(np.isnan(x[field][[0, 2], 0]).all())
            cal.return_value = self.days, {"430017": 20211203}
            with self.assertRaisesRegex(ValueError, "before exchange listing"):
                p.price_inputs(root, "bj")
            data["amount"][0, 1] += 1
            np.savez(Path(root)/"bj.npz", **data)
            with self.assertRaisesRegex(ValueError, "digest"):
                p.price_inputs(root, "bj")

    def test_bad_quotes(self):
        for key, value in [("day", 20211204), ("day", 20211206), ("vol", 0.), ("amount", .00001),
                           ("open", 15.), ("low", 11.), ("pre_close", np.nan)]:
            one = self.quotes.copy()
            one.loc[0, key] = value
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                p.encode(one, self.days)

    def test_sample_calendar(self):
        data = Path(__file__).resolve().parents[1]/"data"
        dates, listings = p.calendar(data)
        self.assertEqual(len(dates), 2354)
        self.assertTrue((np.diff(dates) > 0).all())
        self.assertEqual(len(listings), 170)
        self.assertEqual(listings["430017"], 20230531)
        np.testing.assert_array_equal(dates[[0, 1441, 1442, -1]], [19980105, 20031231, 20211115, 20250815])
