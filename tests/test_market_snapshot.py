from pathlib import Path
import sys
from unittest import TestCase

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))

import hashlib
from io import BytesIO
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import market_snapshot as ms


class InputTests(TestCase):
    def test_read_financial_bytes_detects_revisions_and_damage(self):
        r = np.zeros(2, dtype=ms.RECORD)
        r["field"] = [42, 45]
        r["period"] = 202401
        r["date"] = 20240410
        r["value"] = [3., 2.]
        data = r.tobytes()
        raw = ms.HEADER.pack(b"QLPITD2\0", 2, ms.RECORD.itemsize, b"", len(r),
                             hashlib.sha256(data).digest())+data
        np.testing.assert_array_equal(ms.read_reports(raw), r)
        for broken in [raw[:12], raw[1:], raw[:-1]+b"x", raw+b"z"]:
            with self.assertRaises(ValueError):
                ms.read_reports(broken)

    def test_features_include_offset_and_no_padding_with_future(self):
        raw = BytesIO()
        with ZipFile(raw, "w") as z:
            catalog = {"format_version": 2, "byte_order": "little",
                       "fields": {"4": {"frequency": "quarterly", "name": "bps"}}}
            z.writestr("cn_data/financial/fields.json", json.dumps(catalog))
            z.writestr("cn_data/calendars/day.txt", "2024-01-01\n2024-01-02\n2024-01-03\n")
            z.writestr("cn_data/features/600000.SH/close.day.bin", np.array([1., 7., 8.], dtype="<f4").tobytes())
            z.writestr("cn_data/features/600000.SH/vol.day.bin", np.array([.5, 7.], dtype="<f4").tobytes())
        with ZipFile(raw) as z:
            self.assertEqual(len(ms.calendar(z)), 3)
            self.assertEqual(ms.lookup(z, "bps"), 4)
            np.testing.assert_array_equal(ms.column(z, "600000.SH", "close", 3), [np.nan, 7., 8.])
            for field, size in [("close", 2), ("vol", 3)]:
                with self.assertRaises(ValueError):
                    ms.column(z, "600000.SH", field, size)
        for code in ("600001", "../600000.SH", "ABCDEF.SZ", "600000.BJ"):
            with self.assertRaises(ValueError):
                ms.symbol(code)
        self.assertEqual(ms.symbol("000001.SZ"), "sz.000001")

    def test_fetch_explicit_and_pinned(self):
        url = "https://example.invalid/archive.bin"
        raw = b"known"
        meta = ms.Archive(url, len(raw), hashlib.sha256(raw).hexdigest())
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with patch("market_snapshot.urllib.request.urlopen") as openurl:
                with self.assertRaises(FileNotFoundError):
                    meta.local(folder, False)
                openurl.assert_not_called()
                for bad in (b"other", b"k", raw+b"."):
                    openurl.return_value = BytesIO(bad)
                    with self.assertRaises(ValueError):
                        meta.local(folder, True)
                    self.assertEqual(list(folder.iterdir()), [])
                openurl.return_value = BytesIO(raw)
                target = meta.local(folder, True)
                self.assertEqual(target.read_bytes(), raw)
                openurl.reset_mock()
                self.assertEqual(meta.local(folder, False), target)
                target.write_bytes(b"other")
                with self.assertRaises(ValueError):
                    meta.local(folder, True)
                self.assertEqual(target.read_bytes(), b"other")
                openurl.assert_not_called()

    def test_pinned_files_have_independent_checksums(self):
        self.assertNotEqual(ms.BARS.digest, ms.CAPITAL.digest)
        for item in (ms.BARS, ms.CAPITAL):
            self.assertGreater(item.length, 0)
            self.assertEqual(len(bytes.fromhex(item.digest)), 32)
            self.assertTrue(item.url.startswith("https://"))
