"""核实委托发生时的集合竞价量，供 auction_study.py 使用。

https://huggingface.co/datasets/phields/a-share-l2-trades/tree/8f33c86921cffdff7b83255125709acc99908935
原两日执行涉及六个交易日，standing_ticks 另核实九个后续交易日。
逐笔成交按交易所时间戳 09:25:00 和 15:00:00
聚合，数量为股，价格与 extension_inputs 的同次竞价价格相符才可用。若首笔连续成交
形成了开盘价，但没有开盘竞价成交，开盘容量仍为零。全天成交量仅用于诊断数据质量，
不参与当日委托或撮合。数据可能有漏报，不能推断队列、可获得的份额或订单的价格影响。
离线只保留本试验所需的折算输入。不分发逐笔记录及其序号、买卖委托信息。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import closing_window as closing
import extension_inputs as source
from market_snapshot import Archive


FILE = "call_sizes.npz"
BASE = ("https://huggingface.co/datasets/phields/a-share-l2-trades/resolve/"
        "8f33c86921cffdff7b83255125709acc99908935/data/l2_trades/")
OPEN, CLOSE = 9*3600+25*60, 15*3600
SESSIONS = pd.to_datetime(["2026-10-08", "2026-10-09", "2026-11-02", "2026-11-03", "2026-12-01", "2026-12-02"])
# 日期、代码前缀、分片编号、字节数、SHA256
ARCHIVES = (
    ("2026-10-08", "00", 0, 264611328, "168c199c3f8b063220066a67599e35b0be5fdb5bd6c0ef203b0898f0aa9afdf4"),
    ("2026-10-08", "00", 1, 64546929, "c047ef2b10ccaab7435b9186d02028b9e4e07f6c1f002918fe956ada8ffba70b"),
    ("2026-10-08", "01", 0, 984881, "361f286fe90d58659e0efb4435e4d62a30dddfc3e379567b0905d5fa16213baf"),
    ("2026-10-08", "30", 0, 243704752, "2ea3cfacbf12914bc80374397884ffc2b9d382532dd67586a02459eaffc323b9"),
    ("2026-10-08", "30", 1, 968862, "017139e06e23c2dcca53e5ef73b2f09340b303c15f49ab6849305944d3d40064"),
    ("2026-10-08", "60", 0, 252917948, "0b8ed31bf3008ac9a55958bba17819f0978b54559c6a6ff6fb4cd183a416b43f"),
    ("2026-10-08", "60", 1, 120485986, "62c676e0b6a54d62d85c063e66c7e7df3aebc786a63f2e0c6dcfe3fc1dd4d53f"),
    ("2026-10-08", "68", 0, 102916340, "43965f25878d0dec0a5a2a87b12e25d7c14bbc0536ad672992ff35ce65d51487"),
    ("2026-10-09", "00", 0, 303206110, "35741c7796d0667835f4c53dcd5b295f8f3c4ef6ad7990e841632bfb4f8c134b"),
    ("2026-10-09", "00", 1, 119074749, "b8c5a5e3814f66d5c489bdcacf2b4577d52439d0b207043e1d04b37478c5c5c7"),
    ("2026-10-09", "30", 0, 291627723, "01df0545fc8fec80f7c2466c0b3148fd5cc593a01053db39369f55aedeebb956"),
    ("2026-10-09", "30", 1, 33653460, "f8401f41eb50b9f58d8528296646ccef07a34cc32de9b59642e0299b311f35f8"),
    ("2026-10-09", "60", 0, 266865655, "515d74d228c8b163d5fbd1817d6ae5ef06f14f35c2db1a9550ed81cf7b6296c9"),
    ("2026-10-09", "60", 1, 195504577, "c2dc140696dc0b8f9ca48cdefc932544ab0bd301ea85f9e1c7c31937df58d322"),
    ("2026-10-09", "68", 0, 125911839, "7a73170091881c55bdc042fc4f09ae6e749cd410f0bb417c85ed8f69ecc9bda9"),
    ("2026-11-02", "00", 0, 295473434, "e37fa82622644f0dffe61f04862e5dc33e812f7e2794ddf33344664fe11ca305"),
    ("2026-11-02", "00", 1, 136457954, "2845198cc284dd061635ba6ee4e7cd826f91850daf37f34b1c9a4d04b7e6f4c6"),
    ("2026-11-02", "30", 0, 291491902, "f1995c21935f6bcd539d2ec28d0464e34861ccbc07667e904fa6ea5e50a4bbb5"),
    ("2026-11-02", "30", 1, 59805862, "8b9da2880423c70075659004447cc28be901f7eb7acfe5f83d0210fe027e6a42"),
    ("2026-11-02", "60", 0, 290151899, "ae75649504660fdef84dcdd02842ac02011b0ad25bec2d4bead91b82a624b34b"),
    ("2026-11-02", "60", 1, 236665467, "04834a9e65051295b1d897751cbab92f532a8000bbbbbc67b25814a31c3a8ddb"),
    ("2026-11-02", "68", 0, 134176399, "9336198697b1f8fc194164a3fdf43f94a7363487ea88ceb6fb8a5ed5be549b62"),
    ("2026-11-03", "00", 0, 269073324, "3eabf1a2869ccee46c73e20f4aab32d0484608e35e7789987872d9944ed257c4"),
    ("2026-11-03", "00", 1, 118984261, "4681d8e6a2d4cc03f5c819a6d385a99af5bf514cbad88cf282e7c8ae0f833a31"),
    ("2026-11-03", "30", 0, 306187745, "7a56915f139b3341e2f24d13d2b32f060a10cae00c946b0126533a27d8ba08a7"),
    ("2026-11-03", "30", 1, 2089375, "0d08bce95aa934c7aca1b2b57e8f7ada01f0cc296e25e659f6ea91a6db32b953"),
    ("2026-11-03", "60", 0, 268154057, "4748c2520a193ceca6f07c54e0afa264a638e48dfd8a7c92cda1abaf04694b21"),
    ("2026-11-03", "60", 1, 193458825, "6b33558e35e4dafc14a5a1f330ac8f923be8eb8987d3bffda84ad17e1696aa23"),
    ("2026-11-03", "68", 0, 119714664, "2f7d4fa7d35c57a53a1e857d1229e13831cae6d6605a5f829bc8434c6d4a33aa"),
    ("2026-12-01", "00", 0, 288208498, "38c494befc62cbcc8c156fc01b8e1495178619c7eb2d51e559aee50a8c615b3e"),
    ("2026-12-01", "00", 1, 139970632, "f7392fd451afc706299ab5571a437deb7f16a530c1ec46683af7711d02e035cc"),
    ("2026-12-01", "30", 0, 283079668, "0b46ece8b9f47bd52778162819c3704455b260b860a8db49f311ec235f83c0ff"),
    ("2026-12-01", "30", 1, 33183488, "df1716996eddbf9c4a7676111eccade1cc645d63f4bf2400baffcbaea349fa03"),
    ("2026-12-01", "60", 0, 284615882, "af3a1c34cc67e39c31d33d2b008c1c228c63dd4286ce26fc506c01a253659acc"),
    ("2026-12-01", "60", 1, 181875467, "7f75ca8480fbaa6d8a840003bedb007051ade2ef711a534838ff869e91b98859"),
    ("2026-12-01", "68", 0, 123075715, "fedffd396f4bba840c1319416fcea3b0cb13fce08d9b8bf6936acd0b5aa9d344"),
    ("2026-12-02", "00", 0, 324522975, "19d0aa6d228e6e5ba993d92fbb96b1bc6283c3db5fb867a1dc7a5445b8664f99"),
    ("2026-12-02", "00", 1, 80393629, "9a66de91cf80cb1decc31a74bfc451b06f998b91bbc098ab47c084e9743278e9"),
    ("2026-12-02", "30", 0, 292163490, "5781952678b9d8f70dafac51ace5cf365f6b91bbc7d33c22b7375e78c3e6d515"),
    ("2026-12-02", "30", 1, 1488435, "732f36e533a9ddf0385cd022f21cab3d11f828935e25095d1f49c72dd8e0ca7b"),
    ("2026-12-02", "60", 0, 281348353, "94db4a73c691e027c6ab3742587664ff23f0d7985640e7aa6e4ed022baa38f6b"),
    ("2026-12-02", "60", 1, 139105078, "c13731faf83007ac2966c96ed7496a80396b1f9bb7eb0e560e6c2112a0de52e1"),
    ("2026-12-02", "68", 0, 114410004, "3c17c4f9e352484c892047f2c3b3e1dd17800266f0ea2c2e1e48ef490c012037"),
)
# 对应每次调仓的第 3 至 5 个交易日，供持续委托的独立分时核验使用。
FOLLOW_UP = (
    ("2026-10-12", "00", 0, 283835265, "d03367855c90a53e43662178ba5db6c7fe0af543211dd550f198a58d862081f6"),
    ("2026-10-12", "00", 1, 72312314, "d7b3c384c76f92a42f8c78bd7195c6a7ac4107bcc587de90e6ce1f974b26b8dd"),
    ("2026-10-12", "30", 0, 267133229, "b55b5adc7c18977c93d3017115e3b45c31c9295a989eb46832175a8325da87fe"),
    ("2026-10-12", "60", 0, 264634501, "013ea37f269122c09e2cb9cb3396eee79a9ba088a88f83edd77ff518d73301e9"),
    ("2026-10-12", "60", 1, 136086012, "baa6b034825708b0e492f8c59a373c5dfbf802d77b2a49ae9e8a5ac4ef60fbe7"),
    ("2026-10-12", "68", 0, 97593488, "d0af4fe80d4b1c40e88f779444c38666b75726fe0561536228df4ebe361ec96e"),
    ("2026-10-13", "00", 0, 285810463, "a9bb8597b2607d44057bd2f1d48ba723af76d778b4f098053e75968a16ebeab0"),
    ("2026-10-13", "00", 1, 87111109, "8f18017394b742043bcc8a97df831b63b75153adf2fbe1b3371908e132d1af85"),
    ("2026-10-13", "30", 0, 301984958, "1028d80efb2fbe3455f92c5386f310263dcaa79e0205d3835575cf9fde57333a"),
    ("2026-10-13", "30", 1, 1615243, "72b315206436d525e69c088f24dd32d186b7d4662afbd78c5b375f201638376f"),
    ("2026-10-13", "60", 0, 265706888, "4c37984b99f5735a52003e3a01614be3a6765f9d39e781179115eb2744649aba"),
    ("2026-10-13", "60", 1, 156888580, "b37b70de9aa2251fc9fe306f3e76f6b0c33f9de59f57d62dc6da03070101f4f2"),
    ("2026-10-13", "68", 0, 108111077, "3f2e6a2a224116bd097ebb9d96438639bae3853e04cefc5ae069b757183398cb"),
    ("2026-10-14", "00", 0, 266988932, "0271872fe9176302dc2cf431290586084d4d86e4d5ec1eb2c23bb8496b68694a"),
    ("2026-10-14", "00", 1, 64143324, "420647031a06613a9c41b80713796eacfc73869989e386c24859d623bd3b1700"),
    ("2026-10-14", "30", 0, 247785892, "066e82d05c0ca3e0477d280e8ada5cb62c769bdd3ace47a995977caa81d145d9"),
    ("2026-10-14", "60", 0, 248699424, "c3d48c0cec0987494531a13f1982a32a3a63d722c5923c5009a978b230236a72"),
    ("2026-10-14", "60", 1, 134968316, "7679d62db52b9d27fc5b69511ebf2c3d6ec2f0fa954185b06773b3b6e8907da4"),
    ("2026-10-14", "68", 0, 86258640, "cbf14e390e1b0c9b7d4f89c7a1e5cd903e686f980cd98e1d56706f697e273cba"),
    ("2026-11-04", "00", 0, 288175795, "621c2a85cea8eebab683ca903016f3c08b3a77da651f87c3c86f42304c51df60"),
    ("2026-11-04", "00", 1, 165310498, "c4af381ef650584875a40c8f99c8fdb1f9c7f6723d5494b962e9ebae803bf8ab"),
    ("2026-11-04", "30", 0, 313112264, "997cd61b0e2320e22c02e4f07039ece453982fa155f08b9137a3232475796581"),
    ("2026-11-04", "30", 1, 55759389, "87391989951efd65430bad19cfbe562fccb623ffa5e0a936534300c39ae60704"),
    ("2026-11-04", "60", 0, 256798074, "247597bc567ff5b0d4720764efbac262c3c16276a1292ac47e7e6a5cbdbf7ba5"),
    ("2026-11-04", "60", 1, 258696619, "66877b70e3a59ea8cec0821f6f1442dd31eafbc9044786a23222e1170464d1f2"),
    ("2026-11-04", "60", 2, 858963, "0e9cb207fda1236dc022360e18f14342bd67a91a37d5133f18f7d2fbbfb60c92"),
    ("2026-11-04", "68", 0, 148362571, "b60d4ca1c285ee9dfd05be2b774fa46fe5f25966bc4da0815435eec14930d369"),
    ("2026-11-05", "00", 0, 259308199, "a4442e75fd7c8a67867d48b28c318083c595298be3b73ba27f64bb620181f003"),
    ("2026-11-05", "00", 1, 152356613, "f503e7877955c8a17ecbfe18843399f5b4cbfca4efce9914c301e8d9ba396a97"),
    ("2026-11-05", "30", 0, 275738141, "b58519f96cd2669bb41bcce42898a0dcf33a78fa30fe86848e4e538d90f460b2"),
    ("2026-11-05", "30", 1, 52305402, "121b9ab35b74b1771a2481f0423ece0664880ca4725769814b9e8f88eba18f29"),
    ("2026-11-05", "60", 0, 267226858, "40415f4139209884594b918f527b5bd7cfcf8650bf8236fb8e5401a2edbe9148"),
    ("2026-11-05", "60", 1, 188255175, "5bc4d4ffccdd79bfea3d5b849b8f022b50a01760752da3b639c1a23d49aa37d6"),
    ("2026-11-05", "68", 0, 129982054, "3e7963df6feac7b94b55c06a4970c6ba20b8179086b56e7e73a56ae90015b115"),
    ("2026-11-06", "00", 0, 283140263, "a499f51efccfd7169d2c51697a7d1ff0e075b42ce3c4756a693c9c3cc515ed55"),
    ("2026-11-06", "00", 1, 85048893, "62c5c19ff4b57d781389becf43cfe503d91cbb9cc425d3a324236e52ba1ba32e"),
    ("2026-11-06", "30", 0, 292776992, "5d2bc9970aba4da8ee5eac7340c40c4502ea930f7103a453b6a063878714f5d4"),
    ("2026-11-06", "60", 0, 268102002, "68aca508d476fb9415d0472210e038f5c0203e066b6144b1cd18d94c4a5707bd"),
    ("2026-11-06", "60", 1, 133852090, "32f46f36931b7b6fec5808a4108e1af7d9be109a7dc18f784218c9dd716b5b7f"),
    ("2026-11-06", "68", 0, 116726632, "9b135f1fb893b891f6703d303cc80cb5ac61982487879d9ed63e0be5f2763824"),
    ("2026-12-03", "00", 0, 281429577, "b4459036d988854d6ab93d23248242eba9ce0c1b60e891abe4402a9783bb337e"),
    ("2026-12-03", "00", 1, 100544390, "292797130f3da27bfe3b31f6dc43b3ec4f51f594059593939b5939f20cb10b67"),
    ("2026-12-03", "30", 0, 270380431, "199d63e192a3c9953bffd8c121aaf85da0c311180dead064cb0d296859665ee1"),
    ("2026-12-03", "30", 1, 812085, "a058026acced535c03b213cabaa6a15a881a8ec959a5d60f5aeffcd883df9a89"),
    ("2026-12-03", "60", 0, 285094218, "7da24bf8f7e0d7406205e2eccb99684ae50af7fa3e742666c33ff62cbbd8111f"),
    ("2026-12-03", "60", 1, 91947616, "ab80623265f3ed708b51f6c6ac189a6d551bc04e6b00d91deb26cafd1a0335e2"),
    ("2026-12-03", "68", 0, 97042125, "61b016729e8e34827fff3a82b4c885a027e0f3fc132519d76a2b6dcfb3493234"),
    ("2026-12-04", "00", 0, 298921171, "c089e78192ee903f7b2e02ef46ddfac3460bb9ee5793766a785b918071cf5c0e"),
    ("2026-12-04", "00", 1, 181869439, "6407f9b1ba1b908d95eeaaa6ef4e97eb230a89d2254f2ab7e0cd049b9d6a8980"),
    ("2026-12-04", "30", 0, 290090173, "d7492e4e2b39bee8b4791d90e43b6dc5499405fb0e2fc2abc582ad572c011bc0"),
    ("2026-12-04", "30", 1, 44869902, "d34af3462e95fe681dec249ff3d8a083e3ecc6882cfa58e254b256c0b56f3a20"),
    ("2026-12-04", "60", 0, 285428187, "f4b5e0295ea2eb920e3a1d67d6fee8b72714b0f20d97c3dda48f068b4cfcfdb9"),
    ("2026-12-04", "60", 1, 185125495, "4bb05acaff18d4c1cf8fbe37a93efce68af88cc9d617c983b4a0cff699c6fb22"),
    ("2026-12-04", "68", 0, 134638801, "7a86c36972b3e6a516b7380b8e5ebd850dcfdb0a458fc950fd5edc1feb00835f"),
    ("2026-12-07", "00", 0, 304629492, "ecd330c34b0a5071cc107558db9cae8b4b637ce081b3939e80474c2ac7b59f4f"),
    ("2026-12-07", "00", 1, 100619141, "a9cd4a2777783173f2d4ba686cbbf36d186dd3831603a68efaa1536fe54ab927"),
    ("2026-12-07", "30", 0, 275968214, "694d0cd1356d2c3f3b30edd3190678bb2b75742f8d63e7bc0422c353537a8680"),
    ("2026-12-07", "30", 1, 1503886, "ab5fc3f8ebbd939b0f9eab6d514334d905dc06e54843acfd812c8f33ba5b0336"),
    ("2026-12-07", "60", 0, 270662702, "c57708957be0ecd96300853f53c2c24fe2527f014e0dbc050d89030dd165075b"),
    ("2026-12-07", "60", 1, 140788115, "ca3eec31523fc9339c4a4e56f4c70cc6f93e6f7a1f1f5fd2c61dfcaffb21c4aa"),
    ("2026-12-07", "68", 0, 111243108, "72ce0df7b1cdd48b6d1eda1407ae0ae64cbbe46fd195e45a06b3efe7e1d3378e"),
)
LATER = pd.to_datetime(sorted({x[0] for x in FOLLOW_UP}))


def blocks(path, prefix):
    """按代码对批内连续记录求和。一个代码可出现在多个批次或分片。"""
    fields = ["ticker", "time_s", "price_x10000", "volume"]
    for batch in path.iter_batches(500_000, columns=fields, use_threads=False):
        if not len(batch) or any(batch.column(k).null_count for k in fields):
            raise ValueError("Missing trade data")
        names = batch.column("ticker").dictionary_encode()
        codes = names.dictionary.to_numpy(zero_copy_only=False)
        seq = names.indices.to_numpy()
        time, price, size = (batch.column(k).to_numpy() for k in fields[1:])
        if (any(len(c) != 6 or not c.isdecimal() or not c.startswith(prefix) for c in codes)
                or (price <= 0).any() or (size <= 0).any() or (time < 0).any() or (time >= 86400).any()):
            raise ValueError("Unexpected ticker, trade time, price or size")
        edges = np.r_[0, np.flatnonzero(seq[1:] != seq[:-1])+1]
        raw = dict(stock_code=codes[seq[edges]], trades=np.diff(np.r_[edges, len(seq)]),
                   total=np.add.reduceat(size, edges),
                   outside=np.add.reduceat(np.where((time < OPEN) | (time > CLOSE), size, 0), edges))
        for key, second in (("open", OPEN), ("close", CLOSE)):
            match = time == second
            raw[key+"_size"] = np.add.reduceat(np.where(match, size, 0), edges)
            raw[key+"_low"] = np.minimum.reduceat(np.where(match, price, np.iinfo(np.int64).max), edges)
            raw[key+"_high"] = np.maximum.reduceat(np.where(match, price, 0), edges)
        yield pd.DataFrame(raw)


def grouped(chunks):
    how = {"trades": "sum", "total": "sum", "outside": "sum"}
    for key in ("open", "close"):
        how.update({key+"_low": "min", key+"_high": "max", key+"_size": "sum"})
    table = pd.concat(chunks, ignore_index=True)
    return table.groupby("stock_code", as_index=False).agg(how)


def files(cache, fetch, day):
    import pyarrow.parquet as pq
    for date, prefix, number, length, digest in ARCHIVES+FOLLOW_UP:
        if date == str(day.date()):
            key = f"trade_date={date}/code_prefix={prefix}/part-{number:05d}.parquet"
            path = Archive(BASE+key, length, digest).local(cache/"ticks"/date/prefix, fetch)
            yield prefix, pq.ParquetFile(path)


def prints(cache, fetch, sessions=SESSIONS):
    for day in sessions:
        chunks = []
        for prefix, path in files(cache, fetch, day):
            chunks.extend(blocks(path, prefix))
        tick = grouped(chunks)
        print(day.date(), "tickers", len(tick), "trades", tick.trades.sum(), flush=True)
        yield tick.assign(date=day)


def quantities(frame, key):
    """这里只读本次竞价的价格和股数，不读另一场竞价、全天成交总量或收盘后数据。"""
    if key not in ("open", "close"):
        raise ValueError("Unknown auction")
    ref, low, high, qty = (frame[key+k].to_numpy() for k in ("", "_low", "_high", "_size"))
    if ((qty < 0.).any() or np.isinf(qty).any() or (np.isfinite(qty) & (qty % 1 != 0.)).any()):
        raise ValueError("Invalid share count")
    ok = ((qty > 0.) & (low == high) & (low > 0.) & (low % 100 == 0)
          & np.isfinite(low) & np.isfinite(ref) & (np.abs(low*.0001-ref) < .001))
    return np.where(ok, low/100, 0).astype(np.uint32), np.where(ok, qty, 0).astype(np.int64)



def inputs(cache, codes, ticks, fetch=False, minute=None):
    """未提供分钟行情时仍可独立复验逐笔容量。分钟数据仅用于复核差异。"""
    keys = ["date", "stock_code"]
    cols = keys+["open", "close", "volume"]
    daily = source.read_sources(cache, "daily", fetch, [("date", "in", SESSIONS.tolist())], cols)
    raw = pd.concat(ticks, ignore_index=True)
    symbols = pd.Index([c[:6] for c in codes])
    if (not symbols.is_unique or not pd.DatetimeIndex(raw.date.unique()).sort_values().equals(SESSIONS)
            or not pd.DatetimeIndex(daily.date.unique()).sort_values().equals(SESSIONS)):
        raise ValueError("Inconsistent session calendar or code list")
    x = daily[daily.stock_code.isin(symbols)].merge(raw, on=keys, how="left", validate="1:1")
    if minute is not None:
        x = x.merge(minute[keys+["shares", "at_close"]], on=keys, how="left", validate="1:1")
    position = SESSIONS.get_indexer(x.date)*len(codes)+symbols.get_indexer(x.stock_code)
    n = len(SESSIONS)*len(codes)
    tapes = []
    for key in ("open", "close"):
        cents, size = quantities(x, key)
        x[key+"_valid"] = size
        p, v = np.zeros(n, np.uint32), np.zeros(n, np.int64)
        p[position], v[position] = cents, size
        tapes.append(closing.Table(SESSIONS, codes, p, v, v, used=np.zeros(n, bool)))
    details = []
    for day, part in x[x.volume > 0.].groupby("date"):
        row = dict(date=day, active=len(part), reported=int(part.total.notna().sum()),
                   same_day_volume=int(part.total.eq(part.volume).sum()),
                   outside_hours=int(part.outside.gt(0).sum()),
                   outside_shares=int(part.outside.sum()),
                   same_session_volume=int((part.total-part.outside).eq(part.volume).sum()))
        for kind in ("open", "close"):
            good = part[kind+"_valid"] > 0
            row[kind+"_present"] = int((part[kind+"_size"] > 0).sum())
            row[kind+"_matched"] = int(good.sum())
            row[kind+"_median_share"] = (part.loc[good, kind+"_valid"]/part.loc[good, "volume"]).median()
        if minute is not None:
            both = ((part.close_valid > 0) & (part.shares > 0.) & ((part.at_close-part.close).abs() < .001))
            selected = part[both]
            row.update(comparable=len(selected), same_minute=int(selected.close_valid.eq(selected.shares).sum()),
                       median_to_minute=(selected.close_valid/selected.shares).median())
        details.append(row)
    return tuple(tapes), pd.DataFrame(details)


def pack(tapes, dest):
    fields = {}
    for kind, tape in zip(("open", "close"), tapes, strict=True):
        if tape.used is None or not tape.used.any() or not tape.days.equals(SESSIONS):
            raise ValueError("No auction coverage")
        idx = np.flatnonzero(tape.used)
        i, j = np.divmod(idx, len(tape.codes))
        columns, c = np.unique(j, return_inverse=True)
        fields[kind+"_codes"] = tape.codes[columns]
        fields[kind+"_key"] = (i*len(columns)+c).astype(np.uint32)
        fields[kind+"_lot"] = tape.cents[idx]
        fields[kind+"_limit"] = tape.last[idx]*tape.cents[idx].astype(np.int64)
    np.savez_compressed(dest, **fields)


def read(data):
    tapes = []
    with np.load(data/FILE, allow_pickle=False) as z:
        for key in ("open", "close"):
            codes, idx, lot, limit = (z[key+"_"+k] for k in ("codes", "key", "lot", "limit"))
            if (limit.dtype != np.int64 or lot.dtype != np.uint32 or lot.shape != limit.shape
                    or (limit < 0).any() or not np.array_equal(limit == 0, lot == 0)
                    or (limit % np.maximum(lot, 1)).any()):
                raise ValueError("Invalid auction allowances")
            qty = limit//np.maximum(lot, 1)
            tapes.append(closing.Table(SESSIONS, codes, lot, qty, qty, index=idx))
    return tuple(tapes)
