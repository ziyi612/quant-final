"""按交易所时段从一分钟原档重建五分钟，汇总成交股数，不借用整日成交量。

版本与 extension_inputs 相同。09:30 标签、14:58 及之后的记录不计入可交易量。
最后一段仅含 14:56、14:57 两根。源文件时间标的是分钟结束时点，和逐笔按秒
划分的左闭右开区间可能有边缘差异。计算成交均价用区间总金额除以总股数，无效时
按不利价结算。所有时段的股数之和只供独立事后核查。
原档部分早期证券缺失，调取 market_snapshot 的 a-share-raw-v0.tar 补全缺失的
盘前参考价和风险标志。使用 CACHE 或其上级目录中已有的原档，缺失时 --fetch 下载至 CACHE。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bar_average
import bar_inputs
import extension_inputs as source
from market_snapshot import Archive
from market_data import CODE_CHANGES
import snapshot_forward


CAPACITY = "minute_capacity.npz"
PRICES = "minute_prices.npz"
ARCHIVES = {
    "202201": (423079673, "74883a5c93e7838cef98eee24ec6d6c7cc2f03d7414a3a52d091e4de0d97e058"),
    "202202": (333402215, "6228fdb697a9cafcb02d6c231a274d1b06add4a115b95defb594892c747c90ff"),
    "202203": (486155154, "86af2c3a840a97e0fc9de3065b046554e3619e75d272d416ebdec23e8a0c3e35"),
    "202204": (413629879, "b6fee00137977e4a29dfd07873453d0fdceed214b9b9bb7236f6ed08988ec23c"),
    "202205": (391270076, "83425ef87c047f3880783251fea04269994202020ed2f54b3153ed4f8df9b3e6"),
    "202206": (465097452, "df963281e056ac58681d3140af2ccd6c7dbb71873d0c0ffe6980247082c5e13f"),
    "202207": (440693084, "6adcf2645a62a845b26d4782865c131f28219a4ad4b76bb8019b276a4b842987"),
    "202208": (488727896, "2a2938e520c3f7f9115801bb912724ed9d2d8baec4e7efe92528f669974b9009"),
    "202209": (443710935, "f459d5864498ce3de8882088b3c00a6f37cab9ead3360e13421000f5254123bc"),
    "202210": (363806988, "f2bb36291c158bce2f1a0469ac445963e4931662daaf0e845dbe3e42046b551b"),
    "202211": (500677486, "bced7aa43642501280dcb7e75bd95d11a1f7bc6481a47ddcff8a0ee3d971ab07"),
    "202212": (477935615, "2c29fc18f60a1a09221ca3d4db53f8e22a7d2cf342e4a8b7094b3498ff3086bb"),
    "202301": (348642352, "1755b2fc689235e65c3003e6c50f416d1a8fbd87258eb4f5389deddcf6103418"),
    "202302": (455650598, "adeeffc680f4bf7ac4cdc12ff76dd634e0e7e19f74c0f11b5b33f0314c8ce8d9"),
    "202303": (509380440, "63b2f4ffccb69ce34a23ae6396616301485367b78301cdce7babd02f413e23f0"),
    "202304": (450163731, "bd2eeaf90ccb1443635fd988fa268bd987527f786de0aa564059c70c229155ec"),
    "202305": (461668649, "f95dca241918d676739ee69f5c602fcf5916126d58bfecf7fd8560ff7f162479"),
    "202306": (440704315, "6a72beffe38cf52fa48ef583235f176d3de5582304f20f81b2a1ae50f1d3b916"),
    "202307": (484242085, "ecb410d756b5477c6d63a9d47fb9130b4f35556a7ef8aa2dfe36e4694132609e"),
    "202308": (517725579, "600492a015035c8487c62665d9b73462d30e2fb3acb1fd8ccaf4663d5a6a3e35"),
    "202309": (438067181, "0736d3eac3e382d4f354046d4c805edf54943e4e9f362da5290ac12e45af4167"),
    "202310": (389183209, "73e19c5016b252a1766468056721cf863c55dfaa816292dcc3664617d5098f2b"),
    "202311": (521854772, "7b289e688d4ef5554e6a56557e20e640c1077c827d789ba59039a64e0813a184"),
    "202312": (481772895, "352f8f9df9954f167b87dcb83e9bfff51a743d800f25450ba5451a7e9d4ada23"),
    "202401": (582315512, "98612f438abaffe32d4ca14348b645bdb5dd1820a99343c0d7b1eef25eee544f"),
    "202402": (394500076, "54373fc9d00b5f49457ba5be241f77af15f2292c55d9b00faeb81cc2adf5adbf"),
    "202403": (510397298, "13342ce2f3c611c8b1ab3ad7d21e8918a7047ad574bda29ac199b90b584ca2a5"),
    "202404": (518031795, "5fad48c3d7c35c82e578a703b8974c5cd872570116a0a45fd29fc78d6232b713"),
    "202405": (477711722, "18025f87452916eb850fb8d33b154d64170141e93471a7a0cff85bf8976dfe9e"),
    "202406": (484315569, "d69e7420088af8c01b640253ae0be73710d5c59fe8c68cd97dde4ae1584459df"),
    "202407": (536468488, "50ce781000590b58a5989a5c5a30c45458bd6c2b1b07b2fbeef8cb67c8322fa0"),
    "202408": (501485079, "baccf22426d9dbeea4ebb4a22d30efd3f09a25070f8db3340426b58baeb8dafb"),
    "202409": (459106978, "d050b820121a909164dcdc9704ba751352f5f26512e06cc38bc2821d6c0a28fa"),
    "202410": (481366379, "46934ca3f42f045f08ef97000bd284519d55d50b1a7fe32b6bdf52d310ff6d07"),
    "202411": (558883394, "b34148e380a5bfb946612a4f2926c1a01d559089a7b8cf3047ef5eb61188d358"),
    "202412": (549970527, "10703cb9e45fca9a15983ed558704817743a7f01d634b2575dfe1d2a3cd560ef"),
    "202501": (447546124, "abe4deb1fa8ab5f94c273726204f4cfe6aecf77c84bcc5b07cecfb43f73e1f0e"),
    "202502": (464744889, "bb114568376911f3ae7d17128740d3d7b83630e4125ac15d13f0aea157d6e81a"),
    "202503": (528061165, "793217b96b6cabed3db90195bb34e3ad05fed7343a69ccd388826ca32b7ab833"),
    "202504": (548759332, "91269090ba181b94d2780d15993bc928778a7cf7873f1ddc1e8a1b744f2e51dc"),
    "202505": (480648237, "8c371c301fdd4b44228add33d85d661703e9a93f8d8e305fdc5b14517406fe4a"),
    "202506": (513146649, "419e4fa499a56d9f3874926e8320b031312f2dc742513cfc954996e86bd49ed5"),
    "202507": (586826500, "85aeb3b15fe38d81c0da5bc8ccece0b642b30225d5b3693d6bda3be6f0c1a41a"),
    "202508": (527135191, "6ae01630d6e581ce27fb01c13bf89ea4d3bc6513ceea1a4b0d117e6ca043a9d0"),
    "202509": (589488765, "88a4c43a9f1d790fa6fbe4e93552bd141727ce25cc8724b06ebf999b6c9e0bc3"),
    "202510": (448857510, "bc065bd3663b17ad260259727d6c453d278befc5d28a263916f429da6e2d6633"),
    "202511": (509783120, "e9b41c43cefc1b9923feb8699471b3be513f8d97917cc1e0f6f336172738657a"),
    "202512": (575534687, "9765c85e01919781d0cb1483917798af27cec0dc31059165ba7e8f976188bab0"),
    "202601": (532103574, "2345801e74d51f63fae987c473fe7827e679d1672b12a9797d43fcf37973f1aa"),
    "202602": (365967684, "2347472b94b4fcbb2a15a295f7025ecdd684e1274e07f6f220723a8aa8b9ccea"),
    "202603": (581998637, "956505a0efba51e6f506092adab9e9f341716ea7da3a4b4346111b16c3c6b3f7"),
    "202604": (551327930, "9a75030cda0832f4d4cdfc387bdb63a266748e29b4502d42400b249fa0acb20d"),
    "202605": (468376949, "93cddb8ef9f2636c45df36d8cf9489305ed15dc4993f222d712db7955909e0aa"),
    "202606": (553577390, "572df35b6c8182e9196aadb2032d1567f741247d78240471c6787c998c700c3d"),
    "202607": (595746144, "ae49721ff3c117da211d002ea639428ad1174c6b65b7863d91fa7827baea77c4"),
    "202608": (656408333, "5f0e4fef31f1a8adcafeb432ff6c83a66be4bd2696246f36049b2faad1ec29a7"),
    "202609": (690255553, "00fa6d9d1e522c764742923907a980b887dfca348c07c162af96307c3803fff1"),
    "202610": (560560098, "1adac8d6237f4c5113b7b705176911920d46d0e153b72d3cb56d3677a17f7556"),
    "202611": (643973244, "a240f28c55d931467a0978cfbbee6cdd2a9dc6cec91d8cad15e6f20a0a05a66a"),
    "202612": (139001875, "721e7ad7001e3f76ef63b2b7e9dd8931c7fc0ecba0cb1543b30c41618b0ff0eb"),
}


def slots(minutes):
    if minutes.ndim != 1 or minutes.dtype.kind not in "iu":
        raise ValueError("Invalid minute vector")
    m = minutes.astype(np.int64)
    if not (((570 <= m) & (m <= 690)) | ((780 <= m) & (m <= 900))).all():
        raise ValueError("Unexpected timestamp")
    indices = np.where(m <= 690, m-570, m-659)
    # 少数分区单列 13:00 整的成交，放在午后只观察的第一段。
    slot = np.where(m <= 690, (m-571)//5, 24+np.maximum(0, m-781)//5)
    return indices, np.where((m > 570) & (m <= 897), slot, -1)


def aggregate(dates, codes, batches):
    days = dates.to_numpy("datetime64[D]")
    if (not len(days) or dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique
            or not codes.is_unique or not len(codes)):
        raise ValueError("Invalid security labels or dates")
    aliases = [(prior.split(".")[1], codes.get_loc(now.split(".")[1]), np.datetime64(effective))
               for now, (prior, effective) in CODE_CHANGES.items()
               if days[0] < np.datetime64(effective) and now.split(".")[1] in codes and prior.split(".")[1] not in codes]
    n = len(days)*len(codes)
    seen = np.zeros(n*242, bool)
    total = np.zeros(n, np.int64)
    size = np.zeros(n*48, np.int64)
    cash = np.zeros(n*48, float)
    high = np.zeros(n*48, np.int64)
    low = np.full(n*48, 2**32, np.int64)
    for batch in batches:
        if any(batch.column(k).null_count for k in ("stock_code", "datetime", "volume")):
            raise ValueError("Missing stock, timestamp or volume")
        labels = batch.column("stock_code").dictionary_encode()
        tickers = labels.dictionary.to_numpy(zero_copy_only=False)
        column = codes.get_indexer(tickers)
        col = column[labels.indices.to_numpy()]
        times = batch.column("datetime").to_numpy()
        day = times.astype("datetime64[D]")
        # 日线统一用现代码。更名前的分时仍可能采用原代码，证券数量不变。
        # https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF
        for prior, current, effective in aliases:
            if prior in tickers:
                old = labels.indices.to_numpy() == np.flatnonzero(tickers == prior)[0]
                col[old & (day < effective)] = current
        offset = times-day
        minutes = offset.astype("timedelta64[m]").astype(np.int64)
        volume = batch.column("volume").to_numpy()
        if (np.isnat(times).any() or not (offset == minutes.astype("timedelta64[m]")).all()):
            raise ValueError("Invalid time or nonintegral share count")
        row = days.searchsorted(day)
        if ((row < len(days)) & (day != days[row.clip(max=len(days)-1)]) & (col >= 0)).any():
            raise ValueError("Unexpected trading day")
        # 最后一个分区还可能有样本结束后的行情。
        eligible = (col >= 0) & (row < len(days))
        if not eligible.any():
            continue
        minute, slot = slots(minutes[eligible])
        stock_day = row[eligible]*len(codes)+col[eligible]
        quote = stock_day*242+minute
        if seen[quote].any() or ((np.diff(quote) <= 0).any() and np.unique(quote).size != len(quote)):
            raise ValueError("Repeated minute quote")
        seen[quote] = True
        # 只校验实际覆盖的沪深代码。源文件还含北交所等不在本实验内的证券。
        v = volume[eligible]
        if (not np.isfinite(v).all() or (v < 0.).any() or (v >= 2**32).any()
                or (np.abs(v-np.rint(v)) > 1.e-7).any()):
            raise ValueError("Invalid size or nonintegral share count")
        shares = np.rint(v).astype(np.int64)
        start = np.r_[0, np.flatnonzero(stock_day[1:] != stock_day[:-1])+1]
        np.add.at(total, stock_day[start], np.add.reduceat(shares, start))
        use = (slot >= 0) & (shares > 0)
        if not use.any():
            continue
        take = np.flatnonzero(eligible)[use]
        h, l, value = (batch.column(k).to_numpy(zero_copy_only=False)[take] for k in ("high", "low", "amount"))
        # 部分月份是单精度价格转换成的双精度。只容许单精度舍入噪声，拒绝真实厘价。
        tolerance = np.minimum(.05, np.maximum(1.e-6, np.finfo(np.float32).eps*h*100.))
        if (not np.isfinite([h, l]).all() or (h < l).any() or (l < .01).any() or (h*100. >= 2**32).any()
                or (np.abs(h*100.-np.rint(h*100.)) > tolerance).any()
                or (np.abs(l*100.-np.rint(l*100.)) > tolerance).any()):
            raise ValueError("Invalid intraday price")
        key = stock_day[use]*48+slot[use]
        start = np.r_[0, np.flatnonzero(key[1:] != key[:-1])+1]
        i = key[start]
        np.maximum.at(high, i, np.maximum.reduceat(np.rint(h*100.).astype(np.int64), start))
        np.minimum.at(low, i, np.minimum.reduceat(np.rint(l*100.).astype(np.int64), start))
        np.add.at(size, i, np.add.reduceat(shares[use], start))
        np.add.at(cash, i, np.add.reduceat(np.where(value > 0., value, np.nan), start))
    used = size > 0
    low[~used] = 0
    if (size >= 2**32).any() or (size < 0).any() or (size.reshape(-1, 48).sum(1) > total).any():
        raise ValueError("Invalid aggregate share counts")
    values = np.zeros(n*48, np.uint16)
    values[used] = bar_average.encode(high[used], low[used], size[used], cash[used])
    bars = np.stack((high, low, size), axis=1).astype(np.uint32)
    return bars.reshape(n, 48, 3), values.reshape(n, 48), total


def month(cache, tag, dates, codes, fetch=False):
    import pyarrow.parquet as pq
    if not (dates.strftime("%Y%m") == tag).all():
        raise ValueError("Wrong monthly partition")
    path = f"bars_1m/year={tag[:4]}/month={tag[4:]}/part-0.parquet"
    src = Archive(source.BASE+path, *ARCHIVES[tag]).local(cache/("minute-"+tag), fetch)
    fields = ["stock_code", "datetime", "high", "low", "volume", "amount"]
    return aggregate(dates, codes, pq.ParquetFile(src).iter_batches(350_000, columns=fields, use_threads=False))


def restore(previous, st, prices, flags):
    """优先用完整市场档案直接给出的前收参考价。绝不读取本日成交价、量或交易状态。"""
    if (not previous.shape == st.shape == prices.shape == flags.shape or previous.dtype != np.int32
            or st.dtype != bool or (previous < 0).any() or np.isinf(prices).any() or np.isinf(flags).any()
            or np.any(prices*100. >= 2**31)):
        raise ValueError("Invalid pre-session identifiers or quotes")
    take = (prices >= .01) & np.isin(flags, [0., 1.])
    close, risk = previous.copy(), st.copy()
    close[take] = np.rint(prices[take]*100.).astype(np.int32)
    risk[take] = flags[take] == 1.
    return close, risk


def daily_archive(cache, fetch):
    import market_snapshot as archive
    filename = archive.BARS.url.rsplit("/", 1)[-1]
    folder = cache if (cache/filename).is_file() or not (cache.parent/filename).is_file() else cache.parent
    return archive.BARS.local(folder, fetch)


def reference(cache, days, names, fetch):
    """完整沪深档案包含已退出证券。补全原快照中缺失的盘前参考价及风险警示。"""
    import tarfile
    import market_snapshot as archive
    codes = pd.Index([c[:6] for c in names])
    prev, st = bar_inputs.reference(cache, days, codes, fetch)
    before = days <= snapshot_forward.END
    with tarfile.open(daily_archive(cache, fetch), mode="r:") as raw:
        prior, flag = archive.bars(raw, days[before], names, fields=("preclose", "isST"))
    prev[before], st[before] = restore(prev[before], st[before], prior, flag)
    return prev, st


def universe(data, cache, fetch):
    with np.load(data/snapshot_forward.FILE, allow_pickle=False) as z:
        names = z["codes"]
    codes = pd.Index([c[:6] for c in names])
    cal = source.read_sources(cache, "trade_calendar", fetch)
    days = pd.DatetimeIndex(cal.loc[cal.is_trading_day & cal.date.between("2022-01-01", source.END), "date"])
    if (not codes.is_unique or len(days) != 1196 or not days.is_unique or not days.is_monotonic_increasing
            or not days.strftime("%Y%m").unique().equals(pd.Index(sorted(ARCHIVES)))):
        raise ValueError("Invalid security identifiers or calendar")
    return days, names, codes


def load(data, cache, fetch=False, record=False):
    """首段用分钟成交。后段只开放原始逐笔覆盖的十五个可能执行日。"""
    import call_sizes
    import standing_ticks
    import tick_session
    dates, names, codes = universe(data, cache, fetch)
    prior = dates[dates <= snapshot_forward.END]
    recent = standing_ticks.DATES
    days = prior.append(recent)
    if prior[-1] >= recent[0] or not days.isin(dates).all():
        raise ValueError("Invalid tick dates")
    previous, st = reference(cache, dates, names, fetch)
    keys = dates.get_indexer(days)
    total = len(keys)*len(names)
    bars = np.empty((total, 48, 3), np.uint32)
    values = np.empty((total, 48), np.uint16)
    months = prior.strftime("%Y%m")
    for tag in months.unique():
        ii = np.flatnonzero(months == tag)
        start, end = ii[0]*len(names), (ii[-1]+1)*len(names)
        q, p, _ = month(cache, tag, prior[ii], codes, fetch)
        bars[start:end], values[start:end] = q, p
        print(tag, "minute records", len(q), flush=True)
        del q, p
    for j, date in enumerate(recent, len(prior)):
        part = slice(j*len(names), (j+1)*len(names))
        bars[part], values[part] = tick_session.aggregate(codes, call_sizes.files(cache, fetch, date))
        print(date.date(), "tick shares", bars[part, :, 2].sum(), flush=True)
    used = np.zeros(total, bool) if record else None
    tape = bar_inputs.Tape(days, names, previous[keys].ravel(), st[keys].ravel(), bars, used=used)
    return bar_average.Pricing(tape, values)


def narrow(values, dtype):
    """常用小整数逐项保存。极值及超界值按出现顺序另存，避免有损取整。"""
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    take = (values < lo) | (values >= hi)
    return np.where(take, hi, values).astype(dtype), values[take]


def widen(values, extra):
    hi = np.iinfo(values.dtype).max
    at = values == hi
    if extra.shape != (int(at.sum()),) or extra.dtype.kind not in "iu":
        raise ValueError("Incomplete large quote values")
    raw = values.astype(np.int64)
    raw[at] = extra
    return raw


def compress(tape, dest):
    """以分记录最低价变化、区间价差。按百股与余股拆分数量，全部可无损还原。"""
    if tape.used is None or not tape.used.any():
        raise ValueError("No requested bars")
    rows = np.flatnonzero(tape.used)
    day, col = np.divmod(rows, len(tape.codes))
    days, i = np.unique(day, return_inverse=True)
    columns, j = np.unique(col, return_inverse=True)
    high, low, size = np.moveaxis(tape.bars[rows], 2, 0)
    if (high < low).any() or ((size > 0) & (low == 0)).any():
        raise ValueError("Inconsistent high, low or volume")
    diffs = np.diff(low.astype(np.int64), axis=1, prepend=tape.previous[rows, None].astype(np.int64))
    delta, jumps = narrow(diffs, np.int8)
    width, large = narrow(high-low, np.uint8)
    lots, blocks = narrow(size//100, np.uint16)
    np.savez_compressed(dest, dates=tape.dates[days].to_numpy("datetime64[D]"), codes=tape.codes[columns],
                        index=(i*len(columns)+j).astype(np.uint32), previous=tape.previous[rows], st=tape.st[rows],
                        delta=delta, jumps=jumps, width=width, large=large, lots=lots, blocks=blocks,
                        remainder=(size % 100).astype(np.uint8))


def expand(path):
    with np.load(path, allow_pickle=False) as z:
        days, names, previous = pd.DatetimeIndex(z["dates"]), z["codes"], z["previous"]
        delta, width, lots, remainder = (z[k] for k in ("delta", "width", "lots", "remainder"))
        if (not delta.shape == width.shape == lots.shape == remainder.shape == (len(previous), 48)
                or delta.dtype != np.int8 or width.dtype != np.uint8 or lots.dtype != np.uint16
                or remainder.dtype != np.uint8 or (remainder > 99).any()):
            raise ValueError("Invalid compact archive")
        low = widen(delta, z["jumps"]).cumsum(axis=1)+previous[:, None]
        high = low+widen(width, z["large"])
        volume = 100*widen(lots, z["blocks"])+remainder
        if ((low < 0).any() or (high < low).any() or (high >= 2**32).any() or (volume < 0).any()
                or (volume >= 2**32).any() or ((low == 0) & (volume > 0)).any()):
            raise ValueError("Invalid decompressed range or volume")
        bars = np.stack([x.astype(np.uint32) for x in (high, low, volume)], axis=2)
        return bar_inputs.Tape(days, names, previous, z["st"], bars, z["index"])


def write_prices(market, priced, dest):
    tape = market.tape
    i, j = np.divmod(np.flatnonzero(priced), len(tape.codes))
    rows, r = np.unique(i, return_inverse=True)
    columns, c = np.unique(j, return_inverse=True)
    np.savez_compressed(dest, dates=tape.dates[rows].to_numpy("datetime64[D]"), codes=tape.codes[columns],
                        index=(r*len(columns)+c).astype(np.uint32), values=market.values[priced])


def pack(market, data, *, known=None, files=(CAPACITY, PRICES)):
    """不重复保存 standing_ticks 中已经存在的证券日和价格。"""
    from dataclasses import replace
    if known is None:
        import standing_ticks
        known = standing_ticks.read(data)
    tape = market.tape
    if tape.used is None or market.used is None or (market.used & ~tape.used).any():
        raise ValueError("No records of requested quotes")
    previous = bar_inputs.locations(known.tape, tape.dates, tape.codes)
    for field in ("previous", "st", "bars"):
        np.testing.assert_array_equal(getattr(known.tape, field), getattr(tape, field)[previous])
    available = known.values[:, 0] != bar_average.UNAVAILABLE
    np.testing.assert_array_equal(known.values[available], market.values[previous[available]])
    keep, priced = tape.used.copy(), market.used.copy()
    keep[previous] = False
    priced[previous[available]] = False
    if not keep.any() or not priced.any():
        raise ValueError("No new requests to pack")
    compress(replace(tape, used=keep), data/files[0])
    write_prices(market, priced, data/files[1])


def read(data, *, known=None, files=(CAPACITY, PRICES)):
    if known is None:
        import standing_ticks
        known = standing_ticks.read(data)
    tape = bar_inputs.combine(known.tape, expand(data/files[0]))
    values = np.full((len(tape.index), 48), bar_average.UNAVAILABLE, np.uint16)
    prior = bar_inputs.locations(known.tape, tape.dates, tape.codes)
    values[np.searchsorted(tape.index, prior)] = known.values
    bar_average.append_prices(tape, values, data/files[1])
    return bar_average.Pricing(tape, values)
