"""北交所月末估值与成交输入。附加验证不依赖 2026 年，仓库不分发第三方个股行情和估值。

有权使用相应数据时，在项目根目录依次重建（均复用缓存，已有缓存可以省略 --fetch）
    python code/price_panels.py CACHE data --fetch
    python code/beijing.py CACHE data --fetch

CACHE 内含 price_panels 的日期 parquet，CACHE/valuation 存放按日期查询的月末截面。
行情、复权和挂牌前剔除见 price_panels，北交所代码转换只为匹配同一证券的月末快照。
估值取 https://data.eastmoney.com/gzfx/ 的 PB_MRQ、PE_TTM 和 TOTAL_MARKET_CAP。
这些字段及股本可能经事后修订，不是逐日保存的原始历史版本。源数据变化时校验会失败。
唯一缺失的广道数字按公司当时披露的财报计算，后续更正不回填。
仅市场估值与整套策略执行是首次配对验证。该批价量此前已用于因子分层检验。

每个信号按 252 日历史、上市满一年、20 日平均成交额 2 千万元过滤。持仓目标仍为
100 只，个股上限 2%。初期合格数量很少，会持有大量现金。最后一个月只到 8 月 15 日。
停牌沿用最近收盘标记，不允许交易。信号期内共核实两例 *ST，其他风险警示仍可能遗漏。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import pressure
import research as r
from market_data import Bundle, describe
from price_panels import price_inputs
from transfer import period_indices

FIRST, LAST = "2022-12-01", "2025-08-15"
FIELDS = ("pb", "pe_ttm", "total_mv")
DIGEST = "3344234a2b97989a51bb3c078dea35a49647ac63b0fcabb1ad6dddd8821c7816"
# https://www.bse.cn/service/code_mapping.html
# 其余代码沿用末三位。转换不改变信号日、上市日、排序或证券数量。
EXCEPTIONS = {
    "837023": "920123", "831396": "920496", "871263": "920363", "836961": "920061",
    "831175": "920375", "833030": "920130", "873726": "920026", "836419": "920519",
    "837174": "920274", "870726": "920926", "871478": "920578", "835857": "920057",
    "832149": "920249", "873167": "920367", "873152": "920252", "873305": "920505",
    "870508": "920608", "833171": "920571", "835892": "920992", "838670": "920870",
    "831278": "920378", "838171": "920271", "831167": "920267", "831832": "920932",
    "831305": "920405", "839946": "920146",
}

# 广道数字，按公告当时的股本 66,999,900 股和归母数据。以下顺序为公告日、净资产、
# 当年累计净利润、上年全年净利润、上年同期净利润、公告编号（新浪存档，年度报告见注）。
# https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?stockid=920680&id=8624921
# 上年全年取 8021261、9078462、10090317。年报和一季报在同一月末前均已披露。
REPORTS = (
    ("2022-10-27", 597256809.79, 43423189.01, 53864507.72, 38771916.11, 8624921),
    ("2023-04-27", 608919904.19, -7559401.75, 62911632.00, -10052888.16, 9134417),
    ("2023-08-24", 628759163.20, 12015010.42, 62911632.00, 17591743.46, 9446355),
    ("2023-10-27", 657654171.18, 40910018.40, 62911632.00, 43423189.01, 9605724),
    ("2024-04-25", 655534001.33, -11582580.56, 46011836.63, -7559401.75, 10090342),
    ("2024-08-27", 662417173.80, -1424475.34, 46011836.63, 12015010.42, 10425722),
    ("2024-10-29", 640394779.59, -23446869.55, 46011836.63, 40910018.40, 10562162),
)


def warnings(dates, codes):
    # https://www.bse.cn/disclosure/2025/2025-04-29/a541aced276b466bb9fe7b73e9283e22.pdf
    # https://www.bse.cn/disclosure/2025/2025-04-29/9177c3a7d0bf4c0c861ffb63ae2e7691.pdf
    return (dates >= "2025-05-06")[:, None] & np.isin(codes, ["835305.BJ", "839680.BJ"])


def disclosed(day, close):
    if not "2022-11-30" <= day <= "2025-03-31" or not np.isfinite(close) or close <= 0:
        raise ValueError("Price or accounting period outside the checked sample")
    _, equity, ytd, annual, prior, _ = max(q for q in REPORTS if q[0] < day)
    earnings = ytd+annual-prior
    value = close*66_999_900
    return value/equity, value/earnings if earnings > 0 else np.nan, value/10000


def digest(arrays):
    h = hashlib.sha256()
    for k in FIELDS:
        a = arrays[k]
        if a.shape != (33, 271) or np.isinf(a).any() or (a <= 0).any():
            raise ValueError("Invalid monthly panel")
        h.update(np.nan_to_num(a).astype("<f8").tobytes())
    return h.hexdigest()


def month(path, day, fetch):
    if fetch and not path.exists():
        import requests
        params = dict(sortColumns="SECURITY_CODE", sortTypes="1", pageSize="500", pageNumber="1",
                      reportName="RPT_VALUEANALYSIS_DET", source="WEB", client="WEB",
                      columns="TRADE_DATE,SECURITY_CODE,TOTAL_MARKET_CAP,PB_MRQ,CLOSE_PRICE,PE_TTM",
                      filter=f"""(TRADE_DATE='{day}')(SECURITY_CODE>="920000")(SECURITY_CODE<"921000")""")
        req = requests.get("https://datacenter-web.eastmoney.com/api/data/v1/get", params=params, timeout=30)
        req.raise_for_status()
        raw = req.content
    else:
        raw = path.read_bytes()
    payload = json.loads(raw)["result"]
    frame = pd.DataFrame(payload["data"]).set_index("SECURITY_CODE", verify_integrity=True)
    if not frame.TRADE_DATE.str[:10].eq(day).all() or len(frame) != payload["count"]:
        raise ValueError("Wrong day or incomplete snapshot")
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    return frame


def pack(cache, data, fetch=False, *, valuations=None):
    x = price_inputs(data, "bj")
    days, codes = x["dates"], x["codes"]
    aliases = [EXCEPTIONS.get(c[:6], "920"+c[3:6]) for c in codes]
    if len(set(aliases)) != len(codes):
        raise ValueError("Ticker mapping collides")
    warning = warnings(days, codes)
    ix, _ = period_indices(days, FIRST)
    root = cache/"valuation" if valuations is None else valuations
    values = np.full((len(ix), len(codes), 3), np.nan)
    for k, i in enumerate(ix):
        day = days[i].strftime("%Y-%m-%d")
        records = month(root/f"{day}.json", day, fetch).reindex(aliases)
        bars = pd.read_parquet(cache/(day.replace("-", "")+".parquet"),
                               columns=["ts_code", "trade_date", "close", "pre_close"])
        if not bars.trade_date.eq(day.replace("-", "")).all():
            raise ValueError("Wrong quote date")
        raw = bars.set_index("ts_code", verify_integrity=True).reindex(codes)
        traded = np.isfinite(x["close"][i])
        close = raw.close.to_numpy()
        if not np.allclose((close/raw.pre_close.to_numpy())[traded], x["close"][i, traded],
                           rtol=0, atol=1e-12):
            raise ValueError("Wrong split-adjusted price")
        use = traded & ~warning[i]
        available = use & (codes != "839680.BJ")
        if not np.array_equal(records.CLOSE_PRICE.to_numpy()[available], close[available]):
            raise ValueError("Missing security or mismatch between valuation and daily close")
        row = records[["PB_MRQ", "PE_TTM", "TOTAL_MARKET_CAP"]].to_numpy(dtype=float, copy=True)
        row[:, 2] /= 10000
        row[row <= 0] = np.nan
        values[k, available] = row[available]
        special = np.flatnonzero(use & (codes == "839680.BJ"))
        if len(special):
            values[k, special[0]] = disclosed(day, close[special[0]])
    arrays = dict(zip(FIELDS, values.transpose(2, 0, 1), strict=True))
    if digest(arrays) != DIGEST:
        raise ValueError("Unexpected valuation panel: "+digest(arrays))
    with TemporaryDirectory(dir=data) as folder:
        path = Path(folder)/"bj_valuation.npz"
        np.savez_compressed(path, **arrays)
        path.replace(data/path.name)


def beijing_inputs(data):
    """返回行情、33 次月末信号、次日补单相对开盘价和两个盘中因子。"""
    x = price_inputs(data, "bj")
    path = data/"bj_valuation.npz"
    with np.load(path, allow_pickle=False) as src:
        values = dict(src)
    if digest(values) != DIGEST:
        raise ValueError("Unexpected Beijing valuation digest")
    dates, codes = x["dates"], x["codes"]
    ix, first = period_indices(dates, FIRST)
    t = np.isfinite(x["amount"])
    warning = warnings(dates, codes)
    def frame(a):
        return pd.DataFrame(a, index=dates, columns=codes)
    fields = {k: pd.DataFrame(values[k], index=dates[ix], columns=codes).reindex(dates) for k in FIELDS}
    marks = x["marks"]
    fields.update(close=frame(marks), adj_factor=frame(np.ones_like(marks)), vol=frame(t),
                  amount=frame(x["amount"]), is_st=frame(warning))
    ipo = dates[t.argmax(axis=0)].to_numpy("datetime64[D]")
    out = np.full(len(codes), np.datetime64("NaT"), dtype="datetime64[D]")
    with np.load(data/"market.npz", allow_pickle=False) as source:
        benchmark = pd.Series(source["benchmark"], index=pd.DatetimeIndex(source["dates"])).loc[dates]
    manifest = [describe(data/f) for f in ("price_calendar.npz", "bj.npz", "bj_valuation.npz", "market.npz")]
    b = Bundle(fields, dates, codes, frame(marks), np.nan_to_num(marks), ipo, out, {}, benchmark, manifest)
    cfg = dict(r.DEFAULT_CONFIG, backtest_start=FIRST, backtest_end=LAST)
    ss = r.build_signals(b, cfg, signal_indices=ix)
    if (len(ss) != 33 or any(not s.eligible.any() for s in ss)
            or str(dates[first[0]].date()) != FIRST or str(dates[-1].date()) != LAST
            or (dates[first].month != dates[first+1].month).any()):
        raise ValueError("Unexpected Beijing sample")
    px = {dates[j]: (x["open"][j], None) for j in first+1}
    features = pressure.screens(x["open"]-x["close"], x["high"]-x["low"], ix).astype(np.float32)
    return b, ss, px, features.astype(float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--fetch", action="store_true")
    options = parser.parse_args()
    pack(options.cache, options.data, options.fetch)
    beijing_inputs(options.data)
