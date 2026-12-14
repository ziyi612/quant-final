"""预测下一收盘成交后五个交易日的共同下行风险。

计划在 t 收盘发出，最早在 t+1 收盘后改变暴露。标签只含 t+2 到 t+6 的
两倍负收益平方平均值。到期日必须早于 2020 年。以最小市值一组、其余股票
两条序列共同估计。只使用 2016 年 2 月之后的观测，满一年再进入拟合。
每次去掉一个标签年份，跨年标签也去掉。过去的输入仍可以含该年的既有行情。

基准按日收益平方的 63 日和 252 日均值。两种模型分别用日收益平方、两倍
日下行平方，或再加盘中各段平方和、两倍盘中下行平方和。每列取当日、一周、
一月相对于本年历史均值的变化。每个边际系数非负，风险越大不能压低预测。
用指数函数保证预测为正。以 252 日基准为尺度、最小化平均 QLIKE 损失加二次
惩罚，惩罚强度按不重叠整周数的平方根倒数确定。不按回测选变量或惩罚强度。

参考多期限波动模型、下行半方差和预测损失。这里的同期等权股票组、估计和验证另行实现。
https://academic.oup.com/jfec/article-abstract/7/2/174/856522
https://scholar.harvard.edu/files/downside200808.pdf
https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import net_portfolio


HORIZON = 5
WINDOWS = (1, 5, 21)
TYPES = ("daily", "downside", "intraday", "negative")
COLUMNS = tuple(f"{kind}_{h}" for kind in TYPES for h in WINDOWS)
DIM = 2*len(WINDOWS)
FACTORS = ("small", "rest", "broad", "spread")
WEIGHTS = np.array([[1., 0.], [0., 1.], [.2, .8], [1., -1.]])


def rolling(values, width):
    if values.ndim < 1 or width < 1 or width > len(values):
        raise ValueError("Invalid rolling history")
    result = np.full(values.shape, np.nan)
    # 每个右端点独立求和，不依赖窗口以外的值。
    result[width-1:] = np.lib.stride_tricks.sliding_window_view(values, width, axis=0).mean(axis=-1)
    return result


def inputs(paths):
    """输入为日期、因子、时段。预报无需传入标签。"""
    if paths.ndim != 3 or len(paths) < 252 or not np.isfinite(paths).all() or not paths.shape[2]:
        raise ValueError("Invalid factor paths")
    day = paths.sum(2)
    measures = np.stack([day**2, 2.*np.minimum(day, 0.)**2, (paths**2).sum(2),
                         2.*(np.minimum(paths, 0.)**2).sum(2)], axis=2)
    return scaled(day, measures)


def scaled(day, measures):
    """只用当日收益与当日平方变化合计，可与其他交易时长的市场共用。"""
    if (day.ndim != 2 or measures.shape != (*day.shape, len(TYPES)) or not np.isfinite(day).all()
            or not np.isfinite(measures).all() or (measures < 0.).any()
            or not np.allclose(measures[:, :, 0], day**2, atol=1.e-14, rtol=1.e-12)
            or not np.allclose(measures[:, :, 1], 2.*np.minimum(day, 0.)**2, atol=1.e-14, rtol=1.e-12)):
        raise ValueError("Inconsistent risk measures")
    year = rolling(measures, 252)
    if (year[251:] <= 0.).any():
        raise ValueError("Risk history is degenerate")
    z = np.stack([np.log1p(rolling(measures, h)/year)-np.log(2.) for h in WINDOWS], axis=-1)
    return day, year[:, :, 0], rolling(day**2, 63), z.reshape(*day.shape, -1)


def losses(daily):
    """以信号日为下标。未到期的最后六天保留为空。"""
    if daily.ndim != 2 or len(daily) <= HORIZON+1 or not np.isfinite(daily).all():
        raise ValueError("Incomplete realized returns")
    outcome = np.full(daily.shape, np.nan)
    outcome[:-HORIZON-1] = rolling(2.*np.minimum(daily, 0.)**2, HORIZON)[HORIZON+1:]
    return outcome


def optimize(features, targets, n_weeks):
    if (features.ndim != 2 or not len(features) or targets.shape != (len(features),)
            or not np.isfinite(features).all() or not np.isfinite(targets).all()
            or (targets < 0.).any() or not targets.mean() > 0. or n_weeks < 1):
        raise ValueError("Invalid volatility calibration")
    strength = 1./np.sqrt(n_weeks)

    def objective(params):
        slopes = params[1:]
        log_ratio = params[0]+features@slopes
        weighted = targets*np.exp(-log_ratio)
        objective = (log_ratio+weighted).mean()+.5*strength*(slopes@slopes)
        error = 1.-weighted
        gradient = np.r_[error.mean(), features.T@error/len(error)+strength*slopes]
        return objective, gradient

    initial = np.r_[np.log(targets.mean()), np.zeros(features.shape[1])]
    fit = minimize(objective, initial, method="L-BFGS-B", jac=True,
                   bounds=[(None, None)]+[(0., None)]*features.shape[1],
                   options={"ftol": 1.e-15, "gtol": 1.e-10, "maxiter": 500})
    residual = np.where((fit.x <= 1.e-12) & (np.arange(len(fit.x)) > 0), np.minimum(fit.jac, 0.), fit.jac)
    if (not np.isfinite(fit.x).all() or (fit.x[1:] < 0.).any() or not np.isfinite(residual).all()
            or np.abs(residual).max() > 1.e-6):
        raise ArithmeticError("Risk calibration did not converge")
    return fit.x


@dataclass(frozen=True)
class Model:
    name: str
    omitted: int
    through: pd.Timestamp
    training_days: int
    coefficient: np.ndarray

    def predict(self, base, features):
        if len(self.coefficient) not in (DIM+1, len(COLUMNS)+1) or features.shape != (*base.shape, len(COLUMNS)):
            raise ValueError("Invalid forecast dimensions")
        level, slopes = self.coefficient[0], self.coefficient[1:]
        result = base*np.exp(level+features[:, :, :len(slopes)]@slopes)
        if not np.isfinite(result).all() or not (result > 0.).all():
            raise ArithmeticError("Invalid predicted risk")
        return result


def fit(days, moves):
    """在生成任何因子、标签前截去复验期。不能接收重叠或未来的标签。"""
    if (not days.is_monotonic_increasing or not days.is_unique or days.hasnans
            or moves.shape != (len(days), 2, 49) or days.min() < pd.Timestamp("2016-02-01")):
        raise ValueError("Unexpected risk sample")
    stop = days.searchsorted(net_portfolio.FREEZE)
    dates = days[:stop]
    daily, base, _, x = inputs(moves[:stop])
    outcome = losses(daily)
    signal = np.arange(251, len(dates)-HORIZON-1)
    maturity = signal+HORIZON+1
    years = np.unique(dates[signal].year)
    if len(years) < 3:
        raise ValueError("Need three completed label years")
    models = []
    for omit in years:
        take = (dates[signal].year != omit) & (dates[maturity].year != omit)
        ids = signal[take]
        y = (outcome[ids]/base[ids]).ravel()
        for name, dim in (("close", DIM), ("intraday", len(COLUMNS))):
            data = x[ids, :, :dim].reshape(-1, dim)
            coef = optimize(data, y, len(ids)//HORIZON)
            models.append(Model(name, omit, dates[maturity[take]].max(), len(ids), coef))
    return models


def forecast(days, moves, models):
    """在当天收盘给出条件预报。不同剔除年份的估计等权。"""
    if moves.shape != (len(days), 2, 49):
        raise ValueError("Missing domestic intraday risk observations")
    return apply(days, inputs(WEIGHTS@moves), models)


def apply(days, prepared, models):
    day, year, quarter, x = prepared
    if (day.shape != (len(days), len(FACTORS)) or not days.is_unique or not days.is_monotonic_increasing
            or days.hasnans or any(m.through >= net_portfolio.FREEZE for m in models)
            or len({(m.name, m.omitted) for m in models}) != len(models)):
        raise ValueError("Inconsistent model or calendar")
    start = int(days.searchsorted(net_portfolio.FREEZE))-1
    if start < 251 or not models or days[start] < max(m.through for m in models):
        raise ValueError("Insufficient information at forecast origin")
    forecasts = {"year": year[start:], "quarter": quarter[start:]}
    omitted = {m.omitted for m in models}
    for key in ("close", "intraday"):
        contributors = [m for m in models if m.name == key]
        if not len(contributors) == len(omitted) >= 3:
            raise ValueError("Incomplete calendar sensitivity analysis")
        fitted = [m.predict(year[start:], x[start:]) for m in contributors]
        forecasts[key] = np.mean(fitted, axis=0)
        forecasts[key+"_low"] = np.min(fitted, axis=0)
        forecasts[key+"_high"] = np.max(fitted, axis=0)
    return days[start:], day[start:], forecasts


def qlike(y, forecast):
    """使用 log f + y/f。相同日期的两种预报相减时只与其相对表现有关。"""
    if (y.shape != forecast.shape or not np.isfinite([y, forecast]).all()
            or (y < 0.).any() or (forecast <= 0.).any()):
        raise ValueError("Invalid QLIKE comparison")
    return np.log(forecast)+y/forecast
