"""Backtest walk-forward bulanan: EW, MV historis, prior pasar (BL tanpa views), BL-MA-k, BL-RF, BL-XGB."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

from . import blm, shariah


@dataclass
class Config:
    lam: float = 2.5
    tau: float = 0.05
    cov_window: int = 36
    w_max: float = 0.6
    kappa: float = 1.0
    omega_mode: str = "forecast_error"
    view_mode: str = "absolute"          # absolute | relative_rank
    cost_bps: float = 10.0
    apply_sharia: bool = True
    zakat_rate: float = shariah.ZAKAT_RATE
    purification: dict = field(default_factory=dict)  # {ticker: fraksi per tahun}
    rf_annual: float = 0.065
    objective: str = "utility"


def estimate_cov(window_ret: pd.DataFrame) -> np.ndarray:
    return LedoitWolf().fit(window_ret.to_numpy()).covariance_


def bl_weights(date_i, ret, Sigma, w_mkt, forecasts, cfg: Config, assets):
    """Bobot BL pada indeks date_i dengan ramalan (pred, sd) satu sumber atau None (prior)."""
    n = len(assets)
    pur = np.array([cfg.purification.get(a, 0.0) for a in assets])
    shift = shariah.monthly_shift(n, cfg.zakat_rate, pur, cfg.apply_sharia)
    pi = blm.implied_returns(Sigma, w_mkt, cfg.lam) - shift
    if forecasts is None:
        mu = pi
    else:
        pred, sd = forecasts
        mu_hat = pred.iloc[date_i].to_numpy()
        s = sd.iloc[date_i].to_numpy()
        if np.isnan(mu_hat).any() or np.isnan(s).any():
            return None
        V = blm.views_from_forecast(mu_hat, s, assets, cfg.view_mode, q_shift=shift)
        P, q, Om = V.matrices(Sigma, cfg.tau, cfg.omega_mode, cfg.kappa)
        mu, _ = blm.posterior(pi, Sigma, P, q, Om, cfg.tau)
    rf_m = (1 + cfg.rf_annual) ** (1 / 12) - 1
    return blm.optimize(mu, Sigma, cfg.lam, cfg.w_max, cfg.objective, rf_m)


def run_backtest(ret: pd.DataFrame, sources: dict, cfg: Config, w_mkt=None):
    """sources: {nama: (pred, sd)}. Mengembalikan (returns_df, weights_dict)."""
    assets = list(ret.columns)
    n = len(assets)
    w_mkt = np.full(n, 1.0 / n) if w_mkt is None else np.asarray(w_mkt, float)
    w_mkt = w_mkt / w_mkt.sum()
    pur = np.array([cfg.purification.get(a, 0.0) for a in assets])
    names = ["EW", "MV-historis", "BL-prior"] + [f"BL-{k}" for k in sources]
    first = max(cfg.cov_window,
                max([int(np.argmax(p.notna().any(axis=1).to_numpy())) + 0 for p, _ in sources.values()],
                    default=0))
    out = {k: [] for k in names}
    wts = {k: [] for k in names}
    prev = {k: np.full(n, 1.0 / n) for k in names}
    idx = []
    for i in range(first, len(ret) - 1):
        win = ret.iloc[i - cfg.cov_window + 1:i + 1]
        Sigma = estimate_cov(win)
        W = {}
        W["EW"] = np.full(n, 1.0 / n)
        mu_h = win.mean().to_numpy() - shariah.monthly_shift(n, cfg.zakat_rate, pur, cfg.apply_sharia)
        W["MV-historis"] = blm.optimize(mu_h, Sigma, cfg.lam, cfg.w_max, "utility")
        W["BL-prior"] = bl_weights(i, ret, Sigma, w_mkt, None, cfg, assets)
        skip = False
        for k, fc in sources.items():
            w = bl_weights(i, ret, Sigma, w_mkt, fc, cfg, assets)
            if w is None:
                skip = True
                break
            W[f"BL-{k}"] = w
        if skip:
            continue
        r_next = ret.iloc[i + 1].to_numpy()
        idx.append(ret.index[i + 1])
        for k in names:
            w = W[k]
            turn = np.abs(w - prev[k]).sum()
            g = float(w @ r_next)
            net = shariah.net_portfolio_returns(g, w, cfg.zakat_rate, pur, cfg.apply_sharia)
            net -= turn * cfg.cost_bps / 1e4
            out[k].append(net)
            wts[k].append(w)
            prev[k] = w * (1 + r_next) / (1 + g)   # bobot setelah drift
    rets = pd.DataFrame(out, index=idx)
    wdict = {k: pd.DataFrame(v, index=idx, columns=assets) for k, v in wts.items()}
    return rets, wdict


def _sortino(r, rf_m):
    d = np.minimum(r - rf_m, 0)
    dd = np.sqrt(np.mean(d**2))
    return (r.mean() - rf_m) / dd * np.sqrt(12) if dd > 0 else np.nan


def performance(rets: pd.DataFrame, wdict: dict, rf_annual=0.065) -> pd.DataFrame:
    rf_m = (1 + rf_annual) ** (1 / 12) - 1
    rows = {}
    for k in rets.columns:
        r = rets[k]
        wealth = (1 + r).cumprod()
        dd = (wealth / wealth.cummax() - 1).min()
        sd = r.std(ddof=1)
        turn = wdict[k].diff().abs().sum(axis=1).iloc[1:].mean()
        rows[k] = {
            "Return tahunan (%)": ((1 + r.mean()) ** 12 - 1) * 100,
            "Volatilitas tahunan (%)": sd * np.sqrt(12) * 100,
            "Sharpe": (r.mean() - rf_m) / sd * np.sqrt(12) if sd > 0 else np.nan,
            "Sortino": _sortino(r.to_numpy(), rf_m),
            "Max drawdown (%)": dd * 100,
            "Turnover bulanan (%)": turn * 100,
            "Kekayaan akhir (x)": wealth.iloc[-1],
        }
    return pd.DataFrame(rows).T


def jobson_korkie(r1: pd.Series, r2: pd.Series):
    """Uji Jobson-Korkie dengan koreksi Memmel untuk selisih Sharpe (H0: sama). Mengembalikan (z, p)."""
    a, b = r1.align(r2, join="inner")
    T = len(a)
    mu1, mu2 = a.mean(), b.mean()
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    theta = (1 / T) * (2 * (1 - rho) + 0.5 * ((mu1 / s1) ** 2 + (mu2 / s2) ** 2
                                                - 2 * (mu1 * mu2) / (s1 * s2) * rho**2))
    if theta <= 0:
        return np.nan, np.nan
    z = (mu1 / s1 - mu2 / s2) / np.sqrt(theta)
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))
