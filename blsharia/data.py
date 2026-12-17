"""Pemuatan data harga saham: yfinance, unggah CSV, atau data SIMULASI (hanya demo)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Kandidat default studi kasus (saham yang lazim masuk Daftar Efek Syariah / ISSI / JII).
# PENTING: pengguna wajib memverifikasi status syariah terbaru pada daftar DES OJK
# periode yang dipakai sebelum dipublikasikan.
DEFAULT_TICKERS = {
    "TLKM.JK": "Telkom Indonesia",
    "ICBP.JK": "Indofood CBP Sukses Makmur",
    "KLBF.JK": "Kalbe Farma",
    "ANTM.JK": "Aneka Tambang",
    "UNVR.JK": "Unilever Indonesia",
}

# Asumsi parameter simulasi (BUKAN estimasi empiris). Hanya untuk mode demo.
_SIM_ANNUAL_MU = np.array([0.04, 0.09, 0.06, 0.10, 0.02])
_SIM_ANNUAL_VOL = np.array([0.24, 0.26, 0.25, 0.42, 0.28])
_SIM_CORR = 0.35


def simulate_prices(tickers, start="2017-01-02", end="2026-11-30", seed=42) -> pd.DataFrame:
    """Harga harian SIMULASI (GBM berkorelasi + rezim volatilitas). Bukan data pasar."""
    rng = np.random.default_rng(seed)
    tickers = list(tickers)
    n = len(tickers)
    idx = pd.bdate_range(start, end)
    T = len(idx)
    mu = np.resize(_SIM_ANNUAL_MU, n)
    vol = np.resize(_SIM_ANNUAL_VOL, n)
    corr = np.full((n, n), _SIM_CORR)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((T, n)) @ L.T
    # rezim volatilitas tinggi (mis. krisis) dengan Markov sederhana
    regime = np.zeros(T)
    state = 0
    for t in range(T):
        if state == 0 and rng.random() < 0.002:
            state = 1
        elif state == 1 and rng.random() < 0.03:
            state = 0
        regime[t] = state
    vscale = 1.0 + 0.5 * regime
    dt = 1 / 252
    v = vol * vscale[:, None]
    rets = (mu - 0.5 * v**2) * dt + v * np.sqrt(dt) * z
    # sedikit momentum bulanan agar model ML punya sinyal lemah untuk ditemukan
    mom = pd.DataFrame(rets).rolling(21).mean().shift(1).fillna(0).to_numpy()
    rets = rets + 0.05 * mom
    prices = 1000 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=idx, columns=tickers)


def load_csv(file) -> pd.DataFrame:
    """CSV lebar: kolom pertama tanggal, kolom lain harga penutupan per saham."""
    df = pd.read_csv(file)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.dropna(how="all")


def fetch_yfinance(tickers, start, end) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance tidak mengembalikan data (jaringan diblokir atau ticker salah).")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(close, pd.DataFrame):
        close = close.to_frame()
    close = close.dropna(how="all")
    if close.shape[0] < 60:
        raise RuntimeError("Data terlalu sedikit dari yfinance.")
    return close


def to_monthly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Return sederhana bulanan dari harga penutupan akhir bulan."""
    m = prices.resample("ME").last().dropna(how="any")
    return m.pct_change().dropna()
