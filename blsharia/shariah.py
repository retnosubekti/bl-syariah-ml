"""Penyesuaian syariah (mengacu pada kerangka BL-SZP, Subekti et al., 2022):
zakat atas kekayaan (2,5% per tahun bila mencapai nisab dan haul) dan purifikasi
pendapatan non-halal. Short selling tidak diizinkan (long-only) dan sukuk menjadi aset bebas risiko.
"""
from __future__ import annotations

import numpy as np

ZAKAT_RATE = 0.025          # 2,5% per tahun
NISAB_GOLD_GRAMS = 85       # nisab emas (gram); nilai rupiah diinput pengguna


def monthly_shift(n_assets, zakat_rate=ZAKAT_RATE, purification=None, apply=True):
    """Pengurang return bulanan per aset: zakat/12 + purifikasi_i/12."""
    if not apply:
        return np.zeros(n_assets)
    pur = np.zeros(n_assets) if purification is None else np.asarray(purification, float)
    return np.full(n_assets, zakat_rate / 12.0) + pur / 12.0


def net_portfolio_returns(gross_ret, weights_prev, zakat_rate=ZAKAT_RATE, purification=None,
                          apply=True):
    """Return portofolio bersih satu bulan = gross - zakat/12 - sum(w_i * purif_i)/12."""
    if not apply:
        return gross_ret
    pur = 0.0 if purification is None else float(np.dot(weights_prev, purification))
    return gross_ret - zakat_rate / 12.0 - pur / 12.0


def nisab_reached(wealth_idr, gold_price_per_gram_idr):
    return wealth_idr >= NISAB_GOLD_GRAMS * gold_price_per_gram_idr


def zakat_due(wealth_idr, gold_price_per_gram_idr, rate=ZAKAT_RATE, haul_met=True):
    if haul_met and nisab_reached(wealth_idr, gold_price_per_gram_idr):
        return rate * wealth_idr
    return 0.0
