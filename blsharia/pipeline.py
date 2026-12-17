"""Perakit tingkat-tinggi: dipakai bersama oleh aplikasi Streamlit dan skrip studi kasus."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest as bt
from . import blm, forecast, shariah


def build_sources(ret, ma_ks=(3,), use_rf=True, use_xgb=True, min_train=36, retrain_every=3,
                  seed=0, rf_params=None, xgb_params=None, progress=None):
    """Hasilkan {nama: (pred, sd)} untuk MA-k (satu atau lebih k), RF, XGB."""
    src = {}
    for k in ma_ks:
        src[f"MA-{k}"] = forecast.ma_k_forecast(ret, int(k))
    if use_rf:
        if progress: progress("Melatih Random Forest (walk-forward)...")
        src["RF"] = forecast.walk_forward_ml(ret, "rf", min_train, retrain_every, seed, rf_params)
    if use_xgb:
        if progress: progress("Melatih XGBoost (walk-forward)...")
        src["XGB"] = forecast.walk_forward_ml(ret, "xgb", min_train, retrain_every, seed, xgb_params)
    return src


def subjective_views(table: pd.DataFrame, assets, pi_monthly, shift_monthly):
    """Konversi tabel views subjektif menjadi Views.

    Kolom tabel: Aktif, Tipe ('Absolut'|'Relatif'), Aset A, Aset B,
    Return (%/tahun), Keyakinan (%).
    Absolut: return aset A = X %/tahun (bruto, sebelum zakat/purifikasi).
    Relatif: aset A mengungguli aset B sebesar X %/tahun.
    """
    n = len(assets)
    V = blm.Views()
    for _, r in table.iterrows():
        if not bool(r.get("Aktif", True)):
            continue
        a = r["Aset A"]
        if a not in assets:
            continue
        ia = assets.index(a)
        conf = float(r["Keyakinan (%)"]) / 100.0
        x = float(r["Return (%/tahun)"]) / 100.0 / 12.0
        p = np.zeros(n)
        if r["Tipe"] == "Absolut":
            p[ia] = 1
            V.add(f"Subjektif: {a} = {r['Return (%/tahun)']}%/th", p, x - shift_monthly[ia], conf=conf)
        else:
            b = r.get("Aset B")
            if b not in assets or b == a:
                continue
            ib = assets.index(b)
            p[ia], p[ib] = 1, -1
            V.add(f"Subjektif: {a} - {b} = {r['Return (%/tahun)']}%/th", p,
                  x - (shift_monthly[ia] - shift_monthly[ib]), conf=conf)
    return V


def feeling_to_table(assets, feelings, confidence, pi_annual, step_pct=2.0):
    """Mode 'feeling cepat': skala -5..+5 per aset -> view absolut = pi + feeling*step."""
    rows = []
    for a in assets:
        f = feelings.get(a, 0)
        if f == 0:
            continue
        rows.append({"Aktif": True, "Tipe": "Absolut", "Aset A": a, "Aset B": None,
                     "Return (%/tahun)": round(pi_annual[a] * 100 + f * step_pct, 3),
                     "Keyakinan (%)": confidence.get(a, 50)})
    cols = ["Aktif", "Tipe", "Aset A", "Aset B", "Return (%/tahun)", "Keyakinan (%)"]
    return pd.DataFrame(rows, columns=cols)


def portfolio_today(ret, cfg: bt.Config, w_mkt, selected: dict, subj: blm.Views | None = None,
                    date_i=None):
    """Posterior dan bobot optimal pada tanggal date_i (default: terakhir).

    selected: {nama: (pred, sd)} sumber ramalan yang dipakai sebagai views (digabung bersama
    views subjektif). Mengembalikan dict hasil termasuk tabel perbandingan per sumber."""
    assets = list(ret.columns)
    n = len(assets)
    i = len(ret) - 1 if date_i is None else date_i
    win = ret.iloc[max(0, i - cfg.cov_window + 1):i + 1]
    Sigma = bt.estimate_cov(win)
    w_mkt = np.asarray(w_mkt, float) / np.sum(w_mkt)
    pur = np.array([cfg.purification.get(a, 0.0) for a in assets])
    shift = shariah.monthly_shift(n, cfg.zakat_rate, pur, cfg.apply_sharia)
    pi = blm.implied_returns(Sigma, w_mkt, cfg.lam) - shift
    rf_m = (1 + cfg.rf_annual) ** (1 / 12) - 1

    def solve(V):
        if V is None or len(V) == 0:
            mu = pi
            P = q = Om = None
        else:
            P, q, Om = V.matrices(Sigma, cfg.tau, cfg.omega_mode, cfg.kappa)
            mu, _ = blm.posterior(pi, Sigma, P, q, Om, cfg.tau)
        w = blm.optimize(mu, Sigma, cfg.lam, cfg.w_max, cfg.objective, rf_m)
        return mu, w, (P, q, Om)

    per_source = {}
    all_views = blm.Views()
    forecasts = {}
    for name, (pred, sd) in selected.items():
        mu_hat = pred.iloc[i].to_numpy(); s = sd.iloc[i].to_numpy()
        if np.isnan(mu_hat).any() or np.isnan(s).any():
            continue
        forecasts[name] = pd.DataFrame({"Ramalan (%/bln)": mu_hat * 100, "SD galat (%/bln)": s * 100},
                                       index=assets)
        V = blm.views_from_forecast(mu_hat, s, assets, cfg.view_mode, tag=name, q_shift=shift)
        per_source[name] = solve(V)
        all_views.extend(V)
    if subj is not None and len(subj) > 0:
        per_source["Subjektif"] = solve(subj)
        all_views.extend(subj)
    mu_c, w_c, mats = solve(all_views)
    per_source["Gabungan semua views"] = (mu_c, w_c, mats)
    prior_w = blm.optimize(pi, Sigma, cfg.lam, cfg.w_max, cfg.objective, rf_m)

    weights = pd.DataFrame({"Bobot pasar (prior)": w_mkt, "Prior (optimal)": prior_w}, index=assets)
    mus = pd.DataFrame({"Prior pi (%/th)": pi * 12 * 100}, index=assets)
    for k, (mu, w, _) in per_source.items():
        weights[k] = w
        mus[f"{k} (%/th)"] = mu * 12 * 100
    return {"weights": weights, "mu": mus, "Sigma": pd.DataFrame(Sigma * 12, index=assets, columns=assets),
            "pi": pi, "forecasts": forecasts, "views": all_views, "matrices": mats,
            "date": ret.index[i]}
