"""Pembangkit ramalan return bulanan untuk views: MA-k, Random Forest, XGBoost.

Semua ramalan bersifat walk-forward. Ramalan pada tanggal t hanya memakai return sampai t
(fitur) dan target yang sudah terealisasi sebelum t. Tidak ada look-ahead.
Keluaran: (pred, sd) DataFrame berindeks t dengan kolom aset. pred[t] meramal return bulan t+1.
sd[t] adalah simpangan baku galat prediksi (dipakai untuk Omega).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURES = ["lag1", "lag2", "lag3", "mom6", "mom12", "vol6", "mkt1", "rel_mkt6"]


def make_panel(ret: pd.DataFrame) -> pd.DataFrame:
    """Panel (tanggal x aset) fitur dan target y = return bulan berikutnya."""
    mkt = ret.mean(axis=1)
    frames = []
    for a in ret.columns:
        r = ret[a]
        f = pd.DataFrame({
            "lag1": r,
            "lag2": r.shift(1),
            "lag3": r.shift(2),
            "mom6": r.rolling(6).sum(),
            "mom12": r.rolling(12).sum(),
            "vol6": r.rolling(6).std(),
            "mkt1": mkt,
            "rel_mkt6": r.rolling(6).sum() - mkt.rolling(6).sum(),
        })
        f["y"] = r.shift(-1)
        f["asset"] = a
        frames.append(f)
    return pd.concat(frames)


# ------------------------------------------------------------------ MA-k
def ma_k_forecast(ret: pd.DataFrame, k: int):
    """Ramalan = rata-rata k bulan terakhir. sd = sigma*sqrt(1+1/k), sigma dari max(k,12) bulan."""
    if k < 1:
        raise ValueError("k harus >= 1")
    pred = ret.rolling(k).mean()
    w = max(k, 12)
    sigma = ret.rolling(w, min_periods=min(w, 6)).std()
    sd = sigma * np.sqrt(1 + 1.0 / k)
    ok = pred.notna() & sd.notna()
    return pred.where(ok), sd.where(ok)


# ------------------------------------------------------------------ ML
def _fit_predict_rf(Xtr, ytr, Xte, seed, params):
    p = dict(n_estimators=200, max_depth=4, min_samples_leaf=5, max_features=0.6,
             random_state=seed, n_jobs=-1)
    p.update(params or {})
    m = RandomForestRegressor(**p).fit(Xtr, ytr)
    trees = np.stack([t.predict(Xte.to_numpy() if hasattr(Xte, "to_numpy") else Xte)
                      for t in m.estimators_])
    return trees.mean(0), trees.var(0)


def _fit_predict_xgb(Xtr, ytr, Xte, seed, params, n_bag=5):
    from xgboost import XGBRegressor

    p = dict(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
             colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, verbosity=0)
    p.update(params or {})
    preds = []
    for b in range(n_bag):
        m = XGBRegressor(random_state=seed + b, **p).fit(Xtr, ytr)
        preds.append(m.predict(Xte))
    preds = np.stack(preds)
    return preds.mean(0), preds.var(0)


def walk_forward_ml(ret: pd.DataFrame, model="rf", min_train=36, retrain_every=3,
                    seed=0, params=None, err_window=24):
    """Walk-forward panel (pooled) RF/XGB. Mengembalikan (pred, sd, last_fit_info)."""
    if model not in ("rf", "xgb"):
        raise ValueError("model harus 'rf' atau 'xgb'")
    panel = make_panel(ret)
    dates = list(ret.index)
    assets = list(ret.columns)
    pred = pd.DataFrame(np.nan, index=ret.index, columns=assets)
    sd = pd.DataFrame(np.nan, index=ret.index, columns=assets)
    fitted = None
    last_fit_i = -10**9
    err_hist = []  # galat realisasi (pooled) yang sudah diketahui
    for i, t in enumerate(dates):
        # galat prediksi bulan lalu menjadi diketahui pada t
        if i > 0 and not pred.iloc[i - 1].isna().all():
            e = (ret.iloc[i] - pred.iloc[i - 1]).to_numpy()
            err_hist.extend(e[~np.isnan(e)].tolist())
        train = panel[(panel.index < t)].dropna(subset=FEATURES + ["y"])
        ntr_dates = train.index.nunique()
        if ntr_dates < min_train:
            continue
        cur = panel[panel.index == t].dropna(subset=FEATURES)
        if cur.empty:
            continue
        if i - last_fit_i >= retrain_every or fitted is None:
            fitted = train
            last_fit_i = i
        Xtr, ytr = fitted[FEATURES], fitted["y"]
        Xte = cur[FEATURES]
        if model == "rf":
            mu, mvar = _fit_predict_rf(Xtr, ytr, Xte, seed, params)
        else:
            mu, mvar = _fit_predict_xgb(Xtr, ytr, Xte, seed, params)
        recent = err_hist[-err_window * len(assets):]
        if len(recent) >= 12:
            err_var = float(np.mean(np.square(recent)))
        else:
            err_var = float(np.var(ytr))
        s = np.sqrt(mvar + err_var)
        pred.loc[t, cur["asset"].to_numpy()] = mu
        sd.loc[t, cur["asset"].to_numpy()] = s
    return pred, sd


def forecast_metrics(pred: pd.DataFrame, ret: pd.DataFrame) -> dict:
    """RMSE, MAE, akurasi arah, dan IC (Spearman lintas-aset rata-rata). pred[t] vs ret[t+1]."""
    actual = ret.shift(-1)
    mask = pred.notna() & actual.notna()
    p, a = pred.where(mask), actual.where(mask)
    err = (p - a).to_numpy().ravel()
    err = err[~np.isnan(err)]
    if len(err) == 0:
        return {"RMSE": np.nan, "MAE": np.nan, "Akurasi arah": np.nan, "IC": np.nan, "N": 0}
    pa = p.to_numpy().ravel(); aa = a.to_numpy().ravel()
    ok = ~np.isnan(pa) & ~np.isnan(aa)
    hit = np.mean(np.sign(pa[ok]) == np.sign(aa[ok]))
    ics = []
    for t in p.index[mask.any(axis=1)]:
        r1, r2 = p.loc[t].dropna(), a.loc[t].dropna()
        if len(r1) >= 3:
            ics.append(r1.rank().corr(r2.rank()))
    return {"RMSE": float(np.sqrt(np.mean(err**2))), "MAE": float(np.mean(np.abs(err))),
            "Akurasi arah": float(hit), "IC": float(np.nanmean(ics)) if ics else np.nan,
            "N": int(ok.sum())}


def feature_importance(ret: pd.DataFrame, model="rf", seed=0, params=None) -> pd.Series:
    """Pentingnya fitur dari model yang dilatih pada seluruh data berlabel (hanya interpretasi)."""
    panel = make_panel(ret).dropna(subset=FEATURES + ["y"])
    if model == "rf":
        m = RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=5,
                                  max_features=0.6, random_state=seed, n_jobs=-1)
    else:
        from xgboost import XGBRegressor
        m = XGBRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=seed, n_jobs=2, verbosity=0)
    m.fit(panel[FEATURES], panel["y"])
    return pd.Series(m.feature_importances_, index=FEATURES).sort_values(ascending=False)
