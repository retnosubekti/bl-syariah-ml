"""Aplikasi web: Views Machine Learning untuk Portofolio Black-Litterman Saham Syariah Indonesia.
Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from blsharia import backtest as bt
from blsharia import blm, data, forecast, pipeline, shariah

st.set_page_config(page_title="ML Views untuk Black-Litterman Syariah", page_icon="📈", layout="wide")

# ------------------------------------------------------------------ SIDEBAR
st.sidebar.title("Pengaturan")
st.sidebar.subheader("1. Data")
src_choice = st.sidebar.radio("Sumber data", ["Simulasi (demo)", "Unggah CSV", "Yahoo Finance"],
                              help="Mode simulasi hanya untuk mencoba aplikasi. Hasilnya bukan hasil empiris.")
tick_default = ", ".join(data.DEFAULT_TICKERS)
tick_txt = st.sidebar.text_input("Kode saham (pisahkan koma, 4-5 saham)", tick_default)
tickers = [t.strip().upper() for t in tick_txt.split(",") if t.strip()]
c1, c2 = st.sidebar.columns(2)
start = c1.text_input("Mulai", "2016-01-01")
end = c2.text_input("Akhir", "2026-11-30")
upload = st.sidebar.file_uploader("CSV harga (kolom 1 = tanggal)", type="csv") if src_choice == "Unggah CSV" else None

st.sidebar.subheader("2. Parameter Black-Litterman")
lam = st.sidebar.number_input("Risk aversion (λ)", 0.5, 10.0, 2.5, 0.1)
tau = st.sidebar.number_input("τ", 0.001, 1.0, 0.05, 0.01, format="%.3f")
cov_window = st.sidebar.number_input("Jendela kovarians (bulan)", 12, 120, 36, 6)
w_max = st.sidebar.slider("Bobot maksimum per saham", 0.2, 1.0, 0.6, 0.05)
omega_mode_lbl = st.sidebar.selectbox("Ω untuk views ML/MA", ["Galat prediksi (τ·Var galat)", "He-Litterman (τ·PΣP′)"])
omega_mode = "forecast_error" if omega_mode_lbl.startswith("Galat") else "he_litterman"
kappa = st.sidebar.number_input("Pengali ketidakpastian Ω (κ)", 0.05, 20.0, 1.0, 0.05,
                                help="κ besar = views lebih diragukan (pengaruh kecil). κ kecil = views lebih berpengaruh.")
view_mode_lbl = st.sidebar.selectbox("Bentuk views ML/MA", ["Absolut (satu view per saham)", "Relatif (terbaik vs terburuk)"])
view_mode = "absolute" if view_mode_lbl.startswith("Absolut") else "relative_rank"
objective = st.sidebar.selectbox("Tujuan optimisasi", ["utility", "max_sharpe"],
                                 format_func=lambda x: "Utilitas rata-varians" if x == "utility" else "Maksimum Sharpe")
cost_bps = st.sidebar.number_input("Biaya transaksi (bps per turnover)", 0.0, 100.0, 10.0, 1.0)
rf_annual = st.sidebar.number_input("Imbal hasil sukuk / bebas risiko (%/tahun)", 0.0, 20.0, 6.5, 0.1,
                                    help="Isi dengan imbal hasil SBSN/sukuk periode Anda. 6,5% hanyalah nilai awal contoh.") / 100

st.sidebar.subheader("3. Penyesuaian syariah")
apply_sh = st.sidebar.checkbox("Terapkan zakat dan purifikasi", True)
zakat_rate = st.sidebar.number_input("Tarif zakat (%/tahun)", 0.0, 10.0, 2.5, 0.1) / 100
purif = {}
with st.sidebar.expander("Purifikasi per saham (% dari nilai/tahun)"):
    for t in tickers:
        purif[t] = st.number_input(f"{t}", 0.0, 10.0, 0.0, 0.05, key=f"pur_{t}") / 100

st.sidebar.subheader("4. Model views")
ma_txt = st.sidebar.text_input("Nilai k untuk MA-k (pisahkan koma)", "3, 6, 12",
                               help="Rata-rata bergerak k bulan terakhir sebagai ramalan return bulan depan.")
try:
    ma_ks = sorted({int(x) for x in ma_txt.replace(";", ",").split(",") if x.strip()})
    assert all(1 <= k <= 60 for k in ma_ks)
except Exception:
    st.sidebar.error("k harus bilangan bulat 1-60.")
    ma_ks = [3]
use_rf = st.sidebar.checkbox("Random Forest", True)
use_xgb = st.sidebar.checkbox("XGBoost", True)
min_train = st.sidebar.number_input("Minimum bulan latih", 24, 96, 36, 6)
retrain_every = st.sidebar.number_input("Latih ulang tiap (bulan)", 1, 12, 3, 1)
seed = st.sidebar.number_input("Seed", 0, 9999, 0, 1)
with st.sidebar.expander("Hiperparameter"):
    rf_trees = st.number_input("RF: n_estimators", 50, 1000, 200, 50)
    rf_depth = st.number_input("RF: max_depth", 2, 12, 4, 1)
    xgb_trees = st.number_input("XGB: n_estimators", 50, 800, 150, 50)
    xgb_depth = st.number_input("XGB: max_depth", 1, 8, 2, 1)
    xgb_lr = st.number_input("XGB: learning_rate", 0.01, 0.5, 0.05, 0.01)


# ------------------------------------------------------------------ DATA
@st.cache_data(show_spinner="Memuat data...")
def load_prices(kind, tickers_t, start, end, upload_bytes):
    if kind == "Simulasi (demo)":
        return data.simulate_prices(list(tickers_t), start, end), None
    if kind == "Unggah CSV":
        if upload_bytes is None:
            return None, "Unggah berkas CSV terlebih dahulu."
        return data.load_csv(io.BytesIO(upload_bytes)), None
    try:
        return data.fetch_yfinance(list(tickers_t), start, end), None
    except Exception as e:  # jaringan/ticker
        return None, f"Gagal mengambil data Yahoo Finance: {e}. Gunakan opsi Unggah CSV."


prices, err = load_prices(src_choice, tuple(tickers), start, end, upload.getvalue() if upload else None)
st.title("Views Machine Learning untuk Portofolio Black-Litterman Saham Syariah")
if src_choice == "Simulasi (demo)":
    st.warning("**DATA SIMULASI.** Hasil di bawah hanya demonstrasi teknis. Jangan dikutip sebagai temuan empiris. "
               "Pilih *Unggah CSV* atau *Yahoo Finance* untuk data pasar nyata.")
if err or prices is None:
    st.error(err or "Data tidak tersedia.")
    st.stop()
if upload is not None or src_choice == "Unggah CSV":
    tickers = [c for c in prices.columns]
    purif = {t: purif.get(t, 0.0) for t in tickers}
prices = prices[[c for c in tickers if c in prices.columns]].dropna(how="all")
ret = data.to_monthly_returns(prices)
assets = list(ret.columns)
if len(assets) < 2 or len(ret) < 24:
    st.error("Butuh minimal 2 saham dan 24 bulan data."); st.stop()
if len(assets) > 8:
    st.warning("Aplikasi dirancang untuk 4-5 saham. Lebih dari itu bisa lambat.")

cfg = bt.Config(lam=lam, tau=tau, cov_window=int(cov_window), w_max=w_max, kappa=kappa, omega_mode=omega_mode,
                view_mode=view_mode, cost_bps=cost_bps, apply_sharia=apply_sh, zakat_rate=zakat_rate,
                purification=purif, rf_annual=rf_annual, objective=objective)

# Bobot pasar
with st.expander("Bobot pasar untuk prior ekuilibrium (kapitalisasi pasar)", expanded=False):
    wm_mode = st.radio("Bobot", ["Sama rata", "Input manual (kapitalisasi pasar)"], horizontal=True)
    if wm_mode == "Sama rata":
        w_mkt = np.full(len(assets), 1 / len(assets))
    else:
        mc = st.data_editor(pd.DataFrame({"Saham": assets, "Kapitalisasi pasar (T Rp)": 1.0}),
                            hide_index=True, key="mcap")
        w_mkt = mc["Kapitalisasi pasar (T Rp)"].to_numpy(float)
        w_mkt = w_mkt / w_mkt.sum()
    st.caption("Untuk publikasi, isi dengan kapitalisasi free-float pada tanggal rebalancing.")


# ------------------------------------------------------------------ SUMBER VIEWS (cache di session)
def sig():
    return (src_choice, tuple(assets), start, end, tuple(ma_ks), use_rf, use_xgb, int(min_train),
            int(retrain_every), int(seed), rf_trees, rf_depth, xgb_trees, xgb_depth, xgb_lr, len(ret))


@st.cache_data(show_spinner="Melatih model walk-forward (RF/XGBoost)...", max_entries=4)
def compute_sources(_ret, key):
    return pipeline.build_sources(
        _ret, ma_ks=ma_ks, use_rf=use_rf, use_xgb=use_xgb, min_train=int(min_train),
        retrain_every=int(retrain_every), seed=int(seed),
        rf_params={"n_estimators": int(rf_trees), "max_depth": int(rf_depth)},
        xgb_params={"n_estimators": int(xgb_trees), "max_depth": int(xgb_depth), "learning_rate": float(xgb_lr)})


sources = compute_sources(ret, sig())

tabs = st.tabs(["① Data", "② Views", "③ Portofolio BL", "④ Backtest", "⑤ Studi kasus & ekspor", "⑥ Metodologi"])

# ------------------------------------------------------------------ TAB 1
with tabs[0]:
    st.subheader("Harga dan return bulanan")
    norm = prices.resample("ME").last().dropna(how="any")
    norm = norm / norm.iloc[0] * 100
    st.plotly_chart(px.line(norm, labels={"value": "Indeks (awal = 100)", "index": ""}), use_container_width=True)
    a, b = st.columns(2)
    stats_df = pd.DataFrame({"Rata-rata (%/th)": ret.mean() * 12 * 100, "Vol (%/th)": ret.std() * np.sqrt(12) * 100,
                             "Skewness": ret.skew(), "Kurtosis": ret.kurt(), "Bulan": ret.count()})
    a.dataframe(stats_df.round(2), use_container_width=True)
    b.plotly_chart(px.imshow(ret.corr().round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                             title="Korelasi return bulanan"), use_container_width=True)
    st.caption(f"{ret.shape[0]} bulan: {ret.index[0].date()} s.d. {ret.index[-1].date()}.")

# ------------------------------------------------------------------ TAB 2
with tabs[1]:
    st.subheader("Sumber views")
    sub1, sub2, sub3 = st.tabs(["Subjektif (feeling Anda)", "Moving average MA-k", "Machine learning (RF, XGBoost)"])
    pi_ann = pd.Series(blm.implied_returns(bt.estimate_cov(ret.iloc[-int(cov_window):]), w_mkt, lam) * 12, index=assets)

    with sub1:
        st.markdown("Masukkan pandangan Anda. **Keyakinan** 0-100% mengatur seberapa besar view memengaruhi hasil "
                    "(metode Idzorek: 100% = view dipenuhi penuh, ≈0% = diabaikan).")
        mode = st.radio("Cara input", ["Feeling cepat (slider)", "Tabel detail (absolut / relatif)"], horizontal=True)
        if "subj_table" not in st.session_state or st.session_state.get("subj_assets") != assets:
            st.session_state.subj_table = pd.DataFrame(
                [{"Aktif": True, "Tipe": "Absolut", "Aset A": assets[0], "Aset B": None,
                  "Return (%/tahun)": 10.0, "Keyakinan (%)": 50}])
            st.session_state.subj_assets = assets
        if mode.startswith("Feeling"):
            step = st.number_input("Satu langkah feeling = berapa %/tahun di atas/bawah prior", 0.5, 10.0, 2.0, 0.5)
            feel, conf = {}, {}
            cols = st.columns(len(assets))
            for c, a_ in zip(cols, assets):
                feel[a_] = c.slider(f"{a_}", -5, 5, 0, key=f"fe_{a_}", help="-5 sangat bearish ... +5 sangat bullish")
                conf[a_] = c.slider("Keyakinan %", 5, 100, 50, 5, key=f"fc_{a_}")
            subj_table = pipeline.feeling_to_table(assets, feel, conf, pi_ann.to_dict(), step)
            st.dataframe(subj_table, use_container_width=True, hide_index=True)
        else:
            subj_table = st.data_editor(
                st.session_state.subj_table, num_rows="dynamic", use_container_width=True, hide_index=True, key="subj_ed",
                column_config={"Aktif": st.column_config.CheckboxColumn(),
                               "Tipe": st.column_config.SelectboxColumn(options=["Absolut", "Relatif"]),
                               "Aset A": st.column_config.SelectboxColumn(options=assets),
                               "Aset B": st.column_config.SelectboxColumn(options=assets, help="Hanya untuk view relatif"),
                               "Return (%/tahun)": st.column_config.NumberColumn(format="%.2f"),
                               "Keyakinan (%)": st.column_config.NumberColumn(min_value=1, max_value=100, step=1)})
            st.caption("Absolut: return Aset A = X%/tahun. Relatif: Aset A mengungguli Aset B sebesar X%/tahun.")
        n_a = len(assets)
        pur_arr = np.array([purif.get(a_, 0.0) for a_ in assets])
        shift = shariah.monthly_shift(n_a, zakat_rate, pur_arr, apply_sh)
        subj_views = pipeline.subjective_views(subj_table, assets, None, shift) if len(subj_table) else blm.Views()
        st.session_state["subj_views"] = subj_views
        st.write(f"Prior (π) setelah zakat/purifikasi, %/tahun: " +
                 ", ".join(f"{a_}: {(pi_ann[a_] - shift[i] * 12) * 100:.1f}" for i, a_ in enumerate(assets)))
        st.info(f"{len(subj_views)} view subjektif aktif.")

    with sub2:
        st.markdown("Ramalan return bulan depan = rata-rata **k bulan terakhir**. Ubah nilai k di sidebar.")
        ma_names = [n for n in sources if n.startswith("MA-")]
        rows = {}
        for n_ in ma_names:
            p, s = sources[n_]
            rows[n_] = p.iloc[-1] * 100
        st.dataframe(pd.DataFrame(rows).round(2).rename_axis("Ramalan bulan depan (%)"), use_container_width=True)
        acc = pd.DataFrame({n_: forecast.forecast_metrics(sources[n_][0], ret) for n_ in ma_names}).T
        st.markdown("**Akurasi historis ramalan**")
        st.dataframe(acc.round(4), use_container_width=True)
        n_pick = st.selectbox("Lihat deret ramalan vs realisasi", ma_names)
        sel_a = st.selectbox("Saham", assets, key="ma_asset")
        dfp = pd.DataFrame({"Ramalan": sources[n_pick][0][sel_a], "Realisasi (bulan berikut)": ret[sel_a].shift(-1)}).dropna()
        st.plotly_chart(px.line(dfp * 100, labels={"value": "%", "index": ""}), use_container_width=True)

    with sub3:
        ml_names = [n for n in sources if n in ("RF", "XGB")]
        if not ml_names:
            st.info("Aktifkan Random Forest atau XGBoost di sidebar.")
        for n_ in ml_names:
            p, s = sources[n_]
            st.markdown(f"#### {'Random Forest' if n_ == 'RF' else 'XGBoost'}")
            ca, cb = st.columns(2)
            last = pd.DataFrame({"Ramalan (%/bln)": p.iloc[-1] * 100, "SD galat (%/bln)": s.iloc[-1] * 100}).round(3)
            ca.dataframe(last, use_container_width=True)
            fi = forecast.feature_importance(ret, "rf" if n_ == "RF" else "xgb", seed=int(seed))
            cb.plotly_chart(px.bar(fi[::-1], orientation="h", labels={"value": "Importance", "index": ""},
                                   title="Pentingnya fitur"), use_container_width=True)
            st.dataframe(pd.DataFrame({n_: forecast.forecast_metrics(p, ret)}).T.round(4), use_container_width=True)
        st.caption("Fitur: lag 1-3, momentum 6 dan 12 bulan, volatilitas 6 bulan, return pasar, return relatif. "
                   "Model panel (semua saham dipooling) dilatih ulang walk-forward tanpa look-ahead.")

# ------------------------------------------------------------------ TAB 3
with tabs[2]:
    st.subheader("Posterior Black-Litterman dan bobot optimal (hari ini)")
    choices = st.multiselect("Sumber views yang dipakai", list(sources) + ["Subjektif"],
                             default=[n for n in sources if n in ("RF", "XGB")] + (["Subjektif"] if len(st.session_state.get("subj_views", blm.Views())) else []))
    sel = {k: v for k, v in sources.items() if k in choices}
    subj_v = st.session_state.get("subj_views") if "Subjektif" in choices else None
    out = pipeline.portfolio_today(ret, cfg, w_mkt, sel, subj_v)
    st.caption(f"Tanggal basis: {out['date'].date()}. Return di tabel dalam %/tahun, setelah zakat/purifikasi bila diaktifkan.")
    W = out["weights"]
    fig = go.Figure()
    for col in W.columns:
        fig.add_bar(name=col, x=W.index, y=W[col] * 100)
    fig.update_layout(barmode="group", yaxis_title="Bobot (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe((W * 100).round(2).rename_axis("Bobot (%)"), use_container_width=True)
    st.dataframe(out["mu"].round(2), use_container_width=True)
    for k, df in out["forecasts"].items():
        with st.expander(f"Ramalan {k} yang menjadi view"):
            st.dataframe(df.round(3))
    if out["matrices"][0] is not None:
        with st.expander("Matriks P, q, Ω (gabungan)"):
            P_, q_, Om_ = out["matrices"]
            names = out["views"].names
            st.write("**P**"); st.dataframe(pd.DataFrame(P_, index=names, columns=assets))
            st.write("**q** (bulanan)"); st.dataframe(pd.DataFrame({"q": q_}, index=names))
            st.write("**Ω** (diagonal)"); st.dataframe(pd.DataFrame({"Ω_kk": np.diag(Om_)}, index=names))
    st.download_button("Unduh bobot (CSV)", W.to_csv().encode(), "bobot_hari_ini.csv")

# ------------------------------------------------------------------ TAB 4
with tabs[3]:
    st.subheader("Backtest walk-forward")
    st.caption("Rebalancing bulanan, kovarians Ledoit-Wolf, long-only, biaya transaksi dan penyesuaian syariah "
               "sesuai sidebar. Views subjektif tidak ikut karena bersifat pandangan saat ini.")
    bt_names = st.multiselect("Strategi berbasis views", list(sources), default=list(sources))
    if st.button("Jalankan backtest", type="primary") or "bt_res" in st.session_state:
        if st.session_state.get("bt_key") != (sig(), tuple(bt_names), str(cfg)) or "bt_res" not in st.session_state:
            with st.spinner("Menjalankan backtest..."):
                rets, wd = bt.run_backtest(ret, {k: sources[k] for k in bt_names}, cfg, w_mkt)
            st.session_state.update(bt_res=(rets, wd), bt_key=(sig(), tuple(bt_names), str(cfg)))
        rets, wd = st.session_state.bt_res
        wealth = (1 + rets).cumprod()
        st.plotly_chart(px.line(wealth, labels={"value": "Kekayaan (awal=1)", "index": ""}), use_container_width=True)
        perf = bt.performance(rets, wd, rf_annual)
        st.dataframe(perf.round(3), use_container_width=True)
        jk = {c: dict(zip(["z", "p-value"], bt.jobson_korkie(rets[c], rets["EW"]))) for c in rets.columns if c != "EW"}
        st.markdown("**Uji Jobson-Korkie (Memmel) selisih Sharpe terhadap EW**")
        st.dataframe(pd.DataFrame(jk).T.round(4), use_container_width=True)
        pick = st.selectbox("Bobot dari strategi", list(wd))
        st.plotly_chart(px.area(wd[pick] * 100, labels={"value": "Bobot (%)", "index": ""}), use_container_width=True)
        st.download_button("Unduh kinerja (CSV)", perf.to_csv().encode(), "kinerja_backtest.csv")
        if src_choice == "Simulasi (demo)":
            st.warning("Hasil ini dari data simulasi.")

# ------------------------------------------------------------------ TAB 5
with tabs[4]:
    st.subheader("Studi kasus saham syariah Indonesia")
    st.markdown(
        "**Langkah menjalankan untuk naskah:**\n"
        "1. Pastikan 4-5 saham tercantum pada Daftar Efek Syariah (OJK) selama periode sampel, dan catat tanggal pengecekan.\n"
        "2. Ambil harga penutupan disesuaikan (dividen dan aksi korporasi) dari sumber data resmi Anda. Simpan sebagai CSV lebar "
        "(tanggal, satu kolom per saham), lalu unggah. Mode Yahoo Finance dapat gagal pada jaringan tertentu.\n"
        "3. Isi kapitalisasi pasar, imbal hasil sukuk, dan persentase purifikasi dari laporan keuangan masing-masing emiten.\n"
        "4. Jalankan tab Backtest, lalu unduh paket hasil di bawah.\n\n"
        "Skrip baris perintah setara tersedia: `python case_study.py --source csv --csv data/harga.csv`.")
    if st.button("Siapkan paket hasil (ZIP)"):
        rets, wd = bt.run_backtest(ret, sources, cfg, w_mkt)
        perf = bt.performance(rets, wd, rf_annual)
        acc = pd.DataFrame({k: forecast.forecast_metrics(p, ret) for k, (p, _) in sources.items()}).T
        buf = io.BytesIO()
        pre = "SIMULASI_" if src_choice == "Simulasi (demo)" else ""
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr(f"{pre}kinerja_backtest.csv", perf.round(4).to_csv())
            z.writestr(f"{pre}akurasi_ramalan.csv", acc.round(4).to_csv())
            z.writestr(f"{pre}return_bulanan.csv", ret.to_csv())
            z.writestr(f"{pre}return_strategi.csv", rets.to_csv())
            for k, df in wd.items():
                z.writestr(f"{pre}bobot_{k}.csv", df.round(4).to_csv())
            z.writestr("parameter.txt", str(cfg))
        st.download_button("Unduh ZIP", buf.getvalue(), f"{pre}hasil_studi_kasus.zip", "application/zip")

# ------------------------------------------------------------------ TAB 6
with tabs[5]:
    st.subheader("Metodologi ringkas")
    st.markdown(r"""
**Prior ekuilibrium.** $\pi=\lambda\Sigma w_{mkt}$, dengan $\Sigma$ dari estimator Ledoit-Wolf pada jendela bergulir.

**Posterior.** $\mu_{BL}=\pi+\tau\Sigma P^\top(P\tau\Sigma P^\top+\Omega)^{-1}(q-P\pi)$.

**Views.** Subjektif memakai keyakinan $c$ (Idzorek): $\omega_k=\frac{1-c}{c}\,p_k\tau\Sigma p_k^\top$.
Views MA-k, Random Forest, dan XGBoost memakai ramalan return bulan depan sebagai $q$, dan
$\Omega_{kk}=\kappa\,\tau\,\mathrm{Var}(\text{galat prediksi})$ (atau He-Litterman).

**MA-k.** $\hat r_{t+1}=\frac1k\sum_{j=0}^{k-1}r_{t-j}$, galat baku $\sigma\sqrt{1+1/k}$.

**ML walk-forward.** Model panel dilatih hanya dengan baris yang targetnya sudah terealisasi sebelum tanggal ramalan.
Ketidakpastian = variansi antar-pohon (RF) atau antar-bag (XGBoost) ditambah varians galat luar-sampel terakhir.

**Syariah.** Return dikurangi zakat ($2{,}5\%/12$ per bulan) dan purifikasi per saham pada prior, views, dan return
backtest. Tanpa short selling. Sukuk sebagai aset bebas risiko.

**Batasan.** Ramalan return bulanan sangat bising, sehingga views ML cenderung lemah. Hasil tergantung periode,
pemilihan saham, dan hiperparameter. Aplikasi ini adalah alat riset, bukan nasihat investasi.
""")
