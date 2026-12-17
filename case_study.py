"""Studi kasus: 4-5 saham syariah Indonesia, MA-k vs Random Forest vs XGBoost dalam Black-Litterman.

Pemakaian:
  python case_study.py --source yfinance --start 2016-01-01 --end 2026-11-30
  python case_study.py --source csv --csv data/harga.csv
  python case_study.py --source simulated      # HANYA demo teknis, bukan hasil empiris
Keluaran di folder outputs/ (CSV + PNG).
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from blsharia import backtest as bt
from blsharia import data, forecast, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["yfinance", "csv", "simulated"], default="yfinance")
    ap.add_argument("--csv")
    ap.add_argument("--tickers", default=",".join(data.DEFAULT_TICKERS))
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--k", default="3,6,12", help="daftar k untuk MA-k")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--min-train", type=int, default=36)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tickers = a.tickers.split(",")

    label = a.source
    if a.source == "yfinance":
        prices = data.fetch_yfinance(tickers, a.start, a.end)
    elif a.source == "csv":
        prices = data.load_csv(a.csv)
    else:
        prices = data.simulate_prices(tickers, a.start, a.end)
        print("PERINGATAN: data SIMULASI. Bukan hasil empiris.", file=sys.stderr)
    ret = data.to_monthly_returns(prices)
    print(f"Data: {ret.shape[0]} bulan, {ret.shape[1]} aset, {ret.index[0].date()} s.d. {ret.index[-1].date()}")

    ks = [int(x) for x in a.k.split(",")]
    src = pipeline.build_sources(ret, ma_ks=ks, min_train=a.min_train, progress=print)
    cfg = bt.Config()
    rets, w = bt.run_backtest(ret, src, cfg)
    perf = bt.performance(rets, w, cfg.rf_annual)
    acc = pd.DataFrame({k: forecast.forecast_metrics(p, ret) for k, (p, _) in src.items()}).T
    jk = {}
    for c in rets.columns:
        if c != "EW":
            z, p = bt.jobson_korkie(rets[c], rets["EW"])
            jk[c] = {"z (vs EW)": z, "p-value": p}
    jk = pd.DataFrame(jk).T

    tag = "SIMULASI_" if label == "simulated" else ""
    perf.round(3).to_csv(f"{a.out}/{tag}kinerja_backtest.csv")
    acc.round(4).to_csv(f"{a.out}/{tag}akurasi_ramalan.csv")
    jk.round(4).to_csv(f"{a.out}/{tag}uji_jobson_korkie.csv")
    ret.to_csv(f"{a.out}/{tag}return_bulanan.csv")
    for k, df in w.items():
        df.round(4).to_csv(f"{a.out}/{tag}bobot_{k}.csv")

    wealth = (1 + rets).cumprod()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    wealth.plot(ax=ax)
    ax.set_title("Kekayaan kumulatif" + (" (DATA SIMULASI)" if label == "simulated" else ""))
    ax.set_ylabel("Kekayaan (awal = 1)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/{tag}kekayaan_kumulatif.png", dpi=160)
    print("\nKinerja:\n", perf.round(3).to_string())
    print("\nAkurasi ramalan:\n", acc.round(4).to_string())
    print("\nJobson-Korkie:\n", jk.round(4).to_string())


if __name__ == "__main__":
    main()
