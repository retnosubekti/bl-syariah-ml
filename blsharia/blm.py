"""Mesin Black-Litterman: prior ekuilibrium, views (P, q, Omega), posterior, optimisasi."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


def implied_returns(Sigma, w_mkt, lam):
    """pi = lambda * Sigma * w_mkt (reverse optimization)."""
    return lam * np.asarray(Sigma) @ np.asarray(w_mkt)


def posterior(pi, Sigma, P, q, Omega, tau):
    """mu_BL = pi + tau Sigma P' (P tau Sigma P' + Omega)^-1 (q - P pi).
    Mengembalikan (mu_BL, Sigma_BL) dengan Sigma_BL = Sigma + M."""
    Sigma = np.asarray(Sigma, float)
    pi = np.asarray(pi, float)
    if P is None or len(P) == 0:
        return pi.copy(), Sigma + tau * Sigma
    P = np.atleast_2d(P)
    q = np.asarray(q, float)
    Omega = np.atleast_2d(Omega)
    ts = tau * Sigma
    A = P @ ts @ P.T + Omega
    K = ts @ P.T @ np.linalg.inv(A)
    mu = pi + K @ (q - P @ pi)
    M = ts - K @ P @ ts
    return mu, Sigma + M


def omega_idzorek(P, Sigma, tau, conf):
    """Omega diagonal dari tingkat keyakinan c in (0,1]: omega_k = ((1-c)/c) p_k tau Sigma p_k'.
    c -> 1 memberi kepastian penuh (omega ~ 0); c -> 0 membuat view diabaikan."""
    P = np.atleast_2d(P)
    c = np.clip(np.asarray(conf, float), 1e-3, 1 - 1e-6)
    base = np.einsum("ij,jk,ik->i", P, tau * np.asarray(Sigma), P)
    return np.diag(((1 - c) / c) * base)


def omega_he_litterman(P, Sigma, tau, scale=1.0):
    """Omega = scale * diag(P tau Sigma P')."""
    P = np.atleast_2d(P)
    base = np.einsum("ij,jk,ik->i", P, tau * np.asarray(Sigma), P)
    return np.diag(scale * base)


def omega_forecast_error(P, err_var_assets, tau, kappa=1.0):
    """Omega = kappa * tau * diag(P diag(err_var) P').
    Varians galat prediksi dikalikan tau agar skalanya konsisten dengan tau*Sigma pada prior."""
    P = np.atleast_2d(P)
    ev = np.asarray(err_var_assets, float)
    base = (P**2) @ ev
    return np.diag(kappa * tau * base)


@dataclass
class Views:
    """Kumpulan views. Tiap baris: P (1 x n), q, dan salah satu dari conf / err_var."""
    names: list = field(default_factory=list)
    P: list = field(default_factory=list)
    q: list = field(default_factory=list)
    conf: list = field(default_factory=list)      # keyakinan Idzorek, None jika tak dipakai
    err_var: list = field(default_factory=list)   # varians galat per aset (vektor) atau None

    def add(self, name, p_row, q, conf=None, err_var=None):
        self.names.append(name)
        self.P.append(np.asarray(p_row, float))
        self.q.append(float(q))
        self.conf.append(conf)
        self.err_var.append(None if err_var is None else np.asarray(err_var, float))

    def __len__(self):
        return len(self.q)

    def extend(self, other: "Views"):
        for i in range(len(other)):
            self.add(other.names[i], other.P[i], other.q[i], other.conf[i], other.err_var[i])

    def matrices(self, Sigma, tau, omega_mode="forecast_error", kappa=1.0):
        """Kembalikan (P, q, Omega). Views dengan conf memakai Idzorek; lainnya sesuai omega_mode."""
        if len(self) == 0:
            return None, None, None
        P = np.vstack(self.P)
        q = np.array(self.q)
        diag = np.zeros(len(self))
        for k in range(len(self)):
            pk = P[k:k + 1]
            if self.conf[k] is not None:
                diag[k] = omega_idzorek(pk, Sigma, tau, [self.conf[k]])[0, 0]
            elif omega_mode == "forecast_error" and self.err_var[k] is not None:
                diag[k] = omega_forecast_error(pk, self.err_var[k], tau, kappa)[0, 0]
            else:
                diag[k] = omega_he_litterman(pk, Sigma, tau, kappa)[0, 0]
        return P, q, np.diag(np.maximum(diag, 1e-12))


def views_from_forecast(mu_hat, err_sd, assets, mode="absolute", tag="ML", q_shift=None):
    """Ubah ramalan return (per aset) menjadi Views.
    mode='absolute': satu view per aset. mode='relative_rank': aset terbaik > terburuk.
    q_shift: vektor penyesuaian (mis. zakat + purifikasi) yang dikurangkan dari q absolut."""
    mu_hat = np.asarray(mu_hat, float)
    ev = np.asarray(err_sd, float) ** 2
    n = len(assets)
    V = Views()
    shift = np.zeros(n) if q_shift is None else np.asarray(q_shift, float)
    if mode == "absolute":
        for i in range(n):
            p = np.zeros(n); p[i] = 1
            V.add(f"{tag}: {assets[i]}", p, mu_hat[i] - shift[i], err_var=ev)
    elif mode == "relative_rank":
        hi, lo = int(np.argmax(mu_hat)), int(np.argmin(mu_hat))
        if hi == lo:
            return V
        p = np.zeros(n); p[hi] = 1; p[lo] = -1
        V.add(f"{tag}: {assets[hi]} > {assets[lo]}", p,
              (mu_hat[hi] - shift[hi]) - (mu_hat[lo] - shift[lo]), err_var=ev)
    else:
        raise ValueError("mode harus 'absolute' atau 'relative_rank'")
    return V


def optimize(mu, Sigma, lam=2.5, w_max=1.0, objective="utility", rf=0.0, long_only=True):
    """Portofolio dengan budget 1. objective: 'utility' (max w'mu - lam/2 w'Sw) atau 'max_sharpe'."""
    mu = np.asarray(mu, float)
    Sigma = np.asarray(Sigma, float)
    n = len(mu)
    w_max = max(w_max, 1.0 / n + 1e-9)
    lo = 0.0 if long_only else -1.0
    bounds = [(lo, w_max)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    w0 = np.full(n, 1.0 / n)
    if objective == "utility":
        f = lambda w: -(w @ mu - 0.5 * lam * w @ Sigma @ w)
    elif objective == "max_sharpe":
        f = lambda w: -((w @ mu - rf) / np.sqrt(max(w @ Sigma @ w, 1e-14)))
    else:
        raise ValueError("objective tidak dikenal")
    res = minimize(f, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, lo, w_max)
    w = w / w.sum()
    return w
