#!/usr/bin/env python3
"""Sensibilidad local (E2 bloque 1) — BINNs / Gemelos Digitales Oncológicos.

Método: diferencias centrales de la trayectoria limpia respecto a cada
parámetro, paso relativo h = 1 % del valor verdadero del parámetro
(h = 0.01*theta; para beta/mu pequeños sigue siendo > 1e-4 absoluto).
Trayectoria en malla densa t = linspace(0,30,301), solve_ivp RK45
rtol=1e-8, atol=1e-10 (igual que el generador del dataset).

Sensibilidad normalizada (adimensional, comparable entre parámetros
y variables):
  S_{var,p}(t) = (d y_var / d theta_p) * (theta_p / escala_var),
  escala_var = max de la trayectoria limpia de esa variable en ese
  paciente. Es la elasticidad aproximada: cambio fraccional de y por
  cambio fraccional de theta (respecto a la escala de la variable).

Salidas:
  * sensitivity.csv: por paciente, parámetro, variable y ventana
    temporal (0-10, 10-20, 20-30, 0-30): media de |S| y media de S
    con signo, y máximo de |S|.
  * sensitivity_summary.csv: promedio sobre pacientes (P000-P007) de
    media|S| por parámetro, variable y ventana, con std entre pacientes.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset" / "data"
PARAMS = ["rho", "alpha", "beta", "mu"]
FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, T0=0.1, E0=0.2, R0=0.0)
VARS = ["T", "E", "R"]
WINDOWS = [(0, 10), (10, 20), (20, 30), (0, 30)]


def rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = (FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
          - FIXED["delta"] * E - mu * E * T)
    dR = beta * T - FIXED["kdeg"] * R
    return [dT, dE, dR]


def solve_theta(theta, t_eval):
    sol = solve_ivp(rhs, (0.0, 30.0), [FIXED["T0"], FIXED["E0"], FIXED["R0"]],
                    args=(tuple(theta),), t_eval=t_eval, method="RK45",
                    rtol=1e-8, atol=1e-10)
    assert sol.success and np.all(np.isfinite(sol.y))
    return sol.y.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=[f"P{i:03d}" for i in range(8)])
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    t0 = time.time()
    gt = pd.read_csv(DATA / "ground_truth.csv").set_index("patient_id")
    t_dense = np.linspace(0, 30, 301)
    rows = []
    for pid in args.patients:
        true_theta = np.array([gt.loc[pid, p] for p in PARAMS], float)
        y0 = solve_theta(true_theta, t_dense)
        scale = y0.max(axis=0)
        for j, p in enumerate(PARAMS):
            h = 0.01 * true_theta[j]
            th_p = true_theta.copy(); th_p[j] += h
            th_m = true_theta.copy(); th_m[j] -= h
            dy = (solve_theta(th_p, t_dense) - solve_theta(th_m, t_dense)) / (2 * h)
            # S normalizada: (dy/dtheta)*(theta/escala)
            S = dy * (true_theta[j] / scale)[None, :]
            for (w0, w1) in WINDOWS:
                m = (t_dense >= w0) & (t_dense <= w1)
                for vi, var in enumerate(VARS):
                    rows.append(dict(
                        patient_id=pid, param=p, variable=var,
                        window=f"{w0}-{w1}",
                        mean_abs_S=float(np.mean(np.abs(S[m, vi]))),
                        mean_S=float(np.mean(S[m, vi])),
                        max_abs_S=float(np.max(np.abs(S[m, vi]))),
                        theta_true=float(true_theta[j])))
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "sensitivity.csv", index=False)
    summ = (df.groupby(["param", "variable", "window"])["mean_abs_S"]
              .agg(["mean", "std", "min", "max"]).reset_index()
              .rename(columns={"mean": "mean_abs_S_mean",
                               "std": "mean_abs_S_std",
                               "min": "mean_abs_S_min",
                               "max": "mean_abs_S_max"}))
    summ.to_csv(args.out_dir / "sensitivity_summary.csv", index=False)
    print(df.groupby(["param", "variable", "window"])["mean_abs_S"].mean()
          .unstack("variable").round(4).to_string())
    print(f"elapsed {time.time()-t0:.1f}s, rows={len(df)}")


if __name__ == "__main__":
    main()
