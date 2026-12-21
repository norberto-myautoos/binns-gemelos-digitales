#!/usr/bin/env python3
"""Verificación de la corrección de BINN.physics_residual (6 dic 2026).

Bug original (binn/models/binn_ensemble.py, antes de la corrección):
    torch.autograd.grad(y, t_norm, torch.ones_like(y))
devuelve la SUMA de las tres derivadas (N,1), no la derivada por
componente. Al restar el RHS (N,3) el residual quedaba roto y
penalizaba la solución verdadera (RMS 0.072, ver IC_CONSTRUCTION.md
§1.3). La corrección usa un vector base e_j por componente.

Tres pruebas, todas deben pasar antes de entrenar con la física
corregida:
 A) Código: en una función analítica conocida, el residual que
    devuelve BINN.physics_residual coincide con dy/dt analítico
    por componente menos el RHS (tolerancia 1e-5).
 B) Solución verdadera de P000 (solve_ivp, theta verdadero): el
    residual CORRECTO (derivadas por componente, diferencias
    finitas) es ~0 (RMS del orden de 1e-4), mientras que el residual
    ROTO (suma de derivadas menos RHS) vale ~0.072 RMS. Reproduce
    los números del piloto de IC.
 C) Derivada de la red: la dy/dt por componente que usa el residual
    corregido coincide con diferencias finitas del forward de una
    BINN (semilla 0), por componente.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
DATA = ROOT / "dataset" / "data"
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(BINN_DIR / "models"))
from models.binn_ensemble import BINN, T_MAX, ode_rhs  # noqa: E402

THETA_NAMES = ["rho", "alpha", "beta", "mu"]
FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, kdrug=0.5)


def ode_rhs_np(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    return [rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R),
            FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
            - FIXED["delta"] * E - mu * E * T,
            beta * T - FIXED["kdeg"] * R]


def load_gt(patient):
    gt = pd.read_csv(DATA / "ground_truth.csv")
    row = gt[gt["patient_id"] == patient].iloc[0]
    return {k: float(row[k]) for k in THETA_NAMES}


def test_a_analytic():
    """A) physics_residual sobre una función analítica conocida."""
    gt = load_gt("P000")
    model = BINN(seed=0, theta_init=gt)
    # forward analítico: y = [sin(2*tn), cos(3*tn), tn^2], tn = t/30
    def forward_analytic(t_norm):
        tn = t_norm[:, 0]
        return torch.stack([torch.sin(2 * tn), torch.cos(3 * tn),
                            tn ** 2], dim=1)
    model.forward = forward_analytic
    t = torch.linspace(0.5, 29.5, 40)
    resid, y = model.physics_residual(t)
    assert resid.shape == (40, 3), f"forma del residual: {resid.shape}"
    tn = (t / T_MAX).numpy()
    dy_dt = np.stack([2 * np.cos(2 * tn), -3 * np.sin(3 * tn),
                      2 * tn], axis=1) / T_MAX
    y_np = np.stack([np.sin(2 * tn), np.cos(3 * tn), tn ** 2], axis=1)
    th = {k: torch.tensor(v, dtype=torch.float32) for k, v in gt.items()}
    rhs = ode_rhs(torch.tensor(y_np, dtype=torch.float32), th,
                  model.fixed, u=0.0).numpy()
    expected = dy_dt - rhs
    err = float(np.max(np.abs(resid.detach().numpy() - expected)))
    print(f"[A] residual analítico: error máx = {err:.3e}  (umbral 1e-5)")
    assert err < 1e-5, "A FALLA: el residual no coincide con el analítico"
    return err


def test_b_true_solution():
    """B) Residual en la solución verdadera de P000 (diferencias finitas)."""
    gt = load_gt("P000")
    theta = [gt[k] for k in THETA_NAMES]
    t_eval = np.linspace(0, 30, 301)
    sol = solve_ivp(ode_rhs_np, (0.0, 30.0), [0.1, 0.2, 0.0], args=(theta,),
                    t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-11)
    assert sol.success
    y = sol.y.T
    dt = t_eval[1] - t_eval[0]
    dy_fd = np.gradient(y, dt, axis=0)  # derivada por componente
    rhs = np.array([ode_rhs_np(t, y[i], theta) for i, t in enumerate(t_eval)])
    resid_correct = dy_fd - rhs
    # residual roto: suma de las tres derivadas menos el RHS por componente
    resid_broken = dy_fd.sum(axis=1, keepdims=True) - rhs
    rms_c = float(np.sqrt(np.mean(resid_correct ** 2)))
    rms_b = float(np.sqrt(np.mean(resid_broken ** 2)))
    per_c = [float(np.sqrt(np.mean(resid_correct[:, j] ** 2))) for j in range(3)]
    per_b = [float(np.sqrt(np.mean(resid_broken[:, j] ** 2))) for j in range(3)]
    print(f"[B] solución verdadera P000: residual CORRECTO RMS = {rms_c:.3e} "
          f"por componente T/E/R = {[f'{v:.1e}' for v in per_c]}")
    print(f"[B] solución verdadera P000: residual ROTO     RMS = {rms_b:.4f} "
          f"por componente T/E/R = {[f'{v:.3f}' for v in per_b]}")
    assert rms_c < 5e-4, "B FALLA: el residual correcto no es ~0"
    assert rms_b > 0.03, "B FALLA: el residual roto no reproduce ~0.072"
    return rms_c, rms_b


def test_c_network_fd():
    """C) dy/dt por componente de una BINN vs diferencias finitas."""
    gt = load_gt("P000")
    model = BINN(seed=0, theta_init=gt)
    t = torch.linspace(0.5, 29.5, 40)
    resid, y = model.physics_residual(t)
    # dy/dt que usa el residual = resid + rhs
    th = {k: torch.tensor(v, dtype=torch.float32) for k, v in gt.items()}
    rhs = ode_rhs(y, th, model.fixed, u=0.0)
    dy_dt_code = (resid + rhs).detach().numpy()
    # diferencias finitas del forward, por componente
    tn = (t / T_MAX).numpy()
    h = 1e-4
    with torch.no_grad():
        y_p = model(torch.tensor(tn + h, dtype=torch.float32).reshape(-1, 1)).numpy()
        y_m = model(torch.tensor(tn - h, dtype=torch.float32).reshape(-1, 1)).numpy()
    dy_fd = (y_p - y_m) / (2 * h) / T_MAX
    err = float(np.max(np.abs(dy_dt_code - dy_fd)))
    per = [float(np.max(np.abs(dy_dt_code[:, j] - dy_fd[:, j]))) for j in range(3)]
    print(f"[C] derivada red vs FD: error máx = {err:.3e} "
          f"por componente = {[f'{v:.1e}' for v in per]}  (umbral 1e-3)")
    assert err < 1e-3, "C FALLA: la derivada por componente no coincide con FD"
    return err


if __name__ == "__main__":
    a = test_a_analytic()
    b_c, b_b = test_b_true_solution()
    c = test_c_network_fd()
    print("VERIFICACIÓN OK: A=%.2e  B_correcto=%.2e B_roto=%.4f  C=%.2e"
          % (a, b_c, b_b, c))
