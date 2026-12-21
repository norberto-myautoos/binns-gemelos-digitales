#!/usr/bin/env python3
"""
Generador de dataset sintético — BINNs / Gemelos Digitales Oncológicos
Documento Maestro v1.0 (congelado, 2026-12-05). Experimento E1.

Sistema ODE CORREGIDO (con término de intervención):
    dT/dt = rho*T*(1 - T/K) - alpha*E*T/(1 + gamma*R)
    dE/dt = sigma + c*T*E/(h + T) - delta*E - mu*E*T
    dR/dt = beta*T - kdeg*R - kdrug*u(t)*R
    En E1: u(t) = 0  ->  dR/dt = beta*T - kdeg*R

Uso:
    python generate_synthetic.py [--out-dir data] [--seed 42] [--n-patients 32]

Regenera exactamente los mismos archivos si no se cambian los parámetros
fijos ni la semilla. No usa datos reales ni clínicos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# ---------------------------------------------------------------------------
# Parámetros FIJOS — declarados explícitamente (Maestro v1.0: fijos vs. inferidos)
# Justificación: valores adimensionales de orden 1, típicos de modelos
# tumor-inmune de la literatura (p. ej. Kirschner-Panetta y variantes),
# elegidos para que T, E, R se mantengan en [0, ~2] en t in [0, 30] y el
# sistema sea numéricamente estable con RK45. NO se cambian a mitad del
# experimento; si se cambian, hay que regenerar todo y documentarlo.
# ---------------------------------------------------------------------------
FIXED = {
    "K": 1.0,       # capacidad de carga tumoral (escala de T)
    "gamma": 1.0,   # atenuación de la citotoxicidad por resistencia R
    "sigma": 0.1,   # influjo basal de células T efectoras
    "c": 0.5,       # tasa máxima de reclutamiento/activación inmune
    "h": 0.5,       # semisaturación del reclutamiento inmune
    "delta": 0.1,   # muerte basal de células T
    "kdeg": 0.1,    # degradación basal de la resistencia R
    "kdrug": 0.5,   # eficacia del fármaco sobre R (solo E3; en E1 u=0)
    "T0": 0.1,      # condición inicial: tumor pequeño
    "E0": 0.2,      # condición inicial: inmunidad basal presente
    "R0": 0.0,      # condición inicial: sin resistencia inicial
    "t_min": 0.0,
    "t_max": 30.0,
    "t_dense": 301,  # puntos de la trayectoria de referencia (solve_ivp)
}
# Parámetros INFERIDOS (theta_bio) — rangos de muestreo, semilla fija 42.
THETA_RANGES = {
    "rho": (0.1, 0.5),    # proliferación tumoral
    "alpha": (0.1, 1.0),  # citotoxicidad inmune
    "beta": (0.01, 0.2),  # generación de resistencia
    "mu": (0.01, 0.2),    # agotamiento inmunitario
}
N_OBS_LEVELS = [5, 10, 15, 20]
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]  # 0 %, 5 %, 10 %, 20 %


def rhs(t, y, theta, fixed=FIXED, u=0.0):
    """Lado derecho del ODE. u=0 en E1 (sin tratamiento)."""
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / fixed["K"]) - alpha * E * T / (1 + fixed["gamma"] * R)
    dE = (fixed["sigma"] + fixed["c"] * T * E / (fixed["h"] + T)
          - fixed["delta"] * E - mu * E * T)
    dR = beta * T - fixed["kdeg"] * R - fixed["kdrug"] * u * R
    return [dT, dE, dR]


def solve_patient(theta, fixed=FIXED, t_eval=None):
    """Resuelve la trayectoria limpia de un paciente con solve_ivp (RK45)."""
    if t_eval is None:
        t_eval = np.linspace(fixed["t_min"], fixed["t_max"], fixed["t_dense"])
    y0 = [fixed["T0"], fixed["E0"], fixed["R0"]]
    sol = solve_ivp(rhs, (fixed["t_min"], fixed["t_max"]), y0,
                    args=(theta,), t_eval=t_eval, method="RK45",
                    rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"solve_ivp falló: {sol.message}")
    if np.any(~np.isfinite(sol.y)):
        raise RuntimeError("Trayectoria no finita — revisar parámetros fijos.")
    return sol.t, sol.y.T  # (n_t, 3) columnas T, E, R


def sample_thetas(n_patients, seed):
    rng = np.random.default_rng(seed)
    thetas = {}
    for name, (lo, hi) in THETA_RANGES.items():
        thetas[name] = rng.uniform(lo, hi, size=n_patients)
    return pd.DataFrame({
        "patient_id": [f"P{i:03d}" for i in range(n_patients)],
        "rho": thetas["rho"],
        "alpha": thetas["alpha"],
        "beta": thetas["beta"],
        "mu": thetas["mu"],
    })


def add_noise(clean, noise_frac, rng):
    """Ruido gaussiano relativo a la escala de cada variable.

    Escala = máximo de la trayectoria limpia de esa variable en ese
    paciente. Observaciones recortadas a >= 0 (densidades no negativas).
    Devuelve (observado, escala_por_variable).
    """
    scale = clean.max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    if noise_frac == 0.0:
        return clean.copy(), scale
    noisy = clean + rng.normal(0.0, noise_frac * scale, size=clean.shape)
    return np.clip(noisy, 0.0, None), scale


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-patients", type=int, default=32)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1) Theta verdaderos (semilla fija 42) y trayectorias limpias densas.
    gt = sample_thetas(args.n_patients, args.seed)
    gt_path = out / "ground_truth.csv"
    gt.to_csv(gt_path, index=False)

    traj_rows, n_traj = [], 0
    clean_by_patient = {}
    for _, row in gt.iterrows():
        theta = (row["rho"], row["alpha"], row["beta"], row["mu"])
        t, y = solve_patient(theta)
        clean_by_patient[row["patient_id"]] = (t, y)
        traj_rows.append(pd.DataFrame({
            "patient_id": row["patient_id"], "t": t,
            "T": y[:, 0], "E": y[:, 1], "R": y[:, 2],
        }))
        n_traj += len(t)
    pd.concat(traj_rows, ignore_index=True).to_csv(
        out / "trajectories_clean.csv", index=False)

    # 2) Diseño factorial 4x4 = 16 escenarios. Orden fijo -> RNG reproducible.
    #    RNG por escenario: default_rng(42000 + índice), independiente de
    #    la RNG de los theta, para que el ruido no dependa del orden de
    #    muestreo de pacientes.
    manifest = []
    total_rows = 0
    for s_idx, (n_obs, noise_frac) in enumerate(
            [(n, f) for n in N_OBS_LEVELS for f in NOISE_LEVELS]):
        rng = np.random.default_rng(42000 + s_idx)
        t_obs = np.linspace(FIXED["t_min"], FIXED["t_max"], n_obs)
        fname = f"scenario_n{n_obs:02d}_noise{int(noise_frac*100):02d}.csv"
        rows = []
        for _, row in gt.iterrows():
            pid = row["patient_id"]
            t_dense, y_dense = clean_by_patient[pid]
            # Interpolar la trayectoria limpia en los tiempos de observación.
            clean = np.column_stack([
                np.interp(t_obs, t_dense, y_dense[:, j]) for j in range(3)])
            obs, _ = add_noise(clean, noise_frac, rng)
            rows.append(pd.DataFrame({
                "patient_id": pid, "t": t_obs,
                "T_obs": obs[:, 0], "E_obs": obs[:, 1], "R_obs": obs[:, 2],
                "T_clean": clean[:, 0], "E_clean": clean[:, 1],
                "R_clean": clean[:, 2],
                "noise_frac": noise_frac, "n_obs": n_obs,
            }))
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(out / fname, index=False)
        total_rows += len(df)
        manifest.append({"scenario": fname, "n_obs": n_obs,
                         "noise_frac": noise_frac, "rows": len(df)})

    # 3) Manifiesto de reproducibilidad.
    meta = {"seed": args.seed, "n_patients": args.n_patients,
            "fixed_params": FIXED, "theta_ranges": THETA_RANGES,
            "n_obs_levels": N_OBS_LEVELS, "noise_levels": NOISE_LEVELS,
            "u_E1": 0.0, "scenarios": manifest,
            "total_scenario_rows": total_rows,
            "trajectory_rows": n_traj,
            "ground_truth_rows": len(gt)}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(f"ground_truth.csv: {len(gt)} pacientes")
    print(f"trajectories_clean.csv: {n_traj} filas "
          f"({args.n_patients} pacientes x {FIXED['t_dense']} tiempos)")
    print(f"16 escenarios, {total_rows} filas de observaciones en total")
    for m in manifest:
        print(f"  {m['scenario']}: {m['rows']} filas")
    print(f"Salida: {out.resolve()}")


if __name__ == "__main__":
    main()
