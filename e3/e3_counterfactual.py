#!/usr/bin/env python3
"""
E3 — Gemelo digital contrafactual (BINNs / Gemelos Digitales Oncológicos).
Maestro v1.0 congelado. Sin datos reales. Sin afirmaciones clínicas.

Diseño (decisiones documentadas en E3_RESULTS.md):
- Historia observada: u(t)=0 (E1/E2), escenarios de inferencia equi n10/n20
  x ruido 0%/10%. Thetas inferidos REUTILIZADOS de
  e2/benchmark/benchmark_per_patient.csv (no se re-entrena nada):
  B = two-stage-IC t_norm mu fijado (candidato), A = ODE directo,
  C = two-stage-IC libre, D = conjunta física corregida lambda=1,
  E = conjunta E1 histórica (física rota).
- Intervenciones u(t) (escalón desde t=10 salvo que se indique):
  u0 (control), u05_t10, u10_t10, pulse_t10_20 (u=1 en [10,20)),
  u10_t00 (temprana, u=1 desde t=0; añadida porque T_max ocurre
  antes de t=10 en 31/32 pacientes y ΔT_max sería degenerado con t=10).
- Variantes de theta por (método, escenario, paciente):
  inferred (theta inferido completo; en B mu=0.105),
  beta_only (theta verdadero salvo beta inferido),
  rest_only (theta verdadero salvo rho/alpha/mu inferidos; en B mu=0.105),
  true (control/techo, independiente del método).
- Simulación: solve_ivp RK45, rtol=1e-9, atol=1e-12, malla densa 301
  puntos en [0,30] (misma que el dataset). Parámetros fijos y Y0 del Maestro.
- Métricas por fila (paciente, escenario, método, variante, intervención):
  RMSE denso por variable vs contrafactual verdadero (mismo u, theta
  verdadero), error en T_final/T_max/R_final, y error en el efecto del
  tratamiento ΔT_final, ΔT_max, ΔR_final (predicho con la propia base
  u=0 de la variante vs verdadero).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # raíz del repositorio

FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1, kdrug=0.5)
Y0 = np.array([0.1, 0.2, 0.0])
T_DENSE = np.linspace(0.0, 30.0, 301)

# Escenarios de inferencia de E3 (los del benchmarking del candidato B).
SCENARIOS = ["scenario_n10_noise00", "scenario_n10_noise10",
             "scenario_n20_noise00", "scenario_n20_noise10"]
# Métodos: (etiqueta en benchmark_per_patient.csv, etiqueta corta E3)
METHODS = [
    ("ic_twostage_tnorm_mufix", "B_twostageIC_mufix"),
    ("ode_direct", "A_ode_direct"),
    ("ic_twostage_tnorm_free", "C_twostageIC_free"),
    ("joint_physfix_lam1", "D_joint_physfix"),
    ("binn_joint_A_hist", "E_joint_E1_hist"),
]
PARAMS = ["rho", "alpha", "beta", "mu"]
MU_FIXED = 0.105

INTERVENTIONS = {
    "u0": lambda t: 0.0,
    "u05_t10": lambda t: 0.5 if t >= 10 else 0.0,
    "u10_t10": lambda t: 1.0 if t >= 10 else 0.0,
    "pulse_t10_20": lambda t: 1.0 if 10 <= t < 20 else 0.0,
    "u10_t00": lambda t: 1.0,
}


def rhs(t, y, theta, ufun):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T) - FIXED["delta"] * E - mu * E * T
    dR = beta * T - FIXED["kdeg"] * R - FIXED["kdrug"] * ufun(t) * R
    return [dT, dE, dR]


def simulate(theta, ufun):
    sol = solve_ivp(rhs, (0.0, 30.0), Y0, args=(theta, ufun), t_eval=T_DENSE,
                    method="RK45", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"solve_ivp falló: {sol.message}")
    return sol.y.T  # (301, 3)


def load_thetas():
    """Theta inferido por (método, escenario, paciente) desde el benchmark."""
    b = pd.read_csv(ROOT / "e2/benchmark/benchmark_per_patient.csv")
    b = b[b.scenario.isin(SCENARIOS)]
    thetas = {}
    for (method, scen, pat), g in b.groupby(["method", "scenario", "patient"]):
        d = dict(zip(g["param"], g["pred"]))
        thetas[(method, scen, pat)] = [d[p] for p in PARAMS]
    return thetas


def run_chunk(scenario, method_long, method_short, thetas, gt, out_path):
    """Un chunk = (escenario, método): 32 pacientes x 3 variantes x 5 intervenciones."""
    t0 = time.time()
    rows = []
    patients = sorted(gt.patient_id)
    for pat in patients:
        trow = gt[gt.patient_id == pat].iloc[0]
        theta_true = [float(trow[p]) for p in PARAMS]
        theta_inf = thetas[(method_long, scenario, pat)]
        variants = {
            "inferred": theta_inf,
            "beta_only": [theta_true[0], theta_true[1], theta_inf[2], theta_true[3]],
            "rest_only": [theta_inf[0], theta_inf[1], theta_true[2], theta_inf[3]],
        }
        # Contrafactual verdadero (techo) por intervención.
        true_traj = {name: simulate(theta_true, uf) for name, uf in INTERVENTIONS.items()}
        base_true = true_traj["u0"]
        dTfin_true = {n: base_true[-1, 0] - tr[-1, 0] for n, tr in true_traj.items()}
        dTmax_true = {n: base_true[:, 0].max() - tr[:, 0].max() for n, tr in true_traj.items()}
        dRfin_true = {n: base_true[-1, 2] - tr[-1, 2] for n, tr in true_traj.items()}
        for vname, theta in variants.items():
            trajs = {name: simulate(theta, uf) for name, uf in INTERVENTIONS.items()}
            base = trajs["u0"]
            for iname, tr in trajs.items():
                tt = true_traj[iname]
                rmse = np.sqrt(np.mean((tr - tt) ** 2, axis=0))
                dTfin_pred = base[-1, 0] - tr[-1, 0]
                dTmax_pred = base[:, 0].max() - tr[:, 0].max()
                dRfin_pred = base[-1, 2] - tr[-1, 2]
                rows.append({
                    "scenario": scenario, "method": method_short, "patient": pat,
                    "variant": vname, "intervention": iname,
                    "rmse_T": rmse[0], "rmse_E": rmse[1], "rmse_R": rmse[2],
                    "rmse_dense": float(np.sqrt(np.mean((tr - tt) ** 2))),
                    "T_final": tr[-1, 0], "T_final_true": tt[-1, 0],
                    "err_T_final": tr[-1, 0] - tt[-1, 0],
                    "T_max": tr[:, 0].max(), "T_max_true": tt[:, 0].max(),
                    "err_T_max": tr[:, 0].max() - tt[:, 0].max(),
                    "R_final": tr[-1, 2], "R_final_true": tt[-1, 2],
                    "err_R_final": tr[-1, 2] - tt[-1, 2],
                    "dT_final_pred": dTfin_pred, "dT_final_true": dTfin_true[iname],
                    "err_dT_final": dTfin_pred - dTfin_true[iname],
                    "dT_max_pred": dTmax_pred, "dT_max_true": dTmax_true[iname],
                    "err_dT_max": dTmax_pred - dTmax_true[iname],
                    "dR_final_pred": dRfin_pred, "dR_final_true": dRfin_true[iname],
                    "err_dR_final": dRfin_pred - dRfin_true[iname],
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return len(df), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-correr chunks existentes")
    args = ap.parse_args()
    chunks_dir = HERE / "chunks"
    chunks_dir.mkdir(exist_ok=True)
    gt = pd.read_csv(ROOT / "dataset/data/ground_truth.csv")
    thetas = load_thetas()
    # Comprobación de cobertura de thetas.
    n_exp = len(SCENARIOS) * len(METHODS) * 32
    assert len(thetas) == n_exp, f"thetas {len(thetas)} != {n_exp}"
    meta = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "chunks": [], "n_jobs": 0, "n_rows": 0}
    t_all = time.time()
    for scenario in SCENARIOS:
        for method_long, method_short in METHODS:
            out = chunks_dir / f"{scenario}__{method_short}.csv"
            if out.exists() and not args.force:
                print(f"omitido (existe): {out.name}", flush=True)
                meta["chunks"].append({"chunk": out.name, "status": "skipped_exists"})
                continue
            n, el = run_chunk(scenario, method_long, method_short, thetas, gt, out)
            print(f"{out.name}: {n} filas en {el:.1f}s", flush=True)
            meta["chunks"].append({"chunk": out.name, "status": "done", "rows": n, "elapsed_s": round(el, 1)})
            meta["n_jobs"] += 1
            meta["n_rows"] += n
    # Concatenar.
    parts = [pd.read_csv(p) for p in sorted(chunks_dir.glob("*.csv"))]
    full = pd.concat(parts, ignore_index=True)
    full.to_csv(HERE / "e3_per_patient.csv", index=False)
    meta["total_rows"] = len(full)
    meta["total_elapsed_s"] = round(time.time() - t_all, 1)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (HERE / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"TOTAL: {len(full)} filas en {meta['total_elapsed_s']}s", flush=True)
    print(f"métodos={full.method.nunique()} escenarios={full.scenario.nunique()} "
          f"pacientes={full.patient.nunique()} variantes={full.variant.nunique()} "
          f"intervenciones={full.intervention.nunique()}", flush=True)


if __name__ == "__main__":
    main()
