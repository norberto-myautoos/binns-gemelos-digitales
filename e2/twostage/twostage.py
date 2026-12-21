#!/usr/bin/env python3
"""Brazo two-stage — E2 (BINNs / Gemelos Digitales Oncológicos).

Pregunta (WHY_BINN_FAILS.md §8.2.1): si la red y theta se separan, ¿se
rescata la inferencia? La BINN conjunta falla porque la red compensa
cualquier theta; aquí la red solo interpola y el ODE identifica.

Etapa 1 — red solo con datos: MLP t->[T,E,R] (misma BINN, variante A,
5 miembros, 500 épocas, lr 1e-3) con lambda_phys=0. Reutiliza
binn/train.py::train_member y evaluate_ensemble SIN modificar train.py.
Theta no se entrena (gradiente cero con lambda=0); se guarda pero no se
interpreta.

Etapa 2 — mínimos cuadrados ODE sobre la trayectoria densa predicha por
la red (malla de 61 puntos en [0,30], la misma de E1 para RMSE denso).
Reutiliza e2/ode_baseline/fit_ode.py::solve_theta, STARTS y bounds
(rho [0.01,1.0], alpha [0.01,2.0], beta [0.001,0.5], mu [0.001,0.5]),
4 inicios, least_squares trf, SSE crudo sin ponderar.

Variantes de etapa 2 (mismo target denso, sin reentrenar):
  - free: theta libre (4 parámetros).
  - mu_fixed: mu fijado en 0.105 (centro del rango / valor de colapso
    de E1), se ajustan rho/alpha/beta.
Control:
  - true_dense: mismo ajuste ODE sobre la trayectoria limpia densa
    verdadera (61 puntos). Debe ser casi perfecto; mide el techo del
    ajuste ODE y separa el error de interpolación (etapa 1) del error
    de ajuste (etapa 2).

Escenarios (clave -> fuente de observaciones):
  - equi_n10_noise00 / equi_n10_noise10 / equi_n20_noise00 /
    equi_n20_noise10: dataset/data/scenario_nXX_noiseYY.csv
  - early_n10_noise00 / early_n10_noise10: e2/sampling/designs.csv,
    diseño early (t = 0..8, 15), mismo ruido que el escenario equi.

Uso:
    python twostage.py --patients P000 P001 --scenarios equi_n10_noise00 \
        --n-jobs 4
    python twostage.py --pilot            # P000-P007, 6 escenarios
    python twostage.py --all-patients --scenarios equi_n10_noise00 ...
Reanudable: se omiten los trabajos con stage2.json ya existente.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

# Un hilo por worker: con 4 workers en paralelo, los hilos de torch
# compiten y el piloto se ralentiza ~4x (medido: 35% CPU por worker).
# Se fija aquí (después de importar torch vía train) y también por
# variable de entorno al lanzar.
import torch  # noqa: E402
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
DATA_DIR = ROOT / "dataset" / "data"
DESIGNS = ROOT / "e2" / "sampling" / "designs.csv"

sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(ROOT / "e2" / "ode_baseline"))
from models.binn_ensemble import BINN  # noqa: E402
from train import evaluate_ensemble, load_dense_clean, load_ground_truth  # noqa: E402
from train import load_scenario, train_member  # noqa: E402
from fit_ode import BOUNDS_HI, BOUNDS_LO, STARTS, solve_theta  # noqa: E402

THETA_NAMES = ["rho", "alpha", "beta", "mu"]
MU_FIXED = 0.105
EPOCHS, LR, N_MEMBERS, HIDDEN, N_COLLOC, BASE_SEED = 500, 1e-3, 5, 64, 100, 0

SCENARIOS = [
    "equi_n10_noise00", "equi_n10_noise10",
    "equi_n20_noise00", "equi_n20_noise10",
    "early_n10_noise00", "early_n10_noise10",
]
PILOT_PATIENTS = [f"P{i:03d}" for i in range(8)]
ALL_PATIENTS = [f"P{i:03d}" for i in range(32)]


def load_observations(scenario_key: str, patient: str):
    """Devuelve (t_obs, y_obs, y_clean) para equi o early."""
    kind, n, nz = scenario_key.split("_")
    nz = nz.replace("noise", "")
    if kind == "equi":
        return load_scenario(DATA_DIR, f"scenario_{n}_noise{nz}.csv", patient)
    # early: diseños de e2/sampling/designs.csv
    noise_frac = {"00": 0.0, "10": 0.1}[nz]
    d = pd.read_csv(DESIGNS)
    sub = d[(d["design"] == "early") & (d["noise_frac"] == noise_frac)
            & (d["patient_id"] == patient)].sort_values("t")
    if sub.empty:
        raise ValueError(f"Sin diseño early {noise_frac} para {patient}")
    t = sub["t"].to_numpy(dtype=np.float32)
    y_obs = sub[["T_obs", "E_obs", "R_obs"]].to_numpy(dtype=np.float32)
    y_clean = sub[["T_clean", "E_clean", "R_clean"]].to_numpy(dtype=np.float32)
    return t, y_obs, y_clean


def fit_dense(t_grid, y_target, mu_fixed=None):
    """Ajuste ODE por mínimos cuadrados sobre una trayectoria densa.

    mu_fixed=None: 4 parámetros libres. mu_fixed=float: mu fijado, se
    ajustan rho/alpha/beta. Devuelve dict con theta_hat, sse, rmse vs
    target, mejor inicio y nfev.
    """
    def residuals(theta_full):
        try:
            pred = solve_theta(theta_full, t_grid)
        except RuntimeError:
            return np.full(y_target.size, 1e3)
        return (pred - y_target).ravel()

    if mu_fixed is None:
        starts = {k: v for k, v in STARTS.items()}
        lo, hi = BOUNDS_LO, BOUNDS_HI
        unpack = lambda x: np.asarray(x, float)
    else:
        starts = {k: v[:3] for k, v in STARTS.items()}
        lo, hi = BOUNDS_LO[:3], BOUNDS_HI[:3]
        unpack = lambda x: np.array([x[0], x[1], x[2], mu_fixed])

    best = None
    starts_info = {}
    for name, x0 in starts.items():
        try:
            res = least_squares(residuals, unpack(x0) if mu_fixed is None
                                else x0, bounds=(lo, hi), method="trf",
                                xtol=1e-10, ftol=1e-10, gtol=1e-10,
                                max_nfev=300) if mu_fixed is None else \
                least_squares(lambda x: residuals(unpack(x)), x0,
                              bounds=(lo, hi), method="trf",
                              xtol=1e-10, ftol=1e-10, gtol=1e-10,
                              max_nfev=300)
            theta_full = unpack(res.x)
            sse = float(np.sum(res.fun ** 2))
            starts_info[name] = {"sse": sse, "nfev": int(res.nfev),
                                 "success": bool(res.success),
                                 "theta": [float(v) for v in theta_full]}
            if best is None or sse < best["sse"]:
                best = {"theta": theta_full, "sse": sse, "start": name,
                        "nfev": int(res.nfev), "success": bool(res.success)}
        except Exception as exc:  # noqa: BLE001
            starts_info[name] = {"sse": None, "nfev": 0, "success": False,
                                 "error": str(exc)}
    if best is None:
        return {"success": False, "error": "los 4 inicios fallaron",
                "starts": starts_info}
    pred = solve_theta(best["theta"], t_grid)
    return {"success": True,
            "theta_hat": {p: float(v)
                          for p, v in zip(THETA_NAMES, best["theta"])},
            "sse": best["sse"], "best_start": best["start"],
            "nfev_best": best["nfev"],
            "rmse_vs_target": float(np.sqrt(np.mean((pred - y_target) ** 2))),
            "starts": starts_info}


def run_job(job):
    scenario_key, patient, out_root = job
    t_start = time.time()
    out_dir = Path(out_root) / "runs" / scenario_key / patient
    out_dir.mkdir(parents=True, exist_ok=True)
    stage2_path = out_dir / "stage2.json"
    if stage2_path.exists():
        return {"scenario": scenario_key, "patient": patient,
                "skipped": True}
    t_obs, y_obs, y_clean = load_observations(scenario_key, patient)
    gt_theta = load_ground_truth(DATA_DIR, patient)
    dense_t, dense_y = load_dense_clean(DATA_DIR, patient)

    # --- Etapa 1: red solo con datos (lambda_phys=0) ---
    members, train_logs = [], []
    for i in range(N_MEMBERS):
        model = BINN(hidden=HIDDEN, seed=BASE_SEED + i, theta_init=None)
        log = train_member(model, t_obs, y_obs, EPOCHS, LR, 0.0,
                           N_COLLOC, seed=BASE_SEED + i)
        members.append(model)
        train_logs.append(log)
    metrics, pred_df = evaluate_ensemble(members, t_obs, y_obs, y_clean,
                                         gt_theta, dense_t, dense_y)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    theta_rows = [{"member": i, **m.theta_values()} for i, m in
                  enumerate(members)]
    pd.DataFrame(theta_rows).to_csv(out_dir / "theta_stage1.csv",
                                   index=False)
    stage1 = {"scenario": scenario_key, "patient": patient,
              "epochs": EPOCHS, "lr": LR, "lambda_phys": 0.0,
              "n_members": N_MEMBERS, "hidden": HIDDEN,
              "n_colloc": N_COLLOC, "base_seed": BASE_SEED,
              "n_obs": int(len(t_obs)), "t_obs": [float(v) for v in t_obs],
              "theta_true": gt_theta, "train": train_logs, **metrics}
    (out_dir / "stage1.json").write_text(json.dumps(stage1, indent=2))

    # --- Etapa 2: ODE sobre la trayectoria densa de la red ---
    t_grid = pred_df["t"].to_numpy(float)
    y_net = pred_df[["T_mean", "E_mean", "R_mean"]].to_numpy(float)
    dense_clean_grid = np.stack([
        np.interp(t_grid, dense_t, dense_y[:, j]) for j in range(3)],
        axis=1)
    fit_free = fit_dense(t_grid, y_net, mu_fixed=None)
    fit_mufix = fit_dense(t_grid, y_net, mu_fixed=MU_FIXED)
    fit_true = fit_dense(t_grid, dense_clean_grid, mu_fixed=None)

    def rmse_dense(theta_hat):
        pred = solve_theta(np.array([theta_hat[p] for p in THETA_NAMES]),
                           t_grid)
        return float(np.sqrt(np.mean((pred - dense_clean_grid) ** 2)))

    stage2 = {"scenario": scenario_key, "patient": patient,
              "theta_true": gt_theta, "mu_fixed_value": MU_FIXED,
              "t_grid_n": int(len(t_grid)),
              "rmse_dense_stage1_net": metrics.get("rmse_dense_vs_clean"),
              "fit_free": fit_free, "fit_mu_fixed": fit_mufix,
              "control_true_dense": fit_true,
              "rmse_dense_fit_free": (rmse_dense(fit_free["theta_hat"])
                                      if fit_free.get("success") else None),
              "rmse_dense_fit_mu_fixed": (
                  rmse_dense(fit_mufix["theta_hat"])
                  if fit_mufix.get("success") else None),
              "rmse_dense_fit_true_dense": (
                  rmse_dense(fit_true["theta_hat"])
                  if fit_true.get("success") else None),
              "elapsed_s": time.time() - t_start}
    stage2_path.write_text(json.dumps(stage2, indent=2))
    print(f"OK {scenario_key}/{patient} "
          f"rmse_dense_net={metrics.get('rmse_dense_vs_clean'):.4f} "
          f"theta2={fit_free.get('theta_hat')} "
          f"({time.time()-t_start:.0f}s)", flush=True)
    return {"scenario": scenario_key, "patient": patient, "skipped": False,
            "elapsed_s": time.time() - t_start}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=None,
                    choices=SCENARIOS)
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--pilot", action="store_true",
                    help="P000-P007, los 6 escenarios.")
    ap.add_argument("--all-patients", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    scenarios = args.scenarios or SCENARIOS
    if args.pilot:
        patients = PILOT_PATIENTS
    elif args.all_patients:
        patients = ALL_PATIENTS
    else:
        patients = args.patients or PILOT_PATIENTS
    jobs = [(s, p, str(args.out_dir)) for s in scenarios for p in patients]
    if args.force:
        for s, p, _ in jobs:
            fp = args.out_dir / "runs" / s / p / "stage2.json"
            if fp.exists():
                fp.unlink()
    pending = [j for j in jobs
               if not (args.out_dir / "runs" / j[0] / j[1]
                       / "stage2.json").exists()]
    print(f"Trabajos: {len(jobs)} ({len(scenarios)} escenarios x "
          f"{len(patients)} pacientes), pendientes: {len(pending)}, "
          f"{args.n_jobs} workers", flush=True)
    t0 = time.time()
    results = []
    if args.n_jobs > 1:
        from multiprocessing import Pool
        with Pool(args.n_jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, pending), 1):
                results.append(r)
                if i % 8 == 0 or i == len(pending):
                    print(f"  {i}/{len(pending)} ({time.time()-t0:.0f}s)",
                          flush=True)
    else:
        for i, j in enumerate(pending, 1):
            results.append(run_job(j))
            print(f"  {i}/{len(pending)} ({time.time()-t0:.0f}s)",
                  flush=True)
    n_ok = sum(1 for r in results if not r.get("skipped"))
    meta = {"scenarios": scenarios, "patients": patients,
            "n_jobs_total": len(jobs), "n_done_this_run": n_ok,
            "n_skipped": len(results) - n_ok,
            "elapsed_s": time.time() - t0,
            "epochs": EPOCHS, "lr": LR, "lambda_phys": 0.0,
            "n_members": N_MEMBERS, "mu_fixed": MU_FIXED,
            "stage2_grid_n": 61}
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Hecho: {n_ok} nuevos, {len(results)-n_ok} omitidos, "
          f"{time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
