#!/usr/bin/env python3
"""Piloto IC por construcción — E2 (BINNs / Gemelos Digitales).

Brazos (P000-P007, equi n10/n20, ruido 0%/10%, 500 épocas, 5 miembros):
  A) ic_joint:       BINN_IC (y=Y0+t*net, salida libre), theta libre,
                     lambda_phys=1.0, física CORRECTA por componente.
  B) ic_twostage:    BINN_IC etapa 1 (lambda=0, solo datos) + ajuste ODE
                     sobre la trayectoria densa (fit_dense de twostage.py,
                     free y mu_fixed=0.105).
  C) fixedphys_joint: BINN original (Softplus) con la física CORREGIDA,
                     theta libre, lambda_phys=1.0. CONTROL: separa el
                     efecto de corregir la física (bug en physics_residual
                     de E1, ver ic_model.py) del efecto de la IC.
  D) ic_joint_tnorm: BINN_IC_TN (y=Y0+t_norm*net), theta libre,
                     lambda_phys=1.0. Misma clase de funciones que A,
                     distinto condicionamiento (ver ic_model.py).
  E) ic_twostage_tnorm: BINN_IC_TN etapa 1 (lambda=0) + ajuste ODE.

Sin IC por construcción, el comparador de A es C (misma física correcta)
y el de E1 es binn_joint_A (física rota). El de B es twostage (TWO_STAGE.md).

Reutiliza train.py::train_member y evaluate_ensemble SIN modificar
train.py (la interfaz de los tres modelos es idéntica a BINN) y
twostage.py::fit_dense / solve_theta para la etapa 2.

Uso:
    python ic_driver.py --pilot            # 160 trabajos, 4 workers
    python ic_driver.py --arms A B --scenarios equi_n10_noise00 --patients P000
Reanudable: omite trabajos con su archivo de salida ya existente.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
DATA_DIR = ROOT / "dataset" / "data"

sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "e2" / "ode_baseline"))
from ic_model import BINN_FixedPhys, BINN_IC, BINN_IC_TN  # noqa: E402
from models.binn_ensemble import BINN  # noqa: E402
from train import (  # noqa: E402
    evaluate_ensemble, load_dense_clean, load_ground_truth, load_scenario,
    train_member,
)
from fit_ode import BOUNDS_HI, BOUNDS_LO, STARTS, solve_theta  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

MU_FIXED = 0.105


def fit_dense(t_grid, y_target, mu_fixed=None):
    """Ajuste ODE por mínimos cuadrados sobre una trayectoria densa.

    Copia de twostage.py::fit_dense (misma semántica: 4 inicios,
    bounds de fit_ode.py, least_squares trf, SSE crudo). Se copia en
    vez de importarse para no ejecutar el código de nivel de módulo
    de twostage.py (que fija hilos de torch y choca con este driver).
    mu_fixed=None: 4 parámetros libres. mu_fixed=float: mu fijado.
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
            if mu_fixed is None:
                res = least_squares(residuals, unpack(x0), bounds=(lo, hi),
                                    method="trf", xtol=1e-10, ftol=1e-10,
                                    gtol=1e-10, max_nfev=300)
            else:
                res = least_squares(lambda x: residuals(unpack(x)), x0,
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

THETA_NAMES = ["rho", "alpha", "beta", "mu"]
EPOCHS, LR, N_MEMBERS, HIDDEN, N_COLLOC, BASE_SEED = 500, 1e-3, 5, 64, 100, 0
SCENARIOS = ["equi_n10_noise00", "equi_n10_noise10",
             "equi_n20_noise00", "equi_n20_noise10"]
PILOT_PATIENTS = [f"P{i:03d}" for i in range(8)]
ARMS = ["A", "B", "C", "D", "E"]


def model_for_arm(arm, seed):
    if arm in ("A", "B"):
        return BINN_IC(hidden=HIDDEN, seed=seed, theta_init=None)
    if arm in ("D", "E"):
        return BINN_IC_TN(hidden=HIDDEN, seed=seed, theta_init=None)
    if arm == "C":
        return BINN_FixedPhys(hidden=HIDDEN, seed=seed, theta_init=None)
    raise ValueError(arm)


def run_job(job):
    arm, scenario_key, patient, out_root = job
    t_start = time.time()
    out_dir = Path(out_root) / "runs" / arm / scenario_key / patient
    out_dir.mkdir(parents=True, exist_ok=True)
    done_file = (out_dir / "metrics.json" if arm in ("A", "C", "D")
                 else out_dir / "stage2.json")
    if done_file.exists():
        return {"arm": arm, "scenario": scenario_key, "patient": patient,
                "skipped": True}
    scen_file = scenario_key.replace("equi_", "scenario_") + ".csv"
    t_obs, y_obs, y_clean = load_scenario(DATA_DIR, scen_file, patient)
    gt_theta = load_ground_truth(DATA_DIR, patient)
    dense_t, dense_y = load_dense_clean(DATA_DIR, patient)

    lam = 0.0 if arm in ("B", "E") else 1.0
    members, train_logs = [], []
    for i in range(N_MEMBERS):
        model = model_for_arm(arm, BASE_SEED + i)
        log = train_member(model, t_obs, y_obs, EPOCHS, LR, lam,
                           N_COLLOC, seed=BASE_SEED + i)
        members.append(model)
        train_logs.append(log)
    metrics, pred_df = evaluate_ensemble(members, t_obs, y_obs, y_clean,
                                         gt_theta, dense_t, dense_y)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    # Mínimo de la predicción densa por variable (la salida libre de
    # BINN_IC puede en principio dar valores negativos: se vigila).
    dense_min = {f"dense_min_{v}": float(pred_df[f"{v}_mean"].min())
                 for v in ["T", "E", "R"]}
    base = {"arm": arm, "scenario": scenario_key, "patient": patient,
            "epochs": EPOCHS, "lr": LR, "lambda_phys": lam,
            "n_members": N_MEMBERS, "hidden": HIDDEN,
            "n_colloc": N_COLLOC, "base_seed": BASE_SEED,
            "n_obs": int(len(t_obs)), "theta_true": gt_theta,
            "train": train_logs, **dense_min, **metrics}

    if arm in ("A", "C", "D"):
        theta_rows = [{"member": i, **m.theta_values()} for i, m in
                      enumerate(members)]
        pd.DataFrame(theta_rows).to_csv(
            out_dir / "theta_inferred.csv", index=False)
        (out_dir / "metrics.json").write_text(json.dumps(base, indent=2))
        print(f"OK {arm} {scenario_key}/{patient} "
              f"rmse_dense={metrics.get('rmse_dense_vs_clean'):.4f} "
              f"theta={metrics['theta_mean']} "
              f"ic_err_T={metrics['ic_error_t0']['T']:.4f} "
              f"({time.time()-t_start:.0f}s)", flush=True)
    else:
        (out_dir / "stage1.json").write_text(json.dumps(base, indent=2))
        pd.DataFrame([{"member": i, **m.theta_values()} for i, m in
                      enumerate(members)]).to_csv(
            out_dir / "theta_stage1.csv", index=False)
        t_grid = pred_df["t"].to_numpy(float)
        y_net = pred_df[["T_mean", "E_mean", "R_mean"]].to_numpy(float)
        dense_clean_grid = np.stack([
            np.interp(t_grid, dense_t, dense_y[:, j]) for j in range(3)],
            axis=1)
        fit_free = fit_dense(t_grid, y_net, mu_fixed=None)
        fit_mufix = fit_dense(t_grid, y_net, mu_fixed=MU_FIXED)
        fit_true = fit_dense(t_grid, dense_clean_grid, mu_fixed=None)

        def rmse_dense(theta_hat):
            pred = solve_theta(
                np.array([theta_hat[p] for p in THETA_NAMES]), t_grid)
            return float(np.sqrt(np.mean((pred - dense_clean_grid) ** 2)))

        stage2 = {"arm": arm, "scenario": scenario_key, "patient": patient,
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
                  "elapsed_s": time.time() - t_start}
        (out_dir / "stage2.json").write_text(json.dumps(stage2, indent=2))
        print(f"OK {arm} {scenario_key}/{patient} "
              f"rmse_dense_net={metrics.get('rmse_dense_vs_clean'):.4f} "
              f"theta2={fit_free.get('theta_hat')} "
              f"({time.time()-t_start:.0f}s)", flush=True)
    return {"arm": arm, "scenario": scenario_key, "patient": patient,
            "skipped": False, "elapsed_s": time.time() - t_start}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=None, choices=ARMS)
    ap.add_argument("--scenarios", nargs="+", default=None,
                    choices=SCENARIOS)
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--pilot", action="store_true",
                    help="P000-P007, 4 escenarios, 3 brazos (160 trabajos).")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    arms = args.arms or ARMS
    scenarios = args.scenarios or SCENARIOS
    patients = args.patients or (PILOT_PATIENTS if args.pilot else PILOT_PATIENTS)
    jobs = [(a, s, p, str(args.out_dir)) for a in arms for s in scenarios
            for p in patients]
    if args.force:
        for a, s, p, _ in jobs:
            f = (args.out_dir / "runs" / a / s / p /
                 ("metrics.json" if a in ("A", "C", "D") else "stage2.json"))
            if f.exists():
                f.unlink()
    pending = [j for j in jobs
               if not (args.out_dir / "runs" / j[0] / j[1] / j[2] /
                       ("metrics.json" if j[0] in ("A", "C", "D")
                        else "stage2.json")).exists()]
    print(f"Trabajos: {len(jobs)} ({len(arms)} brazos x "
          f"{len(scenarios)} escenarios x {len(patients)} pacientes), "
          f"pendientes: {len(pending)}, {args.n_jobs} workers", flush=True)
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
    meta = {"arms": arms, "scenarios": scenarios, "patients": patients,
            "n_jobs_total": len(jobs), "n_done_this_run": n_ok,
            "n_skipped": len(results) - n_ok,
            "elapsed_s": time.time() - t0, "epochs": EPOCHS, "lr": LR,
            "n_members": N_MEMBERS, "mu_fixed": MU_FIXED}
    (args.out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Hecho: {n_ok} nuevos, {len(results)-n_ok} omitidos, "
          f"{time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
