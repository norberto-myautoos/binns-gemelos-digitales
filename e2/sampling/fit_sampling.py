#!/usr/bin/env python3
"""
Baseline ODE directo para el bloque 3 de E2 (sampling) — BINNs /
Gemelos Digitales Oncológicos (Maestro v1.0 congelado).

Ajusta theta=(rho, alpha, beta, mu) por mínimos cuadrados sobre las
observaciones de cada diseño de muestreo (ver make_designs.py), con
solve_ivp (RK45) + scipy.optimize.least_squares, multi-start de 5
inicios (3 fijos + 2 log-uniformes aleatorios con semilla fija) y los
bounds del bloque ODE de E2:
  rho   [0.01, 1.0],  alpha [0.01, 2.0],
  beta  [0.001, 0.5], mu    [0.001, 0.5]

Pérdida: residuos crudos (sin escalar) de T/E/R en los tiempos
observados, misma convención que la pérdida de datos de la BINN en E1
(MSE crudo). Se documenta como limitación que E domina la escala
(E llega a ~4.7; T a ~0.5; R a ~0.3).

Métricas por diseño x ruido x parámetro (mismas definiciones que E1,
binn/models/binn_ensemble.py): R², RMSE, MAE, NMAE (MAE / rango del
verdadero), SMAPE. GSI por diseño x ruido con la definición exacta
del Maestro v1.0 (R² recortado a [0,1]). RMSE de trayectoria: ajuste
con theta inferido en la malla densa de 301 puntos vs. limpia.

Salidas (en el directorio de este script):
  sampling_fits.csv    — una fila por (diseño, ruido, paciente):
                         theta inferido, theta verdadero, coste, nfev,
                         inicio ganador, RMSE de trayectoria densa.
  sampling_results.csv — una fila por (diseño, ruido, parámetro):
                         R², RMSE, MAE, NMAE, SMAPE; más GSI y RMSE
                         de trayectoria medio por diseño x ruido.
  sampling_run.json    — tiempo, corridas, fallos, versiones.

Uso:
    python fit_sampling.py [--designs-csv designs.csv] [--n-patients 16]
                           [--workers 3]
    # --n-patients N usa P000..P(N-1); por defecto los 32.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

FIXED = {"K": 1.0, "gamma": 1.0, "sigma": 0.1, "c": 0.5, "h": 0.5,
         "delta": 0.1, "kdeg": 0.1, "kdrug": 0.5,
         "T0": 0.1, "E0": 0.2, "R0": 0.0}
THETA_NAMES = ["rho", "alpha", "beta", "mu"]
BOUNDS_LO = np.array([0.01, 0.01, 0.001, 0.001])
BOUNDS_HI = np.array([1.0, 2.0, 0.5, 0.5])
# Inicios multi-start: 3 fijos + 2 aleatorios log-uniformes (semilla fija).
STARTS_FIXED = [
    (0.30, 0.50, 0.10, 0.10),   # centro (mismo centro que la BINN en E1)
    (0.15, 0.20, 0.03, 0.03),   # bajo
    (0.45, 0.90, 0.18, 0.18),   # alto
]
RANDOM_START_SEED = 20261205


def rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = (FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
          - FIXED["delta"] * E - mu * E * T)
    dR = beta * T - FIXED["kdeg"] * R  # u(t)=0 en E1/E2
    return [dT, dE, dR]


def solve_theta(theta, t_eval):
    sol = solve_ivp(rhs, (0.0, 30.0), [FIXED["T0"], FIXED["E0"], FIXED["R0"]],
                    args=(theta,), t_eval=np.asarray(t_eval, dtype=float),
                    method="RK45", rtol=1e-8, atol=1e-10)
    if not sol.success or np.any(~np.isfinite(sol.y)):
        raise RuntimeError(f"solve_ivp falló: {sol.message}")
    return sol.y.T


def fit_one(job):
    """Un ajuste (diseño, ruido, paciente). job es una tupla plana para
    poder paralelizar con ProcessPoolExecutor."""
    design, noise_frac, pid, t_obs, y_obs, starts = job
    y_obs = np.asarray(y_obs, dtype=float)

    def resid(theta):
        try:
            pred = solve_theta(theta, t_obs)
        except RuntimeError:
            return np.full(y_obs.size, 1e3)
        return (pred - y_obs).ravel()

    best = None
    for s_idx, x0 in enumerate(starts):
        try:
            res = least_squares(resid, np.asarray(x0, dtype=float),
                                bounds=(BOUNDS_LO, BOUNDS_HI),
                                method="trf", x_scale="jac",
                                ftol=1e-10, xtol=1e-10, gtol=1e-10,
                                max_nfev=400)
        except Exception as exc:  # noqa: BLE001 - se registra y se sigue
            continue
        if best is None or res.cost < best["cost"]:
            best = {"cost": float(res.cost), "theta": res.x,
                    "nfev": int(res.nfev), "start_idx": s_idx,
                    "status": int(res.status), "message": str(res.message)}
    if best is None:
        return {"design": design, "noise_frac": noise_frac,
                "patient_id": pid, "ok": False,
                "error": "todos los inicios fallaron"}
    return {"design": design, "noise_frac": noise_frac, "patient_id": pid,
            "ok": True, "cost": best["cost"], "nfev": best["nfev"],
            "start_idx": best["start_idx"], "status": best["status"],
            "rho_hat": float(best["theta"][0]),
            "alpha_hat": float(best["theta"][1]),
            "beta_hat": float(best["theta"][2]),
            "mu_hat": float(best["theta"][3])}


# --- Métricas (mismas definiciones que E1: binn/models/binn_ensemble.py) ---
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def nmae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = float(y_true.max() - y_true.min())
    if rng == 0:
        return float(np.mean(np.abs(y_true - y_pred)))
    return float(np.mean(np.abs(y_true - y_pred)) / rng)


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    terms = np.where(denom == 0, 0.0, 2.0 * np.abs(y_pred - y_true) / denom)
    return float(np.mean(terms) * 100.0)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def gsi_from_param_metrics(pm):
    """Maestro v1.0: score_p=(clip(R²,0,1)+(1-NMAE)+(1-SMAPE/100))/3;
    GSI = promedio sobre parámetros."""
    scores = []
    for m in pm:
        r2c = min(max(m["r2"], 0.0), 1.0)
        scores.append((r2c + (1 - m["nmae"]) + (1 - m["smape"] / 100.0)) / 3)
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--designs-csv", type=Path,
                    default=Path(__file__).parent / "designs.csv")
    ap.add_argument("--data-dir", type=Path,
                    default=Path(__file__).parent.parent.parent
                    / "dataset" / "data")
    ap.add_argument("--n-patients", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    designs = pd.read_csv(args.designs_csv)
    gt = pd.read_csv(args.data_dir / "ground_truth.csv")
    traj = pd.read_csv(args.data_dir / "trajectories_clean.csv")
    patients = [f"P{i:03d}" for i in range(args.n_patients)]
    gt = gt[gt["patient_id"].isin(patients)]
    dense_by_patient = {}
    for pid, sub in traj.groupby("patient_id"):
        if pid in patients:
            sub = sub.sort_values("t")
            dense_by_patient[pid] = (sub["t"].to_numpy(),
                                     sub[["T", "E", "R"]].to_numpy(float))

    # Inicios aleatorios (2 por ajuste, misma semilla global -> mismos
    # inicios en todos los ajustes; el orden de generación es fijo).
    rng = np.random.default_rng(RANDOM_START_SEED)
    rand_starts = []
    for _ in range(2):
        lo_l, hi_l = np.log(BOUNDS_LO), np.log(BOUNDS_HI)
        rand_starts.append(tuple(np.exp(rng.uniform(lo_l, hi_l))))
    starts = [tuple(s) for s in STARTS_FIXED] + rand_starts

    jobs = []
    done_keys = set()
    existing = out / "sampling_fits.csv"
    if existing.exists():
        try:
            prev = pd.read_csv(existing)
            done_keys = set(zip(prev["design"], prev["noise_frac"],
                                prev["patient_id"]))
            print(f"Reanudando: {len(done_keys)} ajustes ya hechos en "
                  f"sampling_fits.csv, se saltan.")
        except Exception as exc:  # noqa: BLE001
            print(f"Aviso: no se pudo leer sampling_fits.csv previo "
                  f"({exc}); se rehace todo.")
    for (design, noise_frac), sub in designs.groupby(["design", "noise_frac"]):
        for pid in patients:
            if (design, float(noise_frac), pid) in done_keys:
                continue
            s = sub[sub["patient_id"] == pid].sort_values("t")
            jobs.append((design, float(noise_frac), pid,
                         s["t"].to_numpy(dtype=float),
                         s[["T_obs", "E_obs", "R_obs"]].to_numpy(float),
                         starts))
    print(f"Ajustes a correr: {len(jobs)} "
          f"({len(set((j[0], j[1]) for j in jobs))} diseño×ruido x "
          f"{len(patients)} pacientes x {len(starts)} inicios)")

    results = []
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(fit_one, jobs)):
                results.append(r)
                if (i + 1) % 16 == 0 or i + 1 == len(jobs):
                    print(f"  {i + 1}/{len(jobs)} ajustes "
                          f"({time.time() - t_start:.0f} s)", flush=True)
    else:
        print("Sin ajustes pendientes: todo ya estaba hecho.", flush=True)
    fits = pd.DataFrame(results)
    if done_keys:
        prev = pd.read_csv(existing)
        fits = pd.concat([prev, fits], ignore_index=True)
    n_fail = int((~fits["ok"]).sum())
    print(f"Ajustes fallidos: {n_fail} de {len(fits)}")

    # RMSE de trayectoria densa con theta inferido (solo ajustes OK).
    gt_map = {r["patient_id"]: (r["rho"], r["alpha"], r["beta"], r["mu"])
              for _, r in gt.iterrows()}
    traj_rmse = {}
    for _, row in fits[fits["ok"]].iterrows():
        theta_hat = (row["rho_hat"], row["alpha_hat"], row["beta_hat"],
                     row["mu_hat"])
        t_dense, y_dense = dense_by_patient[row["patient_id"]]
        pred = solve_theta(theta_hat, t_dense)
        traj_rmse[(row["design"], row["noise_frac"], row["patient_id"])] = \
            rmse(y_dense, pred)
    fits["traj_rmse_dense"] = [
        traj_rmse.get((r["design"], r["noise_frac"], r["patient_id"]), np.nan)
        for _, r in fits.iterrows()]
    for p in THETA_NAMES:
        fits[f"{p}_true"] = [gt_map[pid][THETA_NAMES.index(p)]
                             for pid in fits["patient_id"]]
    fits.to_csv(out / "sampling_fits.csv", index=False)

    # Agregación por diseño x ruido x parámetro.
    agg_rows, gsi_rows = [], []
    for (design, noise_frac), sub in fits[fits["ok"]].groupby(
            ["design", "noise_frac"]):
        pm = []
        for p in THETA_NAMES:
            y = sub[f"{p}_true"].to_numpy()
            yhat = sub[f"{p}_hat"].to_numpy()
            m = {"design": design, "noise_frac": float(noise_frac),
                 "param": p, "n": len(sub),
                 "r2": r2_score(y, yhat), "rmse": rmse(y, yhat),
                 "mae": float(np.mean(np.abs(y - yhat))),
                 "nmae": nmae(y, yhat), "smape": smape(y, yhat),
                 "corr": float(np.corrcoef(y, yhat)[0, 1])
                 if len(sub) > 2 and np.std(yhat) > 0 else float("nan"),
                 "true_mean": float(np.mean(y)),
                 "true_std": float(np.std(y)),
                 "hat_mean": float(np.mean(yhat)),
                 "hat_std": float(np.std(yhat))}
            pm.append(m)
            agg_rows.append(m)
        gsi_rows.append({
            "design": design, "noise_frac": float(noise_frac),
            "gsi": gsi_from_param_metrics(pm),
            "traj_rmse_dense_mean": float(sub["traj_rmse_dense"].mean()),
            "traj_rmse_dense_median": float(sub["traj_rmse_dense"].median()),
            "n": len(sub)})
    agg = pd.DataFrame(agg_rows)
    gsi = pd.DataFrame(gsi_rows)
    results_df = agg.merge(gsi[["design", "noise_frac", "gsi",
                                "traj_rmse_dense_mean",
                                "traj_rmse_dense_median"]],
                           on=["design", "noise_frac"])
    results_df.to_csv(out / "sampling_results.csv", index=False)

    run_info = {
        "n_fits_total": len(fits), "n_fits_new": len(jobs),
        "n_failed": n_fail,
        "n_patients": len(patients), "patients": patients,
        "n_starts": len(starts),
        "starts": [list(s) for s in starts],
        "random_start_seed": RANDOM_START_SEED,
        "bounds": {"rho": [0.01, 1.0], "alpha": [0.01, 2.0],
                   "beta": [0.001, 0.5], "mu": [0.001, 0.5]},
        "loss": "residuos crudos (sin escalar) de T/E/R en tiempos "
                "observados; solve_ivp RK45 rtol=1e-8 atol=1e-10; "
                "least_squares trf, x_scale=jac, max_nfev=400",
        "elapsed_seconds": round(time.time() - t_start, 1),
        "workers": args.workers,
    }
    (out / "sampling_run.json").write_text(json.dumps(run_info, indent=2))
    print(json.dumps(run_info, indent=2))
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
