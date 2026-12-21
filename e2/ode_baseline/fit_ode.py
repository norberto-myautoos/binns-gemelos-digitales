#!/usr/bin/env python3
"""Baseline ODE directo — E2, bloque 2 (BINNs / Gemelos Digitales Oncológicos).

Ajusta theta = {rho, alpha, beta, mu} por mínimos cuadrados DIRECTOS sobre
el sistema ODE del Documento Maestro v1.0 (congelado), SIN red neuronal y
SIN pérdida física extra: solo SSE contra las observaciones (*_obs).

Sistema (u(t)=0 en E1/E2):
    dT/dt = rho*T*(1-T/K) - alpha*E*T/(1+gamma*R)
    dE/dt = sigma + c*T*E/(h+T) - delta*E - mu*E*T
    dR/dt = beta*T - kdeg*R
Fijos: K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1,
kdrug=0.5 (irrelevante con u=0), T0=0.1, E0=0.2, R0=0.0, t en [0, 30].
Idénticos a dataset/generate_synthetic.py.

Método por ajuste (paciente x escenario):
  - solve_ivp RK45 (rtol=1e-7, atol=1e-9) en los tiempos observados.
  - scipy.optimize.least_squares (método 'trf'), residuos = (pred - obs)
    aplanados sobre los 3 variables y todos los tiempos observados,
    SIN ponderar (SSE crudo en unidades físicas). Se minimiza sum(res^2).
  - Multi-start determinista, 4 inicios por ajuste (mínimo exigido: 3):
      S1 "mid"    (0.30, 0.55, 0.105, 0.105)  centro de los rangos del protocolo
      S2 "low"    (0.15, 0.20, 0.030, 0.030)
      S3 "high"   (0.45, 0.90, 0.180, 0.180)
      S4 "bcenter"(0.505, 1.005, 0.2505, 0.2505) centro de los bounds de ajuste
    Ningún inicio usa el theta verdadero del paciente. Se conserva el
    ajuste con menor SSE final entre los 4 inicios.
  - Bounds: rho [0.01, 1.0], alpha [0.01, 2.0], beta [0.001, 0.5],
    mu [0.001, 0.5] (más amplios que los rangos verdaderos, como exige
    la tarea; documentado, no recortados al rango verdadero).

Salidas por ajuste (JSON + CSV por paciente):
  - theta_hat, SSE final, RMSE de ajuste vs *_obs, RMSE de trayectoria
    vs *_clean en los puntos observados (definición idéntica a E1:
    rmse aplanado sobre T/E/R vs limpio, cf. binn/train.py:150),
    RMSE denso vs trayectoria limpia (61 puntos, como E1),
    mejor inicio, nfev por inicio, tiempo, éxito/fracaso.
  - *_clean SOLO se usa para evaluar, nunca para ajustar.

Uso:
    python fit_ode.py --scenarios scenario_n10_noise00 scenario_n10_noise10 \\
        scenario_n20_noise00 scenario_n20_noise10 --patients P000 P001 ... \\
        --out-dir . --n-jobs 4
    python fit_ode.py --all-scenarios --all-patients --n-jobs 4
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
DATA = ROOT / "dataset" / "data"

FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, kdrug=0.5, T0=0.1, E0=0.2, R0=0.0)
BOUNDS_LO = np.array([0.01, 0.01, 0.001, 0.001])
BOUNDS_HI = np.array([1.0, 2.0, 0.5, 0.5])
PARAMS = ["rho", "alpha", "beta", "mu"]

# 4 inicios deterministas (ver docstring). Ninguno usa el theta verdadero.
STARTS = {
    "mid":     np.array([0.30, 0.55, 0.105, 0.105]),
    "low":     np.array([0.15, 0.20, 0.030, 0.030]),
    "high":    np.array([0.45, 0.90, 0.180, 0.180]),
    "bcenter": np.array([0.505, 1.005, 0.2505, 0.2505]),
}

RTOL, ATOL = 1e-7, 1e-9


def rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = (FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
          - FIXED["delta"] * E - mu * E * T)
    dR = beta * T - FIXED["kdeg"] * R
    return [dT, dE, dR]


def solve_theta(theta, t_eval):
    y0 = [FIXED["T0"], FIXED["E0"], FIXED["R0"]]
    sol = solve_ivp(rhs, (0.0, 30.0), y0, args=(theta,), t_eval=t_eval,
                    method="RK45", rtol=RTOL, atol=ATOL)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(f"solve_ivp falló: {sol.message}")
    return sol.y.T  # (n_t, 3)


def fit_one(args):
    """Un ajuste paciente x escenario. Devuelve dict serializable."""
    scenario, patient, data_dir = args
    t_start = time.time()
    df = pd.read_csv(Path(data_dir) / f"{scenario}.csv")
    sub = df[df["patient_id"] == patient].sort_values("t")
    t_obs = sub["t"].to_numpy(float)
    y_obs = sub[["T_obs", "E_obs", "R_obs"]].to_numpy(float)
    y_clean = sub[["T_clean", "E_clean", "R_clean"]].to_numpy(float)

    def residuals(theta):
        try:
            pred = solve_theta(theta, t_obs)
        except RuntimeError:
            return np.full(y_obs.size, 1e3)
        return (pred - y_obs).ravel()

    best, starts_info = None, {}
    for name, x0 in STARTS.items():
        try:
            res = least_squares(residuals, x0, bounds=(BOUNDS_LO, BOUNDS_HI),
                                method="trf", xtol=1e-10, ftol=1e-10,
                                gtol=1e-10, max_nfev=300)
            sse = float(np.sum(res.fun ** 2))
            starts_info[name] = {"sse": sse, "nfev": int(res.nfev),
                                 "success": bool(res.success),
                                 "theta": [float(v) for v in res.x]}
            if best is None or sse < best["sse"]:
                best = {"theta": res.x, "sse": sse, "start": name,
                        "nfev": int(res.nfev), "success": bool(res.success)}
        except Exception as exc:  # noqa: BLE001 - registrar y seguir
            starts_info[name] = {"sse": None, "nfev": 0, "success": False,
                                 "error": str(exc)}
    if best is None:
        return {"scenario": scenario, "patient": patient, "success": False,
                "error": "los 4 inicios fallaron", "starts": starts_info,
                "elapsed_s": time.time() - t_start}

    theta_hat = best["theta"]
    pred_obs = solve_theta(theta_hat, t_obs)
    rmse_fit = float(np.sqrt(np.mean((pred_obs - y_obs) ** 2)))
    rmse_clean = float(np.sqrt(np.mean((pred_obs - y_clean) ** 2)))
    # RMSE denso vs limpia (malla de 61 puntos, como E1 train.py).
    t_dense = np.linspace(0.0, 30.0, 61)
    clean_dense = np.column_stack([
        np.interp(t_dense, t_obs, y_clean[:, j]) for j in range(3)])
    # Nota: la limpia densa real está en trajectories_clean.csv; la
    # interpolación desde *_clean en t_obs es una aproximación solo si
    # no hay densa. Se corrige en aggregate usando trajectories_clean.
    pred_dense = solve_theta(theta_hat, t_dense)
    rmse_dense_interp = float(np.sqrt(np.mean((pred_dense - clean_dense) ** 2)))
    return {
        "scenario": scenario, "patient": patient, "success": True,
        "theta_hat": {p: float(v) for p, v in zip(PARAMS, theta_hat)},
        "sse": best["sse"], "best_start": best["start"],
        "nfev_best": best["nfev"], "rmse_fit_vs_obs": rmse_fit,
        "rmse_traj_vs_clean": rmse_clean,
        "rmse_dense_vs_clean_interp": rmse_dense_interp,
        "starts": starts_info, "elapsed_s": time.time() - t_start,
    }


def _worker(job):
    return fit_one(job)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--all-scenarios", action="store_true")
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--all-patients", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--out-dir", type=Path, default=HERE / "fits")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true",
                    help="Rehacer ajustes aunque ya exista fit.json")
    args = ap.parse_args()

    all_scen = [f"scenario_n{n:02d}_noise{nz:02d}"
                for n in (5, 10, 15, 20) for nz in (0, 5, 10, 20)]
    scenarios = all_scen if args.all_scenarios else (args.scenarios or [])
    patients = ([f"P{i:03d}" for i in range(32)] if args.all_patients
                else (args.patients or []))
    if not scenarios or not patients:
        raise SystemExit("Indica --scenarios/--all-scenarios y "
                         "--patients/--all-patients.")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, p, str(args.data_dir)) for s in scenarios for p in patients]
    if not args.force:
        jobs = [j for j in jobs
                if not (out_dir / j[0] / j[1] / "fit.json").exists()]
        n_skip = len(scenarios) * len(patients) - len(jobs)
        if n_skip:
            print(f"Se omiten {n_skip} ajustes ya hechos "
                  f"(usa --force para rehacerlos)", flush=True)
    print(f"Ajustes a correr: {len(jobs)} ({len(scenarios)} escenarios x "
          f"{len(patients)} pacientes), {len(STARTS)} inicios c/u, "
          f"{args.n_jobs} workers", flush=True)
    t0 = time.time()
    results = []

    def _save(r):
        d = out_dir / r["scenario"] / r["patient"]
        d.mkdir(parents=True, exist_ok=True)
        (d / "fit.json").write_text(json.dumps(r, indent=2))

    if args.n_jobs > 1:
        from multiprocessing import Pool
        with Pool(args.n_jobs) as pool:
            for i, r in enumerate(pool.imap_unordered(_worker, jobs), 1):
                results.append(r)
                _save(r)  # escritura incremental: reanudable ante cortes
                if i % 16 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  ({time.time()-t0:.0f} s)",
                          flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            r = fit_one(job)
            results.append(r)
            _save(r)
            if i % 16 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ({time.time()-t0:.0f} s)",
                      flush=True)
    elapsed = time.time() - t0
    n_ok = sum(1 for r in results if r.get("success"))
    n_fail = len(results) - n_ok
    print(f"Hecho: {n_ok}/{len(results)} éxitos, {n_fail} fallos, "
          f"{elapsed:.1f} s ({elapsed/max(len(results),1):.2f} s/ajuste)")
    # Releer todos los fit.json del out-dir para el resumen (incluye
    # ajustes de corridas anteriores omitidos con --force ausente).
    rows = []
    for s in scenarios:
        for p in patients:
            fp = out_dir / s / p / "fit.json"
            if not fp.exists():
                continue
            r = json.loads(fp.read_text())
            row = {"scenario": r["scenario"], "patient": r["patient"],
                   "success": r.get("success"), "sse": r.get("sse"),
                   "best_start": r.get("best_start"),
                   "rmse_fit_vs_obs": r.get("rmse_fit_vs_obs"),
                   "rmse_traj_vs_clean": r.get("rmse_traj_vs_clean"),
                   "rmse_dense_interp": r.get("rmse_dense_vs_clean_interp"),
                   "elapsed_s": r.get("elapsed_s")}
            for par in PARAMS:
                row[f"theta_{par}"] = (r.get("theta_hat") or {}).get(par)
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "fits_summary.csv", index=False)
    meta = {"scenarios": scenarios, "patients": patients,
            "n_fits": len(results), "n_success": n_ok, "n_fail": n_fail,
            "elapsed_s": elapsed, "starts": list(STARTS),
            "bounds_lo": BOUNDS_LO.tolist(), "bounds_hi": BOUNDS_HI.tolist(),
            "rtol": RTOL, "atol": ATOL, "method": "least_squares/trf",
            "objective": "SSE crudo sin ponderar vs *_obs"}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Resultados en: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
