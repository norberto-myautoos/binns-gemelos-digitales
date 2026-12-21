#!/usr/bin/env python3
"""Barrido de lambda_phys con la física CORREGIDA (E2, physics_fix).

Repite H2 de WHY_BINN_FAILS.md (física rota) con el residual por
componente corregido en binn/models/binn_ensemble.py.

Diseño: BINN conjunta, theta libre, variante A, 500 épocas,
5 miembros por ensemble, lambda en {0, 0.1, 1, 10, 100},
escenarios equi n10/n20, ruido 0%/10%.
Piloto: P000-P007 (160 ensembles). Extensión opcional a los 32
pacientes (--patients all) para el/los lambda que destaquen.

Reutiliza failure_experiments.train_ensemble (mismo bucle de
entrenamiento que train.py, misma evaluación); el único cambio
respecto a H2 es que BINN.physics_residual ya es el corregido.
Las salidas van a e2/physics_fix/runs/ (no a e2/failure/runs/).
Sin datos reales. No se toca train.py ni sus defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
FAILURE_DIR = ROOT / "e2" / "failure"
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(BINN_DIR / "models"))
sys.path.insert(0, str(FAILURE_DIR))
import failure_experiments as fe  # noqa: E402

# train_ensemble escribe en fe.HERE / "runs" / out_name: redirigirlo aquí.
fe.HERE = HERE

from models.binn_ensemble import (  # noqa: E402
    THETA_NAMES, gsi_from_param_metrics, nmae, r2_score, smape,
)

LAMBDAS = [0.0, 0.1, 1.0, 10.0, 100.0]
SCENARIOS = ["scenario_n10_noise00", "scenario_n10_noise10",
             "scenario_n20_noise00", "scenario_n20_noise10"]
PILOT = [f"P{i:03d}" for i in range(8)]


def all_patients():
    gt = pd.read_csv(ROOT / "dataset" / "data" / "ground_truth.csv")
    return list(gt["patient_id"])


def build_jobs(patients, lambdas, scenarios):
    jobs = []
    for lam in lambdas:
        for sc in scenarios:
            for p in patients:
                jobs.append(("LAM_fixed", p, sc, 500, lam, "center", None,
                             None, False, 5, 0, f"lam{lam}",
                             f"lam{lam}/{sc}/{p}"))
    return jobs


def aggregate(records, out_prefix):
    """Per-patient plano + agregados por (escenario, lambda)."""
    flat = []
    for r in records:
        for param in THETA_NAMES:
            flat.append(dict(patient=r["patient"], scenario=r["scenario"],
                             lambda_phys=r["lambda_phys"], param=param,
                             true=r["theta_true"][param],
                             pred=r["theta_mean"][param],
                             pred_std=r["theta_std"][param],
                             rmse_dense=r.get("rmse_dense_vs_clean"),
                             rmse_traj=r["rmse_traj_vs_clean"],
                             loss_phys_final=float(np.mean(
                                 [lg["loss_phys"] for lg in r["train_logs"]]))
                             if r.get("train_logs") else np.nan,
                             loss_data_final=float(np.mean(
                                 [lg["loss_data"] for lg in r["train_logs"]]))
                             if r.get("train_logs") else np.nan))
    flat_df = pd.DataFrame(flat)
    flat_df.to_csv(HERE / f"{out_prefix}_per_patient.csv", index=False)
    agg = []
    for (sc, lam), grp in flat_df.groupby(["scenario", "lambda_phys"]):
        recs = [r for r in records if r["scenario"] == sc
                and r["lambda_phys"] == lam]
        metrics = []
        row = dict(scenario=sc, lambda_phys=lam, n=len(recs))
        for param in THETA_NAMES:
            tv = grp[grp.param == param]["true"].to_numpy(float)
            pv = grp[grp.param == param]["pred"].to_numpy(float)
            m = dict(r2=float(r2_score(tv, pv)), nmae=float(nmae(tv, pv)),
                     smape=float(smape(tv, pv)),
                     mae=float(np.mean(np.abs(tv - pv))))
            metrics.append(m)
            for k, v in m.items():
                row[f"{param}_{k}"] = v
            row[f"{param}_pred_mean"] = float(np.mean(pv))
            row[f"{param}_pred_std"] = float(np.std(pv))
        row["gsi"] = float(gsi_from_param_metrics(metrics))
        row["rmse_dense_mean"] = float(np.nanmean(
            [r.get("rmse_dense_vs_clean") or np.nan for r in recs]))
        row["rmse_traj_mean"] = float(np.mean(
            [r["rmse_traj_vs_clean"] for r in recs]))
        row["loss_phys_final_mean"] = float(np.nanmean(
            grp.groupby("patient")["loss_phys_final"].first()))
        row["loss_data_final_mean"] = float(np.nanmean(
            grp.groupby("patient")["loss_data_final"].first()))
        agg.append(row)
    agg_df = pd.DataFrame(agg)
    agg_df.to_csv(HERE / f"{out_prefix}_per_scenario.csv", index=False)
    return flat_df, agg_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patients", choices=["pilot", "rest", "all"],
                    default="pilot",
                    help="pilot: P000-P007; rest: P008-P031 (para completar "
                         "los 32 tras el piloto); all: los 32.")
    ap.add_argument("--lambdas", type=str, default="0,0.1,1,10,100",
                    help="Lista separada por comas.")
    ap.add_argument("--scenarios", type=str, default=",".join(SCENARIOS))
    ap.add_argument("--tag", default="pilot",
                    help="Prefijo de los CSV de salida (pilot/full).")
    args = ap.parse_args()
    patients = (PILOT if args.patients == "pilot"
                else [f"P{i:03d}" for i in range(8, 32)] if args.patients == "rest"
                else all_patients())
    lambdas = [float(v) for v in args.lambdas.split(",")]
    scenarios = args.scenarios.split(",")
    jobs = build_jobs(patients, lambdas, scenarios)
    print(f"Barrido lambda (física corregida): {len(jobs)} ensembles "
          f"({len(patients)} pacientes x {len(scenarios)} escenarios "
          f"x {len(lambdas)} lambdas), {args.workers} workers")
    t0 = time.time()
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fe.train_ensemble, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                failures.append((futs[fut], repr(exc)))
                print("FALLO", futs[fut], repr(exc))
    elapsed = time.time() - t0
    flat_df, agg_df = aggregate(results, f"lambda_{args.tag}")
    print(agg_df.to_string(index=False))
    print(f"OK: {len(results)}/{len(jobs)} en {elapsed / 60:.1f} min; "
          f"fallos: {len(failures)}")
    (HERE / f"run_{args.tag}_meta.json").write_text(json.dumps(
        dict(n_jobs=len(jobs), n_ok=len(results), n_fail=len(failures),
             elapsed_min=elapsed / 60, patients=patients,
             lambdas=lambdas, scenarios=scenarios,
             failures=[str(f) for f in failures]), indent=2))


if __name__ == "__main__":
    main()
