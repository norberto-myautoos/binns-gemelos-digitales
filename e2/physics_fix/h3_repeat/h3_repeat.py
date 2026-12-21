#!/usr/bin/env python3
"""Repetir el control H3 con la física CORREGIDA (E2, physics_fix).

H3 original (WHY_BINN_FAILS.md §4, física rota): theta inicializado en
su valor verdadero, el optimizador se aleja en 8/8 pacientes (distancia
media 0.176; rho final medio 0.509; MAE rho 0.139). Veredicto original:
H3 refutada como explicación (theta sí se mueve, y se aleja del valor
verdadero). La pregunta es si eso era un artefacto del residual roto.

Diseño: BINN conjunta, theta libre, variante A, 500 épocas, 5 miembros
por ensemble, lambda_phys=1, mismos seeds que E1/H3. Controles:
 trueinit: theta_init = theta verdadero de cada paciente.
 infinit: theta_init = theta inferido en E1 (mismo escenario).
 grad:   1 miembro, P000-P002, lambda 1 y 10, gradientes por época.
Escenarios equi n10/n20, ruido 0%/10%. Piloto P000-P007; extensión
opcional a los 32 pacientes (--patients all) para trueinit.

Reutiliza failure_experiments.train_ensemble (mismo bucle que train.py);
el único cambio respecto a H3 es que BINN.physics_residual ya es el
corregido (por componente). Salidas en e2/physics_fix/h3_repeat/.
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
ROOT = HERE.parent.parent.parent  # binns-v1/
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

SCENARIOS = ["scenario_n10_noise00", "scenario_n10_noise10",
             "scenario_n20_noise00", "scenario_n20_noise10"]
PILOT = [f"P{i:03d}" for i in range(8)]
RANGES = {"rho": 0.4, "alpha": 0.9, "beta": 0.19, "mu": 0.19}  # rangos dataset


def all_patients():
    gt = pd.read_csv(ROOT / "dataset" / "data" / "ground_truth.csv")
    return list(gt["patient_id"])


def build_jobs(patients, controls, scenarios, with_grads=False):
    jobs = []
    for ctrl, mode, var in controls:
        for sc in scenarios:
            for p in patients:
                jobs.append(("H3_repeat", p, sc, 500, 1.0, mode, None,
                             None, False, 5, 0, var,
                             f"{var}/{sc}/{p}"))
    if with_grads:
        for lam in [1.0, 10.0]:
            for p in ["P000", "P001", "P002"]:
                jobs.append(("H3_repeat_grad", p, "scenario_n10_noise00",
                             500, lam, "center", None, None, True, 1, 0,
                             f"grad_lam{lam}", f"grad_lam{lam}/{p}"))
    return jobs


def distance_stats(records):
    """Distancia recorrida por theta desde su inicio, por registro."""
    rows = []
    for r in records:
        init = r["theta_init_per_member"][0]
        if init is None:  # corridas grad (inicio = centro por defecto)
            init = dict(THETA_INIT)
        fin = r["theta_mean"]
        d_raw = float(np.sqrt(sum((fin[k] - init[k]) ** 2 for k in THETA_NAMES)))
        d_norm = float(np.sqrt(sum(((fin[k] - init[k]) / RANGES[k]) ** 2
                                   for k in THETA_NAMES)))
        row = dict(patient=r["patient"], scenario=r["scenario"],
                   variant=r["variant"], dist_raw=d_raw, dist_norm=d_norm,
                   rmse_dense=r.get("rmse_dense_vs_clean"))
        for k in THETA_NAMES:
            row[f"init_{k}"] = float(init[k])
            row[f"final_{k}"] = float(fin[k])
            row[f"true_{k}"] = float(r["theta_true"][k])
            row[f"delta_{k}"] = float(fin[k] - init[k])
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(records, out_prefix):
    flat = []
    for r in records:
        for param in THETA_NAMES:
            flat.append(dict(patient=r["patient"], scenario=r["scenario"],
                             variant=r["variant"], param=param,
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
    for (sc, var), grp in flat_df.groupby(["scenario", "variant"]):
        recs = [r for r in records if r["scenario"] == sc
                and r["variant"] == var]
        metrics = []
        row = dict(scenario=sc, variant=var, n=len(recs))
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
    dist_df = distance_stats(records)
    dist_df.to_csv(HERE / f"{out_prefix}_distance.csv", index=False)
    return flat_df, agg_df, dist_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patients", choices=["pilot", "rest", "all"],
                    default="pilot")
    ap.add_argument("--controls", type=str, default="trueinit,infinit",
                    help="trueinit, infinit (separados por coma).")
    ap.add_argument("--grads", action="store_true",
                    help="Incluir corridas de gradientes (P000-P002, 1 miembro).")
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()
    patients = (PILOT if args.patients == "pilot"
                else [f"P{i:03d}" for i in range(8, 32)] if args.patients == "rest"
                else all_patients())
    controls = []
    if "trueinit" in args.controls:
        controls.append(("trueinit", "true", "trueinit"))
    if "infinit" in args.controls:
        controls.append(("infinit", "inferred", "infinit"))
    jobs = build_jobs(patients, controls, SCENARIOS, with_grads=args.grads)
    print(f"H3 repetida (física corregida): {len(jobs)} trabajos "
          f"({len(patients)} pacientes x {len(SCENARIOS)} escenarios "
          f"x controles {args.controls}, grads={args.grads}), "
          f"{args.workers} workers")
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
    # Las corridas grad no entran en los agregados de theta (su inicio
    # es el centro y son de 1 miembro); sus gradientes van aparte.
    ctrl_results = [r for r in results if r["variant"] in ("trueinit", "infinit")]
    flat_df, agg_df, dist_df = aggregate(ctrl_results, f"h3_{args.tag}")
    print(agg_df.to_string(index=False))
    print(dist_df.groupby(["scenario", "variant"])[
        ["dist_raw", "dist_norm"]].mean().to_string())
    print(f"OK: {len(results)}/{len(jobs)} en {elapsed / 60:.1f} min; "
          f"fallos: {len(failures)}")
    (HERE / f"run_{args.tag}_meta.json").write_text(json.dumps(
        dict(n_jobs=len(jobs), n_ok=len(results), n_fail=len(failures),
             elapsed_min=elapsed / 60, patients=patients,
             controls=args.controls, scenarios=SCENARIOS,
             failures=[str(f) for f in failures]), indent=2))


if __name__ == "__main__":
    main()
