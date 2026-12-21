#!/usr/bin/env python3
"""Agrega el piloto IC por construcción y lo compara con:
  - BINN conjunta A de E1 (física rota),
  - brazo C fixedphys_joint (física correcta, sin IC),
  - two-stage sin IC (TWO_STAGE.md),
  - ODE directo (E2).
Métricas del Maestro v1.0 (R², NMAE, SMAPE, MAE, GSI) por método,
escenario y parámetro, con n=8 pacientes (piloto: R² ruidoso; las
conclusiones se apoyan en MAE/NMAE y patrones repetidos).
Además: RMSE denso global, por variable y por ventana (0-10, 10-20,
20-30), error IC t=0, mínimo de la predicción densa por variable,
y correlación entre RMSE denso de la red (etapa 1) y error |theta|
para los brazos two-stage (con y sin IC).

Salidas: ic_per_patient.csv, ic_per_scenario.csv, ic_traj.csv,
ic_analysis.txt.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BINN_DIR = ROOT / "binn"
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(ROOT / "e2" / "twostage"))
from models.binn_ensemble import gsi_from_param_metrics, nmae, r2_score  # noqa: E402
from models.binn_ensemble import rmse, smape  # noqa: E402
from analyze_twostage import aggregate  # noqa: E402

THETA = ["rho", "alpha", "beta", "mu"]
SCEN_MAP = {
    "equi_n10_noise00": "scenario_n10_noise00",
    "equi_n10_noise10": "scenario_n10_noise10",
    "equi_n20_noise00": "scenario_n20_noise00",
    "equi_n20_noise10": "scenario_n20_noise10",
}
# método -> (archivo de theta, clave en el json)
ARM_METHOD = {
    "A": "ic_joint",
    "C": "fixedphys_joint",
    "D": "ic_joint_tnorm",
}


def load_ic(out_dir: Path):
    rows, traj = [], []
    for arm in ["A", "B", "C", "D", "E"]:
        for s2 in sorted((out_dir / "runs" / arm).rglob("stage2.json")):
            scen, pat = s2.parent.parent.name, s2.parent.name
            d = json.loads(s2.read_text())
            s1 = json.loads((s2.parent / "stage1.json").read_text())
            method = ("ic_twostage_free" if arm == "B"
                      else "ic_twostage_tnorm_free")
            for key, mname in [("fit_free", method),
                               ("fit_mu_fixed", method + "_mufix")]:
                fit = d[key]
                if not fit.get("success"):
                    continue
                for p in THETA:
                    rows.append({"method": mname, "scenario": scen,
                                 "patient": pat, "param": p,
                                 "true": d["theta_true"][p],
                                 "pred": fit["theta_hat"][p]})
            traj.append({"method": method, "scenario": scen, "patient": pat,
                         "rmse_dense_stage1_net":
                             d["rmse_dense_stage1_net"],
                         "rmse_dense_fit_free": d["rmse_dense_fit_free"],
                         "rmse_dense_fit_mu_fixed":
                             d["rmse_dense_fit_mu_fixed"],
                         "ic_err_T": s1["ic_error_t0"]["T"],
                         "ic_err_E": s1["ic_error_t0"]["E"],
                         "ic_err_R": s1["ic_error_t0"]["R"],
                         "dense_min_T": s1.get("dense_min_T"),
                         "dense_min_E": s1.get("dense_min_E"),
                         "dense_min_R": s1.get("dense_min_R")})
        for mj in sorted((out_dir / "runs" / arm).rglob("metrics.json")):
            scen, pat = mj.parent.parent.name, mj.parent.name
            d = json.loads(mj.read_text())
            method = ARM_METHOD[arm]
            for p in THETA:
                rows.append({"method": method, "scenario": scen,
                             "patient": pat, "param": p,
                             "true": d["theta_true"][p],
                             "pred": d["theta_mean"][p]})
            traj.append({"method": method, "scenario": scen, "patient": pat,
                         "rmse_dense": d.get("rmse_dense_vs_clean"),
                         "rmse_traj": d.get("rmse_traj_vs_clean"),
                         "ic_err_T": d["ic_error_t0"]["T"],
                         "ic_err_E": d["ic_error_t0"]["E"],
                         "ic_err_R": d["ic_error_t0"]["R"],
                         "dense_min_T": d.get("dense_min_T"),
                         "dense_min_E": d.get("dense_min_E"),
                         "dense_min_R": d.get("dense_min_R")})
    return pd.DataFrame(rows), pd.DataFrame(traj)


def load_comparators(patients):
    rows = []
    e1 = pd.read_csv(ROOT / "binn" / "results" / "e1" / "e1_per_patient.csv")
    e1 = e1[(e1["variant"] == "A") & (e1["patient"].isin(patients))]
    for _, r in e1.iterrows():
        rows.append({"method": "binn_joint_A", "scenario": r["scenario"],
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    ode = pd.read_csv(ROOT / "e2" / "ode_baseline" / "ode_per_patient.csv")
    ode = ode[ode["patient"].isin(patients)]
    for _, r in ode.iterrows():
        rows.append({"method": "ode_direct", "scenario": r["scenario"],
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    ts = pd.read_csv(ROOT / "e2" / "twostage" / "twostage_per_patient.csv")
    ts = ts[ts["patient"].isin(patients)]
    inv = {v: k for k, v in SCEN_MAP.items()}
    for _, r in ts.iterrows():
        scen = r["scenario"]
        if scen.startswith("early"):
            continue
        rows.append({"method": r["method"],
                     "scenario": inv.get(scen, scen),
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    return pd.DataFrame(rows)


def windowed_rmse(out_dir: Path):
    """RMSE denso por variable y ventana desde predictions.csv."""
    traj = pd.read_csv(ROOT / "dataset" / "data" / "trajectories_clean.csv")
    out = []
    for pred_f in sorted((out_dir / "runs").rglob("predictions.csv")):
        arm, scen, pat = (pred_f.parent.parent.parent.name,
                          pred_f.parent.parent.name, pred_f.parent.name)
        pred = pd.read_csv(pred_f)
        sub = traj[traj["patient_id"] == pat].sort_values("t")
        grid = pred["t"].to_numpy(float)
        for v in ["T", "E", "R"]:
            clean = np.interp(grid, sub["t"].to_numpy(float),
                              sub[v].to_numpy(float))
            err = pred[f"{v}_mean"].to_numpy(float) - clean
            row = {"arm": arm, "scenario": scen, "patient": pat,
                   "var": v, "rmse_dense": float(np.sqrt(np.mean(err ** 2))),
                   "min_pred": float(pred[f"{v}_mean"].min())}
            for lo, hi in [(0, 10), (10, 20), (20, 30)]:
                m = (grid >= lo) & (grid <= hi)
                row[f"rmse_{lo}_{hi}"] = float(
                    np.sqrt(np.mean(err[m] ** 2)))
            out.append(row)
    return pd.DataFrame(out)


def main():
    out_dir = HERE
    rows, traj = load_ic(out_dir)
    if rows.empty:
        raise SystemExit("Sin resultados en runs/")
    patients = sorted(rows["patient"].unique())
    comp = load_comparators(patients)
    comp["scenario"] = comp["scenario"].map(
        lambda s: {v: k for k, v in SCEN_MAP.items()}.get(s, s))
    # Comparadores solo en los 4 escenarios del piloto.
    comp = comp[comp["scenario"].isin(SCEN_MAP.keys())]
    all_rows = pd.concat([rows, comp], ignore_index=True)
    rows.to_csv(out_dir / "ic_per_patient.csv", index=False)
    agg = aggregate(all_rows)
    agg.to_csv(out_dir / "ic_per_scenario.csv", index=False)
    traj.to_csv(out_dir / "ic_traj.csv", index=False)
    win = windowed_rmse(out_dir)
    win.to_csv(out_dir / "ic_traj_windows.csv", index=False)

    piv = agg.pivot_table(index=["scenario"], columns="method",
                          values="gsi", aggfunc="first")
    comp_wide = agg.pivot_table(index=["scenario", "param"],
                                columns="method", values="r2",
                                aggfunc="first")
    mae_wide = agg.pivot_table(index=["scenario", "param"],
                               columns="method", values="mae",
                               aggfunc="first")
    with open(out_dir / "ic_analysis.txt", "w") as f:
        f.write("IC POR CONSTRUCCIÓN: agregación (piloto, "
                f"{len(patients)} pacientes)\n")
        f.write(f"Pacientes: {patients}\n\n")
        f.write("GSI por método y escenario:\n")
        f.write(piv.round(3).to_string())
        f.write("\n\nR² por escenario y parámetro:\n")
        f.write(comp_wide.round(3).to_string())
        f.write("\n\nMAE por escenario y parámetro:\n")
        f.write(mae_wide.round(4).to_string())
        f.write("\n\nRMSE denso medio por método y escenario:\n")
        t = traj.copy()
        t["rmse"] = t["rmse_dense"].fillna(t["rmse_dense_stage1_net"])
        f.write(t.groupby(["method", "scenario"])["rmse"].mean()
                .round(4).to_string())
        f.write("\n\nError IC |t=0| medio por método:\n")
        f.write(t.groupby("method")[["ic_err_T", "ic_err_E", "ic_err_R"]]
                .mean().round(4).to_string())
        f.write("\n\nRMSE denso por variable y ventana (media, todos):\n")
        f.write(win.groupby(["arm", "var"])[
            ["rmse_dense", "rmse_0_10", "rmse_10_20",
             "rmse_20_30"]].mean().round(4).to_string())
        f.write("\n\nMínimo de predicción densa por variable (¿negativos?):\n")
        f.write(win.groupby(["arm", "var"])["min_pred"].min()
                .round(4).to_string())
        f.write("\n")
    print(piv.round(3).to_string())
    print("\nRMSE denso medio por método:")
    t = traj.copy()
    t["rmse"] = t["rmse_dense"].fillna(t["rmse_dense_stage1_net"])
    print(t.groupby(["method", "scenario"])["rmse"].mean().round(4).to_string())


if __name__ == "__main__":
    main()
