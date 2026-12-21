#!/usr/bin/env python3
"""Agrega los resultados del piloto ROOT_CAUSE en summary.csv/json.

Lee metrics.json de results/root_cause/<config>/... y los baselines
existentes (uq_fix P000, conformal/train P001-P003, C_tlr3/tlr5 P000).
Para los baselines, el error IC y el PICP denso se recomputan desde
predictions.csv + trajectories_clean.csv (mismos cálculos que train.py).
Salida: results/root_cause/summary.csv y summary.json, y tabla impresa.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE / "results" / "root_cause"
DATA = HERE.parent / "dataset" / "data"
GT = pd.read_csv(DATA / "ground_truth.csv").set_index("patient_id")
TRAJ = pd.read_csv(DATA / "trajectories_clean.csv")
Y0 = np.array([0.1, 0.2, 0.0])
T_GRID = np.linspace(0, 30, 61)


def dense_metrics(patient, pred_path):
    """PICP/MPIW/RMSE densos desde predictions.csv (malla 61 pts)."""
    pred = pd.read_csv(pred_path)
    sub = TRAJ[TRAJ["patient_id"] == patient].sort_values("t")
    clean = np.stack([np.interp(T_GRID, sub["t"], sub[c])
                      for c in ["T", "E", "R"]], axis=1)
    mean = pred[["T_mean", "E_mean", "R_mean"]].to_numpy()
    std = np.maximum(pred[["T_std", "E_std", "R_std"]].to_numpy(), 1e-6)
    lo, hi = mean - 1.96 * std, mean + 1.96 * std
    picp = ((clean >= lo) & (clean <= hi)).mean(axis=0)
    mpiw = (hi - lo).mean(axis=0)
    rmse = float(np.sqrt(np.mean((clean - mean) ** 2)))
    ic_pred = mean[0]
    return picp, mpiw, rmse, ic_pred - Y0


def row_from_metrics(m, config, patient, scenario):
    true = GT.loc[patient]
    tm = m["theta_mean"]
    err = {k: tm[k] - float(true[k]) for k in ["rho", "alpha", "beta", "mu"]}
    picp = np.mean([m["picp_T"], m["picp_E"], m["picp_R"]])
    mpiw = np.mean([m["mpiw_T"], m["mpiw_E"], m["mpiw_R"]])
    picp_d = np.mean([m["picp_dense_T"], m["picp_dense_E"], m["picp_dense_R"]]) \
        if "picp_dense_T" in m else np.nan
    mpiw_d = np.mean([m["mpiw_dense_T"], m["mpiw_dense_E"], m["mpiw_dense_R"]]) \
        if "mpiw_dense_T" in m else np.nan
    ic = m.get("ic_error_t0", {})
    return {
        "config": config, "patient": patient, "scenario": scenario,
        "epochs": m.get("epochs"), "theta_lr_mult": m.get("theta_lr_mult", 1.0),
        "lambda_ic": m.get("lambda_ic", 0.0), "scale_data": m.get("scale_data", False),
        "err_rho": err["rho"], "err_alpha": err["alpha"],
        "err_beta": err["beta"], "err_mu": err["mu"],
        "rmse_obs": m["rmse_traj_vs_clean"],
        "rmse_dense": m.get("rmse_dense_vs_clean", np.nan),
        "picp_obs": picp, "picp_T": m["picp_T"], "picp_E": m["picp_E"],
        "picp_R": m["picp_R"],
        "mpiw_obs": mpiw, "mpiw_T": m["mpiw_T"], "mpiw_E": m["mpiw_E"],
        "mpiw_R": m["mpiw_R"],
        "picp_dense": picp_d, "mpiw_dense": mpiw_d,
        "ece_obs": m["ece_trajectory"],
        "ece_dense": m.get("ece_dense", np.nan),
        "ic_err_T": ic.get("T", np.nan), "ic_err_E": ic.get("E", np.nan),
        "ic_err_R": ic.get("R", np.nan),
        "theta_std_rho": m["theta_std"]["rho"],
    }


def add_baseline(rows, config, base_dir, patient, scenario):
    """Baseline sin ic_error/dense en metrics.json: recomputar."""
    d = Path(base_dir)
    m = json.loads((d / "metrics.json").read_text())
    row = row_from_metrics(m, config, patient, scenario)
    picp_d, mpiw_d, rmse_d, ic_err = dense_metrics(patient, d / "predictions.csv")
    row["picp_dense"] = float(np.mean(picp_d))
    row["mpiw_dense"] = float(np.mean(mpiw_d))
    row["rmse_dense"] = rmse_d
    row["ic_err_T"], row["ic_err_E"], row["ic_err_R"] = [float(v) for v in ic_err]
    row["picp_dense_T"], row["picp_dense_E"], row["picp_dense_R"] = \
        [float(v) for v in picp_d]
    rows.append(row)


def main():
    rows = []
    # --- Nuevas corridas ROOT_CAUSE ---
    for cfg_dir in sorted((ROOT).iterdir()):
        if not cfg_dir.is_dir():
            continue
        for run_dir in sorted(cfg_dir.iterdir()):
            mj = run_dir / "metrics.json"
            if not mj.exists():
                print("FALTA", run_dir)
                continue
            m = json.loads(mj.read_text())
            patient, scenario = run_dir.name.split("_scenario_")
            scenario = f"scenario_{scenario}.csv"
            rows.append(row_from_metrics(m, cfg_dir.name, patient, scenario))
    # --- Baselines A y C (UQ_FIX P000 + conformal/train P001-P003) ---
    for patient in ["P000", "P001", "P002", "P003"]:
        for scenario in ["scenario_n10_noise00.csv", "scenario_n10_noise10.csv"]:
            for variant in ["A", "C"]:
                if patient == "P000":
                    d = HERE / "results" / "uq_fix" / f"{variant}_{scenario[9:-4]}"
                else:
                    d = (HERE / "results" / "conformal" / "train"
                         / f"{variant}_{scenario[:-4]}_{patient}")
                add_baseline(rows, variant, d, patient, scenario)
    # --- C con theta-lr 3 y 5 (P000, 500 épocas, ya medido antes) ---
    for tlr in ["tlr3", "tlr5"]:
        for scenario in ["scenario_n10_noise00.csv", "scenario_n10_noise10.csv"]:
            d = HERE / "results" / "uq_fix" / f"C_{tlr}_{scenario[9:-4]}"
            if d.exists():
                add_baseline(rows, f"C_{tlr}", d, "P000", scenario)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "summary.csv", index=False)
    (ROOT / "summary.json").write_text(
        json.dumps(df.replace({np.nan: None}).to_dict("records"), indent=2))
    print(f"{len(df)} filas en summary.csv")
    # Tabla agregada por config x escenario (media sobre P000-P003)
    agg = df.groupby(["config", "scenario"]).agg(
        err_rho_abs=("err_rho", lambda s: np.mean(np.abs(s))),
        err_rho=("err_rho", "mean"),
        err_alpha_abs=("err_alpha", lambda s: np.mean(np.abs(s))),
        err_beta_abs=("err_beta", lambda s: np.mean(np.abs(s))),
        err_mu_abs=("err_mu", lambda s: np.mean(np.abs(s))),
        rmse_dense=("rmse_dense", "mean"),
        picp_dense=("picp_dense", "mean"),
        mpiw_dense=("mpiw_dense", "mean"),
        ece_dense=("ece_dense", "mean"),
        ic_err_T_abs=("ic_err_T", lambda s: np.mean(np.abs(s))),
        ic_err_E_abs=("ic_err_E", lambda s: np.mean(np.abs(s))),
        ic_err_R_abs=("ic_err_R", lambda s: np.mean(np.abs(s))),
    ).round(4)
    print(agg.to_string())
    agg.to_csv(ROOT / "summary_by_config.csv")


if __name__ == "__main__":
    main()
