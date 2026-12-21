#!/usr/bin/env python3
"""Análisis combinado del barrido lambda con física corregida.

Combina lambda_pilot_per_patient.csv (P000-P007, 5 lambdas) con
lambda_full_per_patient.csv (P008-P031, lambdas 0.1/1/10) y
recalcula agregados sobre los 32 pacientes donde corresponde.
Produce además la tabla de comparación contra H2 original
(física rota, n=8), el brazo C del piloto IC (física corregida,
lambda=1, n=8) y E1 (física rota, lambda=1, n=32).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BINN_DIR = ROOT / "binn"
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(BINN_DIR / "models"))
from models.binn_ensemble import (  # noqa: E402
    THETA_NAMES, gsi_from_param_metrics, nmae, r2_score, smape,
)


def aggregate_flat(flat):
    rows = []
    for (sc, lam), grp in flat.groupby(["scenario", "lambda_phys"]):
        metrics, row = [], dict(scenario=sc, lambda_phys=lam,
                                n=int(grp["patient"].nunique()))
        for param in THETA_NAMES:
            sub = grp[grp.param == param]
            tv = sub["true"].to_numpy(float)
            pv = sub["pred"].to_numpy(float)
            m = dict(r2=float(r2_score(tv, pv)), nmae=float(nmae(tv, pv)),
                     smape=float(smape(tv, pv)),
                     mae=float(np.mean(np.abs(tv - pv))))
            metrics.append(m)
            for k, v in m.items():
                row[f"{param}_{k}"] = v
            row[f"{param}_pred_mean"] = float(np.mean(pv))
            row[f"{param}_pred_std"] = float(np.std(pv))
        row["gsi"] = float(gsi_from_param_metrics(metrics))
        row["rmse_dense_mean"] = float(grp.groupby("patient")["rmse_dense"]
                                       .first().mean())
        row["rmse_traj_mean"] = float(grp.groupby("patient")["rmse_traj"]
                                      .first().mean())
        row["loss_phys_final_mean"] = float(grp.groupby("patient")
                                            ["loss_phys_final"].first().mean())
        row["loss_data_final_mean"] = float(grp.groupby("patient")
                                            ["loss_data_final"].first().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    pilot = pd.read_csv(HERE / "lambda_pilot_per_patient.csv")
    full = pd.read_csv(HERE / "lambda_full_per_patient.csv")
    merged = pd.concat([pilot, full], ignore_index=True)
    merged = merged.drop_duplicates(
        subset=["patient", "scenario", "lambda_phys", "param"])
    merged.to_csv(HERE / "lambda_merged_per_patient.csv", index=False)
    agg32 = aggregate_flat(merged)
    agg32.to_csv(HERE / "lambda_merged_per_scenario.csv", index=False)
    print("== Agregados combinados (32 pacientes donde hay extensión; "
          "lambdas 0 y 100 solo piloto n=8) ==")
    cols = ["scenario", "lambda_phys", "n", "gsi", "rmse_dense_mean",
            "rho_r2", "alpha_r2", "beta_r2", "mu_r2",
            "rho_mae", "alpha_mae", "beta_mae", "mu_mae",
            "loss_phys_final_mean"]
    print(agg32[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- comparación contra H2 rota, brazo C y E1 ----
    # H2 rota: recalcular R²/NMAE/SMAPE/MAE/GSI desde failure_summary.csv
    # (true/pred por paciente, n=8), con las mismas fórmulas.
    h2s = pd.read_csv(ROOT / "e2" / "failure" / "failure_summary.csv")
    h2s = h2s[h2s.exp == "H2_lambda"].copy()
    h2s["scenario"] = h2s["scenario"].str.replace("scenario_", "")
    h2_flat = h2s.rename(columns={"rmse_dense": "rmse_dense",
                                  "rmse_traj": "rmse_traj"})
    h2_flat["loss_phys_final"] = np.nan
    h2_flat["loss_data_final"] = np.nan
    h2_agg = aggregate_flat(h2_flat)
    h2_agg["fuente"] = "H2_fisica_rota_n8"
    ic = pd.read_csv(ROOT / "e2" / "ic_construction" / "ic_per_scenario.csv")
    ic["scenario"] = ic["scenario"].str.replace("equi_", "scenario_")
    piv = []
    for _, r in h2_agg.iterrows():
        piv.append(dict(fuente="H2_fisica_rota_n8", scenario=r["scenario"],
                        lambda_phys=float(r["lambda_phys"]),
                        gsi=float(r["gsi"]),
                        rho_r2=float(r["rho_r2"]), alpha_r2=float(r["alpha_r2"]),
                        beta_r2=float(r["beta_r2"]), mu_r2=float(r["mu_r2"]),
                        rho_mae=float(r["rho_mae"]), alpha_mae=float(r["alpha_mae"]),
                        beta_mae=float(r["beta_mae"]), mu_mae=float(r["mu_mae"]),
                        rmse_dense_mean=float(r["rmse_dense_mean"])))
    for method in ["fixedphys_joint", "binn_joint_A"]:
        sub = ic[ic.method == method]
        for sc, grp in sub.groupby("scenario"):
            d = dict(fuente=f"IC_{method}_n{int(grp['n'].iloc[0])}",
                     scenario=sc, lambda_phys=1.0,
                     gsi=float(grp["gsi"].iloc[0]))
            for _, r in grp.iterrows():
                d[f"{r['param']}_r2"] = float(r["r2"])
                d[f"{r['param']}_mae"] = float(r["mae"])
            piv.append(d)
    for _, r in agg32.iterrows():
        piv.append(dict(fuente=f"FIXED_n{int(r['n'])}",
                        scenario=r["scenario"], lambda_phys=float(r["lambda_phys"]),
                        gsi=float(r["gsi"]),
                        rho_r2=float(r["rho_r2"]), alpha_r2=float(r["alpha_r2"]),
                        beta_r2=float(r["beta_r2"]), mu_r2=float(r["mu_r2"]),
                        rho_mae=float(r["rho_mae"]), alpha_mae=float(r["alpha_mae"]),
                        beta_mae=float(r["beta_mae"]), mu_mae=float(r["mu_mae"]),
                        rmse_dense_mean=float(r["rmse_dense_mean"])))
    comp = pd.DataFrame(piv)
    comp.to_csv(HERE / "lambda_comparison.csv", index=False)
    print("\n== Comparación (GSI y R² por parámetro) ==")
    print(comp[["fuente", "scenario", "lambda_phys", "gsi", "rho_r2",
                "alpha_r2", "beta_r2", "mu_r2", "rmse_dense_mean"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nArchivos: lambda_merged_per_patient.csv, "
          "lambda_merged_per_scenario.csv, lambda_comparison.csv")


if __name__ == "__main__":
    main()
