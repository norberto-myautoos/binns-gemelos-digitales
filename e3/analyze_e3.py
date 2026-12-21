#!/usr/bin/env python3
"""Agregación y estadística de E3 — contrafactual.

Salidas:
- e3_per_scenario.csv: medias por (método, escenario, variante, intervención).
- e3_ablation.csv: comparación inferred vs beta_only vs rest_only
  (media por método/escenario/intervención, métricas clave).
- e3_true_effect.csv: efecto verdadero por paciente e intervención.
- e3_stats.json: Wilcoxon pareado B vs A (y B vs resto) sobre
  |err_dR_final| y rmse_dense en intervenciones no nulas, con Holm.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import shapiro, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

df = pd.read_csv(HERE / "e3_per_patient.csv")
print(f"filas: {len(df)} | métodos: {sorted(df.method.unique())} | "
      f"escenarios: {sorted(df.scenario.unique())} | variantes: {sorted(df.variant.unique())} | "
      f"intervenciones: {sorted(df.intervention.unique())}")

# --- Sanidad: u0 debe tener err_dT = err_dR = 0 por construcción ---
u0 = df[df.intervention == "u0"]
assert np.allclose(u0.err_dT_final, 0) and np.allclose(u0.err_dR_final, 0), "u0 no es control exacto"
print("sanidad u0: err_dT y err_dR = 0 en", len(u0), "filas. OK")

# --- Efecto verdadero (desde las filas: dT_true/dR_true son iguales en todos los métodos) ---
te = (df[df.variant == "inferred"]
      .groupby(["patient", "intervention"])[["dT_final_true", "dT_max_true", "dR_final_true"]]
      .first().reset_index())
te.to_csv(HERE / "e3_true_effect.csv", index=False)
print("\nEfecto verdadero (32 pacientes):")
for c in ["dT_final_true", "dT_max_true", "dR_final_true"]:
    s = te.groupby("intervention")[c].agg(["mean", "median", "max"])
    print(s.round(4).to_string())

# --- Agregado por escenario ---
agg_cols = ["rmse_T", "rmse_E", "rmse_R", "rmse_dense", "err_T_final", "err_T_max",
            "err_R_final", "err_dT_final", "err_dT_max", "err_dR_final"]
g = df.groupby(["method", "scenario", "variant", "intervention"])
per_scen = g[agg_cols].mean().reset_index()
per_scen["abs_err_dT_final"] = df.assign(a=df.err_dT_final.abs()).groupby(
    ["method", "scenario", "variant", "intervention"])["a"].mean().values
per_scen["abs_err_dR_final"] = df.assign(a=df.err_dR_final.abs()).groupby(
    ["method", "scenario", "variant", "intervention"])["a"].mean().values
per_scen["abs_err_dT_max"] = df.assign(a=df.err_dT_max.abs()).groupby(
    ["method", "scenario", "variant", "intervention"])["a"].mean().values
per_scen["med_rmse_dense"] = g["rmse_dense"].median().values
per_scen.to_csv(HERE / "e3_per_scenario.csv", index=False)

# --- Ablación: inferred vs beta_only vs rest_only ---
abl = per_scen[per_scen.intervention != "u0"].copy()
abl_sum = (abl.groupby(["method", "variant"])[["rmse_dense", "rmse_R", "abs_err_dR_final",
                                               "abs_err_dT_final", "abs_err_dT_max"]]
           .mean().reset_index())
abl_sum.to_csv(HERE / "e3_ablation.csv", index=False)
print("\nAblación (media sobre 4 escenarios x 4 intervenciones no nulas):")
print(abl_sum.round(4).to_string(index=False))

# --- Por nivel de ruido (0% vs 10%), variante inferred, intervenciones no nulas ---
df["noise"] = df.scenario.str.extract(r"noise(\d+)").astype(int)
df["n_obs"] = df.scenario.str.extract(r"n(\d+)_").astype(int)
nn = df[(df.variant == "inferred") & (df.intervention != "u0")]
print("\nVariante inferred, intervenciones no nulas, por ruido (media):")
print(nn.groupby(["method", "noise"])[["rmse_dense", "rmse_R", "err_dR_final"]]
      .mean().round(4).to_string())
nn2 = nn.assign(a_dR=nn.err_dR_final.abs(), a_dT=nn.err_dT_final.abs())
print("\n|err| medios por ruido:")
print(nn2.groupby(["method", "noise"])[["a_dR", "a_dT"]].mean().round(4).to_string())

# --- Por intervención (variante inferred, media sobre escenarios) ---
print("\nPor intervención, variante inferred (media sobre 4 escenarios):")
print(nn2.groupby(["method", "intervention"])[["rmse_dense", "a_dR", "a_dT"]]
      .mean().round(4).to_string())

# --- Estadística: Wilcoxon pareado por paciente-escenario-intervención ---
# Compara |err_dR_final| y rmse_dense entre métodos, variante inferred, intervenciones != u0.
stats = {}
pairs = [("B_twostageIC_mufix", "A_ode_direct"),
         ("B_twostageIC_mufix", "C_twostageIC_free"),
         ("B_twostageIC_mufix", "D_joint_physfix"),
         ("B_twostageIC_mufix", "E_joint_E1_hist")]
key = ["patient", "scenario", "intervention"]
for metric in ["abs_err_dR", "rmse_dense", "abs_err_dT"]:
    col = {"abs_err_dR": "err_dR_final", "abs_err_dT": "err_dT_final"}.get(metric, metric)
    base = nn.assign(val=nn[col].abs() if metric.startswith("abs_") else nn[col])
    piv = base.pivot_table(index=key, columns="method", values="val")
    for m1, m2 in pairs:
        d = piv[m1] - piv[m2]
        d = d.dropna()
        w, p = wilcoxon(d)
        stats[f"{metric}|{m1} vs {m2}"] = {
            "n": int(len(d)), "median_diff": float(d.median()), "mean_diff": float(d.mean()),
            "wilcoxon_p": float(p)}
# Holm sobre los 12 p-valores
ps = sorted((v["wilcoxon_p"], k) for k, v in stats.items())
m = len(ps)
for i, (p, k) in enumerate(ps):
    stats[k]["holm_p"] = float(min(1.0, p * (m - i)))
print("\nWilcoxon pareado (variante inferred, interv. != u0):")
for k, v in stats.items():
    print(f"  {k}: n={v['n']} med_diff={v['median_diff']:+.4f} p={v['wilcoxon_p']:.4g} holm={v['holm_p']:.4g}")

# Normalidad de los errores (Shapiro sobre |err_dR| pooled, inferred, B)
for meth in ["B_twostageIC_mufix", "A_ode_direct"]:
    s = nn[nn.method == meth].err_dR_final.abs().to_numpy()
    w, p = shapiro(s)
    print(f"Shapiro |err_dR| {meth}: W={w:.3f} p={p:.2e} (n={len(s)})")

with open(HERE / "e3_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print("\nEscrito: e3_per_scenario.csv, e3_ablation.csv, e3_true_effect.csv, e3_stats.json")
