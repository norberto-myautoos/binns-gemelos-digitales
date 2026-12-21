#!/usr/bin/env python3
"""Agregación y análisis estadístico del Experimento E1 completo.

Lee results/e1/A y results/e1/C (<escenario>/<paciente>/metrics.json),
calcula por escenario y parámetro R²/RMSE/NMAE/SMAPE (A), GSI y RI
(definiciones exactas del Maestro v1.0, vía models.binn_ensemble),
PICP/MPIW/ECE (C), y el análisis estadístico del protocolo §7
(Shapiro-Wilk, Levene, ANOVA factorial, Tukey HSD, Pearson/Spearman,
Kruskal-Wallis como sensibilidad).

Salidas en results/e1/:
  e1_per_scenario.csv   (una fila por escenario, métricas A + C)
  e1_per_patient.csv    (una fila por paciente-escenario-variante, errores)
  e1_stats.json         (todos los tests con estadísticos y p-valores)
Uso: python aggregate_e1.py
Exige que las 1024 corridas (16 x 32 x 2) tengan metrics.json.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from models.binn_ensemble import (  # noqa: E402
    gsi_from_param_metrics, mae, nmae, r2_score, ri_from_r2, rmse, smape,
)

HERE = Path(__file__).parent
ROOT = HERE.parent
DATA = ROOT / "dataset" / "data"
E1 = HERE / "results" / "e1"
PARAMS = ["rho", "alpha", "beta", "mu"]
SCENARIOS = [f"scenario_n{n:02d}_noise{nz:02d}"
             for n in (5, 10, 15, 20) for nz in (0, 5, 10, 20)]


def parse_scenario(stem):
    m = re.match(r"scenario_n(\d+)_noise(\d+)$", stem)
    return int(m.group(1)), int(m.group(2))


def load_variant(variant):
    """Devuelve dict (scenario, patient) -> metrics.json."""
    out = {}
    base = E1 / variant
    for stem in SCENARIOS:
        for d in sorted((base / stem).glob("P*")):
            mj = d / "metrics.json"
            if mj.exists():
                out[(stem, d.name)] = json.loads(mj.read_text())
    return out


def main():
    gt = pd.read_csv(DATA / "ground_truth.csv").set_index("patient_id")
    A = load_variant("A")
    Cv = load_variant("C")
    n_a, n_c = len(A), len(Cv)
    print(f"Corridas A con metrics.json: {n_a}/512")
    print(f"Corridas C con metrics.json: {n_c}/512")
    if n_a != 512 or n_c != 512:
        missing_a = [(s, p) for s in SCENARIOS for p in
                     [f"P{i:03d}" for i in range(32)] if (s, p) not in A]
        missing_c = [(s, p) for s in SCENARIOS for p in
                     [f"P{i:03d}" for i in range(32)] if (s, p) not in Cv]
        print(f"Faltan A: {len(missing_a)} {missing_a[:5]}")
        print(f"Faltan C: {len(missing_c)} {missing_c[:5]}")
        raise SystemExit(1)

    rows, prow = [], []
    for stem in SCENARIOS:
        n_obs, noise = parse_scenario(stem)
        patients = [f"P{i:03d}" for i in range(32)]
        # --- Variante A: recuperación paramétrica ---
        pm = []
        for p in PARAMS:
            y = np.array([gt.loc[pid, p] for pid in patients])
            yhat = np.array([A[(stem, pid)]["theta_mean"][p] for pid in patients])
            pm.append({"param": p, "r2": r2_score(y, yhat),
                       "rmse": rmse(y, yhat), "mae": mae(y, yhat),
                       "nmae": nmae(y, yhat), "smape": smape(y, yhat)})
            for pid, yi, yhi in zip(patients, y, yhat):
                prow.append({"variant": "A", "scenario": stem, "n_obs": n_obs,
                             "noise": noise, "patient": pid, "param": p,
                             "true": yi, "pred": yhi, "abs_err": abs(yi - yhi),
                             "err": yhi - yi})
        gsi = gsi_from_param_metrics(pm)
        traj_rmse = float(np.mean([A[(stem, pid)]["rmse_traj_vs_clean"]
                                   for pid in patients]))
        traj_mae = float(np.mean([A[(stem, pid)]["mae_traj_vs_clean"]
                                  for pid in patients]))
        traj_rmse_d = float(np.mean([A[(stem, pid)]["rmse_dense_vs_clean"]
                                     for pid in patients]))
        picp_d_a = {v: float(np.mean([A[(stem, pid)][f"picp_dense_{v}"]
                                      for pid in patients]))
                    for v in ("T", "E", "R")}
        # --- Variante C: solo UQ ---
        picp_c = {v: float(np.mean([Cv[(stem, pid)][f"picp_{v}"]
                                    for pid in patients]))
                  for v in ("T", "E", "R")}
        mpiw_c = {v: float(np.mean([Cv[(stem, pid)][f"mpiw_{v}"]
                                    for pid in patients]))
                  for v in ("T", "E", "R")}
        picp_dc = {v: float(np.mean([Cv[(stem, pid)][f"picp_dense_{v}"]
                                     for pid in patients]))
                   for v in ("T", "E", "R")}
        mpiw_dc = {v: float(np.mean([Cv[(stem, pid)][f"mpiw_dense_{v}"]
                                     for pid in patients]))
                   for v in ("T", "E", "R")}
        ece_c = float(np.mean([Cv[(stem, pid)]["ece_trajectory"]
                               for pid in patients]))
        ece_dc = float(np.mean([Cv[(stem, pid)]["ece_dense"]
                                for pid in patients]))
        traj_rmse_c = float(np.mean([Cv[(stem, pid)]["rmse_traj_vs_clean"]
                                     for pid in patients]))
        row = {"scenario": stem, "n_obs": n_obs, "noise": noise, "gsi": gsi,
               "traj_rmse_A": traj_rmse, "traj_mae_A": traj_mae,
               "traj_rmse_dense_A": traj_rmse_d,
               "traj_rmse_C": traj_rmse_c,
               "picp_dense_A_mean": float(np.mean(list(picp_d_a.values()))),
               "picp_C_mean": float(np.mean(list(picp_c.values()))),
               "mpiw_C_mean": float(np.mean(list(mpiw_c.values()))),
               "picp_dense_C_mean": float(np.mean(list(picp_dc.values()))),
               "mpiw_dense_C_mean": float(np.mean(list(mpiw_dc.values()))),
               "ece_C": ece_c, "ece_dense_C": ece_dc}
        for v in ("T", "E", "R"):
            row[f"picp_C_{v}"] = picp_c[v]
            row[f"mpiw_C_{v}"] = mpiw_c[v]
            row[f"picp_dense_C_{v}"] = picp_dc[v]
            row[f"mpiw_dense_C_{v}"] = mpiw_dc[v]
            row[f"picp_dense_A_{v}"] = picp_d_a[v]
        for m in pm:
            for k in ("r2", "rmse", "mae", "nmae", "smape"):
                row[f"{m['param']}_{k}"] = m[k]
        rows.append(row)
        for pid in patients:
            for p in PARAMS:
                prow.append({"variant": "C", "scenario": stem, "n_obs": n_obs,
                             "noise": noise, "patient": pid, "param": p,
                             "true": float(gt.loc[pid, p]),
                             "pred": float(Cv[(stem, pid)]["theta_mean"][p]),
                             "abs_err": abs(float(gt.loc[pid, p])
                                           - float(Cv[(stem, pid)]["theta_mean"][p])),
                             "err": float(Cv[(stem, pid)]["theta_mean"][p])
                                   - float(gt.loc[pid, p])})

    scen = pd.DataFrame(rows)
    pat = pd.DataFrame(prow)
    scen.to_csv(E1 / "e1_per_scenario.csv", index=False)
    pat.to_csv(E1 / "e1_per_patient.csv", index=False)

    # --- RI por parámetro (Maestro, exacto) ---
    ri = {}
    for p in PARAMS:
        r0 = [scen.loc[(scen.n_obs == n) & (scen.noise == 0),
                       f"{p}_r2"].iloc[0] for n in (5, 10, 15, 20)]
        r20 = [scen.loc[(scen.n_obs == n) & (scen.noise == 20),
                        f"{p}_r2"].iloc[0] for n in (5, 10, 15, 20)]
        ri[p] = ri_from_r2(r0, r20)
    print("RI:", ri)

    # ================= Análisis estadístico (protocolo §7) =================
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    stats_out = {"ri": ri, "n_scenarios": 16, "n_patients_per_scenario": 32}
    # 1. Shapiro-Wilk: errores de recuperación por parámetro (A, 512 obs)
    #    y GSI por escenario (n=16).
    sw = {}
    for p in PARAMS:
        errs = pat[(pat.variant == "A") & (pat.param == p)]["err"].to_numpy()
        w, pv = stats.shapiro(errs)
        sw[p] = {"W": float(w), "p": float(pv)}
    w, pv = stats.shapiro(scen["gsi"].to_numpy())
    sw["gsi"] = {"W": float(w), "p": float(pv)}
    stats_out["shapiro_wilk"] = sw
    # 2. Levene: varianza del error absoluto entre niveles de ruido y de n_obs.
    lev = {}
    pa = pat[pat.variant == "A"]
    for factor in ("noise", "n_obs"):
        groups = [g["abs_err"].to_numpy()
                  for _, g in pa.groupby(factor)]
        w, pv = stats.levene(*groups)
        lev[f"abs_err_by_{factor}"] = {"W": float(w), "p": float(pv)}
    stats_out["levene"] = lev
    # 3. ANOVA factorial: (a) escenario, aditiva (1 obs/celda: la interacción
    #    es el residual, no estimable por separado; se reporta así);
    #    (b) paciente, con interacción, sobre error absoluto por parámetro.
    anova_scen, anova_pat = {}, {}
    for target in ["gsi"] + [f"{p}_r2" for p in PARAMS]:
        model = ols(f"{target} ~ C(n_obs) + C(noise)", data=scen).fit()
        tab = sm.stats.anova_lm(model, typ=2)
        anova_scen[target] = {
            "F_n_obs": float(tab.loc["C(n_obs)", "F"]),
            "p_n_obs": float(tab.loc["C(n_obs)", "PR(>F)"]),
            "eta2_n_obs": float(tab.loc["C(n_obs)", "sum_sq"]
                                / tab["sum_sq"].sum()),
            "F_noise": float(tab.loc["C(noise)", "F"]),
            "p_noise": float(tab.loc["C(noise)", "PR(>F)"]),
            "eta2_noise": float(tab.loc["C(noise)", "sum_sq"]
                                / tab["sum_sq"].sum()),
            "df_resid": int(tab.loc["Residual", "df"]),
            "note": "Aditiva: 1 obs/celda, interacción no estimable "
                    "(es el residual)."}
    for p in PARAMS:
        sub = pa[pa.param == p]
        model = ols("abs_err ~ C(n_obs) * C(noise)", data=sub).fit()
        tab = sm.stats.anova_lm(model, typ=2)
        anova_pat[p] = {
            "F_n_obs": float(tab.loc["C(n_obs)", "F"]),
            "p_n_obs": float(tab.loc["C(n_obs)", "PR(>F)"]),
            "F_noise": float(tab.loc["C(noise)", "F"]),
            "p_noise": float(tab.loc["C(noise)", "PR(>F)"]),
            "F_inter": float(tab.loc["C(n_obs):C(noise)", "F"]),
            "p_inter": float(tab.loc["C(n_obs):C(noise)", "PR(>F)"]),
            "eta2_n_obs": float(tab.loc["C(n_obs)", "sum_sq"]
                                / tab["sum_sq"].sum()),
            "eta2_noise": float(tab.loc["C(noise)", "sum_sq"]
                                / tab["sum_sq"].sum()),
            "eta2_inter": float(tab.loc["C(n_obs):C(noise)", "sum_sq"]
                                / tab["sum_sq"].sum()),
        }
    stats_out["anova_scenario_additive"] = anova_scen
    stats_out["anova_patient_abs_err"] = anova_pat
    # Kruskal-Wallis como sensibilidad (no paramétrica) sobre error absoluto.
    kw = {}
    for p in PARAMS:
        sub = pa[pa.param == p]
        h1, pv1 = stats.kruskal(*[g["abs_err"].to_numpy()
                                  for _, g in sub.groupby("n_obs")])
        h2, pv2 = stats.kruskal(*[g["abs_err"].to_numpy()
                                  for _, g in sub.groupby("noise")])
        kw[p] = {"H_n_obs": float(h1), "p_n_obs": float(pv1),
                 "H_noise": float(h2), "p_noise": float(pv2)}
    stats_out["kruskal_wallis_abs_err"] = kw
    # 4. Tukey HSD post-hoc sobre error absoluto por paciente (A),
    #    por factor, para cada parámetro.
    tukey = {}
    for p in PARAMS:
        sub = pa[pa.param == p]
        for factor in ("n_obs", "noise"):
            res = pairwise_tukeyhsd(sub["abs_err"], sub[factor], alpha=0.05)
            tukey[f"{p}_by_{factor}"] = res.summary().as_text()
    stats_out["tukey_hsd"] = tukey
    # 5. Correlaciones de Pearson (y Spearman como sensibilidad).
    corr = {}
    for p in PARAMS:
        r, pv = stats.pearsonr(scen["n_obs"], scen[f"{p}_r2"])
        r2, pv2 = stats.pearsonr(scen["noise"], scen[f"{p}_r2"])
        rs, pvs = stats.spearmanr(scen["n_obs"], scen[f"{p}_r2"])
        rs2, pvs2 = stats.spearmanr(scen["noise"], scen[f"{p}_r2"])
        corr[p] = {"pearson_n_obs_r": float(r), "pearson_n_obs_p": float(pv),
                   "pearson_noise_r": float(r2), "pearson_noise_p": float(pv2),
                   "spearman_n_obs_r": float(rs), "spearman_n_obs_p": float(pvs),
                   "spearman_noise_r": float(rs2), "spearman_noise_p": float(pvs2)}
    r, pv = stats.pearsonr(scen["picp_dense_C_mean"], scen["mpiw_dense_C_mean"])
    rs, pvs = stats.spearmanr(scen["picp_dense_C_mean"], scen["mpiw_dense_C_mean"])
    corr["picp_vs_mpiw_C"] = {"pearson_r": float(r), "pearson_p": float(pv),
                              "spearman_r": float(rs), "spearman_p": float(pvs)}
    r, pv = stats.pearsonr(scen["n_obs"], scen["gsi"])
    r2, pv2 = stats.pearsonr(scen["noise"], scen["gsi"])
    corr["gsi"] = {"pearson_n_obs_r": float(r), "pearson_n_obs_p": float(pv),
                   "pearson_noise_r": float(r2), "pearson_noise_p": float(pv2)}
    stats_out["correlations"] = corr

    (E1 / "e1_stats.json").write_text(json.dumps(stats_out, indent=2))
    print(scen[["scenario", "gsi"] + [f"{p}_r2" for p in PARAMS]].to_string(index=False))
    print("RI:", ri)
    print("Guardado: e1_per_scenario.csv, e1_per_patient.csv, e1_stats.json")


if __name__ == "__main__":
    main()
