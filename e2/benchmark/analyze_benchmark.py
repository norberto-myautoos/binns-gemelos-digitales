#!/usr/bin/env python3
"""Agregación y estadística del benchmarking formal E2.

Une lo REUTILIZADO (ya medido, no re-corrido) con lo NUEVO corrido por
benchmark_driver.py, en las mismas condiciones (32 pacientes,
16 escenarios equi, mismas semillas donde aplique):

  A) ode_direct            — e2/ode_baseline/ode_per_patient.csv (16 esc.)
  B) ic_twostage_tnorm_mufix — ic_per_patient.csv (4 esc.) +
                              benchmark/runs/E/*/stage2.json fit_mu_fixed
                              (12 esc. nuevos)
  C) ic_twostage_tnorm_free  — ic_per_patient.csv (4 esc.) +
                              benchmark/runs/E/*/stage2.json fit_free
                              (12 esc. nuevos)
  D) joint_physfix_lam1    — lambda_merged_per_patient.csv, lambda=1.0
                              (4 esc.) + benchmark/runs/lam1.0/*/metrics.json
                              (12 esc. nuevos)
  E) binn_joint_A_hist     — binn/results/e1/e1_per_patient.csv, variante A
                              (16 esc.; HISTÓRICO, física rota, no re-corrido)

Métricas del Maestro v1.0 (R², NMAE, SMAPE, MAE, GSI por escenario;
RI por parámetro) con las funciones de binn/models/binn_ensemble.py
(misma fórmula que E1/E2). RMSE denso de trayectoria por método y
escenario. Costo de cómputo (tiempo por trabajo) desde stage2.json
(B/C), metas de corrida (D) y registros previos (A/E).

Estadística (mismo patrón que binn/aggregate_e1.py): Shapiro-Wilk,
Levene, ANOVA aditiva por escenario (1 obs/celda; la interacción es
el residual), ANOVA factorial por paciente con interacción sobre el
error absoluto, Kruskal-Wallis como sensibilidad, Tukey HSD entre
métodos, y comparaciones por pares entre métodos sobre el GSI por
escenario (Wilcoxon de rangos con signo + t pareada, corrección de
Holm sobre 6 comparaciones A/B/C/D).

Salidas: benchmark_per_patient.csv, benchmark_per_scenario.csv,
benchmark_traj.csv, benchmark_ri.csv, benchmark_stats.json,
benchmark_stats.txt, benchmark_analysis.txt.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BINN_DIR = ROOT / "binn"
import sys
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(ROOT / "e2" / "twostage"))
from analyze_twostage import aggregate  # noqa: E402
from models.binn_ensemble import ri_from_r2  # noqa: E402

THETA = ["rho", "alpha", "beta", "mu"]
METHODS = ["ode_direct", "ic_twostage_tnorm_mufix", "ic_twostage_tnorm_free",
           "joint_physfix_lam1", "binn_joint_A_hist"]
METHOD_LABEL = {
    "ode_direct": "A) ODE directo",
    "ic_twostage_tnorm_mufix": "B) Two-stage IC t_norm, mu fijado",
    "ic_twostage_tnorm_free": "C) Two-stage IC t_norm, mu libre",
    "joint_physfix_lam1": "D) BINN conjunta, física corregida, λ=1",
    "binn_joint_A_hist": "E) BINN conjunta E1 (hist., física rota)",
}
ALL_SCEN = [f"scenario_n{n:02d}_noise{noise:02d}"
            for n in (5, 10, 15, 20) for noise in (0, 5, 10, 20)]
MEASURED_E = {"scenario_n10_noise00", "scenario_n10_noise10",
              "scenario_n20_noise00", "scenario_n20_noise10"}


def scen_parts(scen):
    # scenario_n05_noise10 -> (5, 10)
    n = int(scen.split("_")[1][1:])
    noise = int(scen.split("_")[2][5:])
    return n, noise


def load_all():
    rows, traj = [], []

    # --- A) ODE directo (reutilizado) ---
    ode = pd.read_csv(ROOT / "e2/ode_baseline/ode_per_patient.csv")
    ode = ode[ode["variant"] == "ODE"]
    for _, r in ode.iterrows():
        rows.append({"method": "ode_direct", "scenario": r["scenario"],
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    ode_s = pd.read_csv(ROOT / "e2/ode_baseline/ode_per_scenario.csv")
    for _, r in ode_s.iterrows():
        traj.append({"method": "ode_direct", "scenario": r["scenario"],
                     "patient": None, "rmse_dense": r["traj_rmse_dense"],
                     "rmse_dense_fit": None, "source": "scenario-level"})

    # --- E) BINN conjunta E1, histórico (reutilizado) ---
    e1 = pd.read_csv(ROOT / "binn/results/e1/e1_per_patient.csv")
    e1 = e1[e1["variant"] == "A"]
    for _, r in e1.iterrows():
        rows.append({"method": "binn_joint_A_hist", "scenario": r["scenario"],
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    e1_s = pd.read_csv(ROOT / "binn/results/e1/e1_per_scenario.csv")
    for _, r in e1_s.iterrows():
        traj.append({"method": "binn_joint_A_hist", "scenario": r["scenario"],
                     "patient": None, "rmse_dense": r["traj_rmse_dense_A"],
                     "rmse_dense_fit": None, "source": "scenario-level"})

    # --- B/C) Two-stage IC t_norm: 4 escenarios reutilizados ---
    ic = pd.read_csv(ROOT / "e2/ic_construction/ic_per_patient.csv")
    ic = ic[ic["method"].isin(["ic_twostage_tnorm_free",
                               "ic_twostage_tnorm_free_mufix"])]
    for _, r in ic.iterrows():
        scen = r["scenario"].replace("equi_", "scenario_")
        method = ("ic_twostage_tnorm_free" if r["method"] == "ic_twostage_tnorm_free"
                  else "ic_twostage_tnorm_mufix")
        rows.append({"method": method, "scenario": scen,
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    ic_traj = pd.read_csv(ROOT / "e2/ic_construction/ic_traj.csv")
    ic_traj = ic_traj[ic_traj["method"] == "ic_twostage_tnorm_free"]
    for _, r in ic_traj.iterrows():
        scen = r["scenario"].replace("equi_", "scenario_")
        for method, col in [("ic_twostage_tnorm_free", "rmse_dense_fit_free"),
                            ("ic_twostage_tnorm_mufix", "rmse_dense_fit_mu_fixed")]:
            traj.append({"method": method, "scenario": scen,
                         "patient": r["patient"],
                         "rmse_dense": r["rmse_dense_stage1_net"],
                         "rmse_dense_fit": r[col], "source": "ic_construction"})

    # --- B/C) 12 escenarios nuevos: benchmark/runs/E/*/stage2.json ---
    n_new_bc = 0
    for s2 in sorted((HERE / "runs" / "E").rglob("stage2.json")):
        scen_e, pat = s2.parent.parent.name, s2.parent.name
        scen = scen_e.replace("equi_", "scenario_")
        if scen in MEASURED_E:
            # Reproducción del piloto (P000/P001, equi_n10_noise00):
            # bit-idéntica a lo reutilizado (compare_pilot.py, Δ=0).
            # Se excluye para no duplicar esos pacientes.
            continue
        d = json.loads(s2.read_text())
        for key, method in [("fit_free", "ic_twostage_tnorm_free"),
                            ("fit_mu_fixed", "ic_twostage_tnorm_mufix")]:
            fit = d[key]
            if not fit.get("success"):
                continue
            for p in THETA:
                rows.append({"method": method, "scenario": scen,
                             "patient": pat, "param": p,
                             "true": d["theta_true"][p],
                             "pred": fit["theta_hat"][p]})
        traj.append({"method": "ic_twostage_tnorm_free", "scenario": scen,
                     "patient": pat,
                     "rmse_dense": d["rmse_dense_stage1_net"],
                     "rmse_dense_fit": d["rmse_dense_fit_free"],
                     "source": "benchmark"})
        traj.append({"method": "ic_twostage_tnorm_mufix", "scenario": scen,
                     "patient": pat,
                     "rmse_dense": d["rmse_dense_stage1_net"],
                     "rmse_dense_fit": d["rmse_dense_fit_mu_fixed"],
                     "source": "benchmark"})
        n_new_bc += 1

    # --- D) Conjunta física corregida λ=1: 4 escenarios reutilizados ---
    lam = pd.read_csv(ROOT / "e2/physics_fix/lambda_merged_per_patient.csv")
    lam = lam[lam["lambda_phys"] == 1.0]
    for _, r in lam.iterrows():
        rows.append({"method": "joint_physfix_lam1", "scenario": r["scenario"],
                     "patient": r["patient"], "param": r["param"],
                     "true": r["true"], "pred": r["pred"]})
    for _, r in lam.drop_duplicates(["scenario", "patient"]).iterrows():
        traj.append({"method": "joint_physfix_lam1", "scenario": r["scenario"],
                     "patient": r["patient"], "rmse_dense": r["rmse_dense"],
                     "rmse_dense_fit": None, "source": "physics_fix"})

    # --- D) 12 escenarios nuevos: benchmark/runs/lam1.0/*/metrics.json ---
    n_new_d = 0
    for mj in sorted((HERE / "runs" / "lam1.0").rglob("metrics.json")):
        scen, pat = mj.parent.parent.name, mj.parent.name
        if scen in MEASURED_E:
            # Reproducción del piloto (P000/P001, scenario_n10_noise00):
            # bit-idéntica a lo reutilizado (compare_pilot.py, Δ=0).
            continue
        d = json.loads(mj.read_text())
        for p in THETA:
            rows.append({"method": "joint_physfix_lam1", "scenario": scen,
                         "patient": pat, "param": p,
                         "true": d["theta_true"][p],
                         "pred": d["theta_mean"][p]})
        traj.append({"method": "joint_physfix_lam1", "scenario": scen,
                     "patient": pat,
                     "rmse_dense": d.get("rmse_dense_vs_clean"),
                     "rmse_dense_fit": None, "source": "benchmark"})
        n_new_d += 1
    print(f"Trabajos nuevos B/C leídos: {n_new_bc} (esperado 384); "
          f"D leídos: {n_new_d} (esperado 384)")
    return pd.DataFrame(rows), pd.DataFrame(traj)


def check_coverage(rows):
    cov = rows.groupby(["method", "scenario"]).size().unstack(fill_value=0)
    print("Cobertura (filas por método y escenario; esperado 128 = 32 pac. x 4 par.):")
    print(cov.to_string())
    bad = []
    for m in METHODS:
        for s in ALL_SCEN:
            sub = rows[(rows["method"] == m) & (rows["scenario"] == s)]
            if len(sub) != 128 or sub["patient"].nunique() != 32:
                bad.append((m, s, len(sub), sub["patient"].nunique()))
    if bad:
        print("COBERTURA INCOMPLETA:", bad)
    else:
        print("Cobertura COMPLETA: 5 métodos x 16 escenarios x 32 pacientes.")
    return bad


def compute_ri(per_scen):
    """RI del Maestro: promedio_n(R²_{p,n,20%}/R²_{p,n,0%}), recortado."""
    out = []
    for m in METHODS:
        for p in THETA:
            r0, r20 = [], []
            for n in (5, 10, 15, 20):
                s0 = per_scen[(per_scen["method"] == m) &
                              (per_scen["scenario"] == f"scenario_n{n:02d}_noise00") &
                              (per_scen["param"] == p)]
                s20 = per_scen[(per_scen["method"] == m) &
                               (per_scen["scenario"] == f"scenario_n{n:02d}_noise20") &
                               (per_scen["param"] == p)]
                if not s0.empty and not s20.empty:
                    r0.append(float(s0["r2"].iloc[0]))
                    r20.append(float(s20["r2"].iloc[0]))
            ri = ri_from_r2(r0, r20)
            out.append({"method": m, "param": p, "ri": ri,
                        "r2_noise00_by_n": r0, "r2_noise20_by_n": r20,
                        "n_defined": sum(1 for b in r0 if b > 0)})
    return pd.DataFrame(out)


def stats_block(rows, per_scen):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    out = {}
    rows = rows.copy()
    rows["abs_err"] = (rows["true"] - rows["pred"]).abs()
    rows["n_obs"] = rows["scenario"].map(lambda s: scen_parts(s)[0])
    rows["noise"] = rows["scenario"].map(lambda s: scen_parts(s)[1])
    per_scen = per_scen.copy()
    per_scen["n_obs"] = per_scen["scenario"].map(lambda s: scen_parts(s)[0])
    per_scen["noise"] = per_scen["scenario"].map(lambda s: scen_parts(s)[1])

    # 1. Shapiro-Wilk: error absoluto por parámetro (pooled métodos) y GSI.
    sw = {}
    for p in THETA:
        errs = rows[rows["param"] == p]["abs_err"].to_numpy(float)
        w, pv = stats.shapiro(errs)
        sw[p] = {"W": float(w), "p": float(pv), "n": len(errs)}
    for m in METHODS:
        g = per_scen[per_scen["method"] == m]["gsi"].to_numpy(float)
        w, pv = stats.shapiro(g)
        sw[f"gsi_{m}"] = {"W": float(w), "p": float(pv), "n": len(g)}
    out["shapiro_wilk"] = sw

    # 2. Levene por método: varianza del error absoluto entre ruidos y n_obs.
    lev = {}
    for m in METHODS:
        sub = rows[rows["method"] == m]
        w, pv = stats.levene(*[g["abs_err"].to_numpy()
                               for _, g in sub.groupby("noise")])
        lev[f"{m}_by_noise"] = {"W": float(w), "p": float(pv)}
        w, pv = stats.levene(*[g["abs_err"].to_numpy()
                               for _, g in sub.groupby("n_obs")])
        lev[f"{m}_by_n_obs"] = {"W": float(w), "p": float(pv)}
    out["levene"] = lev

    # 3a. ANOVA aditiva por escenario (1 obs/celda) por método: GSI y R².
    anova_scen = {}
    for m in METHODS:
        sub = per_scen[per_scen["method"] == m]
        anova_scen[m] = {}
        for target in ["gsi", "rho_r2", "alpha_r2", "beta_r2", "mu_r2"]:
            if target == "gsi":
                d = sub.drop_duplicates("scenario")[["gsi", "n_obs", "noise"]]
            else:
                p = target.split("_")[0]
                d = sub[sub["param"] == p][["r2", "n_obs", "noise"]].rename(
                    columns={"r2": target})
            model = smf.ols(f"{target} ~ C(n_obs) + C(noise)", data=d).fit()
            tab = sm.stats.anova_lm(model, typ=2)
            anova_scen[m][target] = {
                "F_n_obs": float(tab.loc["C(n_obs)", "F"]),
                "p_n_obs": float(tab.loc["C(n_obs)", "PR(>F)"]),
                "F_noise": float(tab.loc["C(noise)", "F"]),
                "p_noise": float(tab.loc["C(noise)", "PR(>F)"]),
                "df_resid": int(tab.loc["Residual", "df"]),
                "note": "Aditiva: 1 obs/celda, interacción no estimable "
                        "(es el residual)."}
    out["anova_scenario_additive"] = anova_scen

    # 3b. ANOVA factorial por paciente (con interacción) sobre error abs.
    anova_pat = {}
    for m in METHODS:
        anova_pat[m] = {}
        for p in THETA:
            sub = rows[(rows["method"] == m) & (rows["param"] == p)]
            model = smf.ols("abs_err ~ C(n_obs) * C(noise)", data=sub).fit()
            tab = sm.stats.anova_lm(model, typ=2)
            ss_tot = float(tab["sum_sq"].sum())
            anova_pat[m][p] = {
                "F_n_obs": float(tab.loc["C(n_obs)", "F"]),
                "p_n_obs": float(tab.loc["C(n_obs)", "PR(>F)"]),
                "F_noise": float(tab.loc["C(noise)", "F"]),
                "p_noise": float(tab.loc["C(noise)", "PR(>F)"]),
                "F_inter": float(tab.loc["C(n_obs):C(noise)", "F"]),
                "p_inter": float(tab.loc["C(n_obs):C(noise)", "PR(>F)"]),
                "eta2_n_obs": float(tab.loc["C(n_obs)", "sum_sq"] / ss_tot),
                "eta2_noise": float(tab.loc["C(noise)", "sum_sq"] / ss_tot),
                "eta2_inter": float(tab.loc["C(n_obs):C(noise)", "sum_sq"] / ss_tot)}
    out["anova_patient_abs_err"] = anova_pat

    # 3c. Kruskal-Wallis (sensibilidad no paramétrica) por método y param.
    kw = {}
    for m in METHODS:
        kw[m] = {}
        for p in THETA:
            sub = rows[(rows["method"] == m) & (rows["param"] == p)]
            h1, pv1 = stats.kruskal(*[g["abs_err"].to_numpy()
                                      for _, g in sub.groupby("noise")])
            h2, pv2 = stats.kruskal(*[g["abs_err"].to_numpy()
                                      for _, g in sub.groupby("n_obs")])
            kw[m][p] = {"H_noise": float(h1), "p_noise": float(pv1),
                        "H_n_obs": float(h2), "p_n_obs": float(pv2)}
    out["kruskal_wallis_abs_err"] = kw

    # 4. Tukey HSD entre métodos sobre error absoluto (pooled).
    res = pairwise_tukeyhsd(rows["abs_err"], rows["method"], alpha=0.05)
    out["tukey_hsd_methods"] = res.summary().as_text()

    # 5. Comparaciones por pares sobre GSI por escenario (16 pares).
    piv = per_scen.drop_duplicates(["method", "scenario"]).pivot(
        index="scenario", columns="method", values="gsi")
    pairs = [("ode_direct", "ic_twostage_tnorm_mufix"),
             ("ode_direct", "ic_twostage_tnorm_free"),
             ("ode_direct", "joint_physfix_lam1"),
             ("ic_twostage_tnorm_mufix", "ic_twostage_tnorm_free"),
             ("ic_twostage_tnorm_mufix", "joint_physfix_lam1"),
             ("ic_twostage_tnorm_free", "joint_physfix_lam1")]
    comp = []
    pvals = []
    for a, b in pairs:
        d = (piv[b] - piv[a]).to_numpy(float)  # B - A: positivo = B mejor
        w, pw = stats.wilcoxon(d)
        t, pt = stats.ttest_rel(piv[b], piv[a])
        n = len(d)
        se = d.std(ddof=1) / np.sqrt(n)
        lo, hi = (d.mean() - stats.t.ppf(0.975, n - 1) * se,
                  d.mean() + stats.t.ppf(0.975, n - 1) * se)
        comp.append({"method_a": a, "method_b": b,
                     "mean_diff_b_minus_a": float(d.mean()),
                     "ci95_lo": float(lo), "ci95_hi": float(hi),
                     "wilcoxon_W": float(w), "wilcoxon_p": float(pw),
                     "paired_t": float(t), "paired_t_p": float(pt),
                     "n_scenarios_b_ge_a": int((d >= 0).sum()),
                     "n_scenarios_b_gt_a": int((d > 0).sum())})
        pvals.append(pw)
    # Holm sobre los 6 p de Wilcoxon.
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    m = len(pvals)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, pvals[idx] * (m - rank))
        adj[idx] = min(running, 1.0)
    for c, pa in zip(comp, adj):
        c["wilcoxon_p_holm"] = float(pa)
    out["pairwise_gsi"] = comp

    # 6. Criterios de éxito pre-registrados (candidato B).
    noisy = piv[piv.index.str.contains("noise10|noise20")]
    d_noisy = (noisy["ic_twostage_tnorm_mufix"] - noisy["ode_direct"]).to_numpy(float)
    beta_rows = per_scen[(per_scen["method"] == "ic_twostage_tnorm_mufix") &
                         (per_scen["noise"] == 0) &
                         (per_scen["param"] == "beta")][["n_obs", "r2"]]
    beta_r2_0 = beta_rows["r2"]
    out["success_criteria"] = {
        "B_vs_A_noisy_scenarios": int(len(noisy)),
        "B_ge_A_strict": int((d_noisy >= 0).sum()),
        "B_ge_A_tol_0.01": int((d_noisy >= -0.01).sum()),
        "criterion1_half_noisy": bool((d_noisy >= -0.01).sum() >= len(noisy) / 2),
        "criterion1_half_noisy_strict": bool((d_noisy >= 0).sum() >= len(noisy) / 2),
        "beta_r2_B_noise00_by_n": {str(int(n)): float(v) for n, v in
                                   zip(beta_rows["n_obs"], beta_rows["r2"])},
        "beta_r2_B_noise00_min": float(beta_r2_0.min()),
        "criterion2_beta_r2_ge_0.9": bool(beta_r2_0.min() >= 0.9),
    }
    return out


def main():
    rows, traj = load_all()
    bad = check_coverage(rows)
    rows["n_obs"] = rows["scenario"].map(lambda s: scen_parts(s)[0])
    rows["noise"] = rows["scenario"].map(lambda s: scen_parts(s)[1])
    rows.to_csv(HERE / "benchmark_per_patient.csv", index=False)

    per_scen = aggregate(rows.drop(columns=["n_obs", "noise"]))
    per_scen["n_obs"] = per_scen["scenario"].map(lambda s: scen_parts(s)[0])
    per_scen["noise"] = per_scen["scenario"].map(lambda s: scen_parts(s)[1])
    per_scen.to_csv(HERE / "benchmark_per_scenario.csv", index=False)

    traj.to_csv(HERE / "benchmark_traj.csv", index=False)
    traj_agg = (traj.dropna(subset=["rmse_dense"])
                .groupby(["method", "scenario"])["rmse_dense"]
                .agg(["mean", "count"]).reset_index())
    traj_agg.to_csv(HERE / "benchmark_traj_scenario.csv", index=False)

    ri = compute_ri(per_scen)
    ri.to_csv(HERE / "benchmark_ri.csv", index=False)

    stats_out = stats_block(rows, per_scen)
    (HERE / "benchmark_stats.json").write_text(json.dumps(stats_out, indent=2))

    piv = per_scen.drop_duplicates(["method", "scenario"]).pivot(
        index="scenario", columns="method", values="gsi")
    r2piv = per_scen.pivot_table(index=["scenario", "param"], columns="method",
                                 values="r2")
    with open(HERE / "benchmark_analysis.txt", "w") as f:
        f.write("BENCHMARKING E2: GSI por método y escenario\n")
        f.write(piv.round(3).to_string())
        f.write("\n\nR² por escenario y parámetro\n")
        f.write(r2piv.round(3).to_string())
        f.write("\n\nRI por método y parámetro\n")
        f.write(ri.round(3).to_string())
        f.write("\n\nRMSE denso medio por método y escenario\n")
        f.write(traj_agg.pivot(index="scenario", columns="method",
                               values="mean").round(4).to_string())
        f.write("\n\nComparaciones por pares (GSI, Wilcoxon + Holm)\n")
        for c in stats_out["pairwise_gsi"]:
            f.write(f"{c['method_a']} vs {c['method_b']}: "
                    f"Δ={c['mean_diff_b_minus_a']:.3f} "
                    f"IC95=[{c['ci95_lo']:.3f},{c['ci95_hi']:.3f}] "
                    f"W p={c['wilcoxon_p']:.4f} Holm p={c['wilcoxon_p_holm']:.4f} "
                    f"B≥A {c['n_scenarios_b_ge_a']}/16\n")
        f.write("\nCriterios de éxito:\n")
        f.write(json.dumps(stats_out["success_criteria"], indent=2))
        f.write("\n")
    print(piv.round(3).to_string())
    print("\nRI:\n", ri.round(3).to_string())
    print("\nCriterios:", json.dumps(stats_out["success_criteria"], indent=2))
    print("Cobertura incompleta:", bad if bad else "ninguna")


if __name__ == "__main__":
    main()
