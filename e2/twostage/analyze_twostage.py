#!/usr/bin/env python3
"""Agrega los resultados two-stage y los compara con BINN conjunta A (E1)
y ODE directo (E2), en las mismas condiciones (mismos pacientes y
escenarios). Métricas del Maestro v1.0 (binn_ensemble): R², NMAE (MAE /
rango de los valores verdaderos del conjunto agregado), SMAPE, MAE y GSI.

Advertencia: en el piloto n=8 pacientes, R² es ruidoso (igual que en
WHY_BINN_FAILS.md); las conclusiones se apoyan en MAE/NMAE y en
patrones repetidos. NMAE aquí usa el rango verdadero del conjunto
agregado (piloto o 32 pacientes), igual que aggregate_e1.py.

Salidas: twostage_per_patient.csv, twostage_per_scenario.csv,
twostage_comparison.csv (por método y escenario), twostage_analysis.txt.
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
from models.binn_ensemble import gsi_from_param_metrics, nmae, r2_score  # noqa: E402
from models.binn_ensemble import rmse, smape  # noqa: E402

THETA = ["rho", "alpha", "beta", "mu"]
# escenario two-stage -> (escenario comparador, n_obs, noise, diseño)
SCEN_MAP = {
    "equi_n10_noise00": ("scenario_n10_noise00", 10, 0, "equi"),
    "equi_n10_noise10": ("scenario_n10_noise10", 10, 10, "equi"),
    "equi_n20_noise00": ("scenario_n20_noise00", 20, 0, "equi"),
    "equi_n20_noise10": ("scenario_n20_noise10", 20, 10, "equi"),
    "early_n10_noise00": ("early", 10, 0, "early"),
    "early_n10_noise10": ("early", 10, 10, "early"),
}


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    """Agrega por (method, scenario, param): R²/NMAE/SMAPE/MAE/RMSE + GSI."""
    out = []
    for (method, scen), g in rows.groupby(["method", "scenario"]):
        ms = []
        for p in THETA:
            gg = g[g["param"] == p]
            if gg.empty:
                continue
            m = {"method": method, "scenario": scen, "param": p,
                 "n": len(gg),
                 "r2": r2_score(gg["true"], gg["pred"]),
                 "rmse": rmse(gg["true"], gg["pred"]),
                 "mae": float(np.mean(np.abs(gg["true"] - gg["pred"]))),
                 "nmae": nmae(gg["true"], gg["pred"]),
                 "smape": smape(gg["true"], gg["pred"]),
                 "corr": float(np.corrcoef(gg["true"], gg["pred"])[0, 1])
                 if len(gg) > 2 and gg["true"].std() > 0 else float("nan"),
                 "true_mean": float(gg["true"].mean()),
                 "true_std": float(gg["true"].std()),
                 "pred_mean": float(gg["pred"].mean()),
                 "pred_std": float(gg["pred"].std())}
            ms.append(m)
            out.append(m)
        if len(ms) == 4:
            gsi = gsi_from_param_metrics(ms)
            for m in ms:
                m["gsi"] = gsi
    return pd.DataFrame(out)


def load_twostage(out_dir: Path):
    rows, traj = [], []
    for s2 in sorted((out_dir / "runs").rglob("stage2.json")):
        scen, pat = s2.parent.parent.name, s2.parent.name
        d = json.loads(s2.read_text())
        s1 = json.loads((s2.parent / "stage1.json").read_text())
        for method, key in [("twostage_free", "fit_free"),
                            ("twostage_mu_fixed", "fit_mu_fixed"),
                            ("control_true_dense", "control_true_dense")]:
            fit = d[key]
            if not fit.get("success"):
                continue
            for p in THETA:
                rows.append({"method": method, "scenario": scen,
                             "patient": pat, "param": p,
                             "true": d["theta_true"][p],
                             "pred": fit["theta_hat"][p]})
        traj.append({"scenario": scen, "patient": pat,
                     "rmse_dense_stage1_net": d["rmse_dense_stage1_net"],
                     "rmse_dense_fit_free": d["rmse_dense_fit_free"],
                     "rmse_dense_fit_mu_fixed": d["rmse_dense_fit_mu_fixed"],
                     "rmse_dense_fit_true_dense":
                         d["rmse_dense_fit_true_dense"],
                     "sse_fit_free": d["fit_free"].get("sse"),
                     "rmse_vs_target_free":
                         d["fit_free"].get("rmse_vs_target")})
    return pd.DataFrame(rows), pd.DataFrame(traj)


def load_comparators(patients):
    """BINN conjunta A (E1) y ODE directo (E2) en formato largo."""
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
    # ODE directo con diseño early (sampling_fits.csv, 32 pacientes).
    sf = pd.read_csv(ROOT / "e2" / "sampling" / "sampling_fits.csv")
    sf = sf[sf["patient_id"].isin(patients)]
    for _, r in sf.iterrows():
        scen = ("early_n10_noise00" if r["noise_frac"] == 0.0
                else "early_n10_noise10")
        for p in THETA:
            rows.append({"method": "ode_direct", "scenario": scen,
                         "patient": r["patient_id"], "param": p,
                         "true": r[f"{p}_true"], "pred": r[f"{p}_hat"]})
    # BINN conjunta A con diseño early: solo piloto P000-P003, ruido 0%
    # (binn_pilot_summary.csv). Se marca aparte: no hay early ruido 10%.
    bp = pd.read_csv(ROOT / "e2" / "sampling" / "binn_pilot_summary.csv")
    bp = bp[bp["patient"].isin(patients)]
    for _, r in bp.iterrows():
        scen = ("early_n10_noise00" if r["design"] == "early"
                else "equi_n10_noise00")
        for p in THETA:
            rows.append({"method": "binn_joint_A_earlypilot",
                         "scenario": scen, "patient": r["patient"],
                         "param": p, "true": r[f"{p}_true"],
                         "pred": r[f"{p}_hat"]})
    return pd.DataFrame(rows)


def main():
    out_dir = HERE
    ts_rows, traj = load_twostage(out_dir)
    if ts_rows.empty:
        raise SystemExit("Sin stage2.json en runs/")
    patients = sorted(ts_rows["patient"].unique())
    # Normaliza nombres de escenario two-stage a los del comparador.
    ts = ts_rows.copy()
    ts["scenario_cmp"] = ts["scenario"].map(lambda s: SCEN_MAP[s][0])
    comp = load_comparators(patients)
    # Comparadores solo en los escenarios two-stage corridos: equi usa
    # el nombre scenario_nXX_noiseYY; early usa early_n10_noiseYY.
    scen_cmp = set()
    for s in ts["scenario"].unique():
        kind, n, nz = s.split("_")
        scen_cmp.add(f"scenario_{n}_noise{nz.replace('noise', '')}"
                     if kind == "equi" else s)
    comp = comp[comp["scenario"].isin(scen_cmp)]
    # Une todo en un solo marco con escenario canónico two-stage.
    inv = {v[0]: k for k, v in SCEN_MAP.items()}
    # early comparador colisiona: 'early' es diseño, no escenario; los
    # comparadores early ya traen el nombre two-stage en scenario.
    comp = comp.copy()
    comp["scenario"] = comp["scenario"].map(
        lambda s: s if s.startswith(("equi_", "early_")) else inv.get(s, s))
    all_rows = pd.concat([
        ts.rename(columns={"scenario_cmp": "scenario_cmp2"})
          .drop(columns=["scenario_cmp2"]).rename(
              columns={"scenario": "scenario"}),
        comp], ignore_index=True)
    # Para agregar, usa el escenario canónico two-stage.
    all_rows["scenario"] = all_rows["scenario"].replace(
        {v[0]: k for k, v in SCEN_MAP.items() if v[0].startswith("scenario")})
    ts_rows.to_csv(out_dir / "twostage_per_patient.csv", index=False)
    traj.to_csv(out_dir / "twostage_traj.csv", index=False)
    agg = aggregate(all_rows)
    agg.to_csv(out_dir / "twostage_per_scenario.csv", index=False)
    # Tabla de comparación compacta por método x escenario.
    piv = agg.pivot_table(index=["scenario"], columns="method",
                          values="gsi", aggfunc="first")
    comp_wide = agg.pivot_table(index=["scenario", "param"],
                                columns="method", values="r2",
                                aggfunc="first")
    with open(out_dir / "twostage_analysis.txt", "w") as f:
        f.write("TWO-STAGE: agregación\n")
        f.write(f"Pacientes: {patients}\n")
        f.write(f"Escenarios: {sorted(ts['scenario'].unique())}\n\n")
        f.write("GSI por método y escenario:\n")
        f.write(piv.round(3).to_string())
        f.write("\n\nR² por escenario y parámetro:\n")
        f.write(comp_wide.round(3).to_string())
        f.write("\n\nRMSE denso medio (etapa 1 red / etapa 2 ODE):\n")
        f.write(traj.groupby("scenario")[
            ["rmse_dense_stage1_net", "rmse_dense_fit_free",
             "rmse_dense_fit_mu_fixed"]].mean().round(4).to_string())
        f.write("\n\nMAE por método, escenario y parámetro:\n")
        f.write(agg.pivot_table(index=["scenario", "param"],
                                columns="method", values="mae",
                                aggfunc="first").round(4).to_string())
        f.write("\n")
    print(f"Pacientes: {patients}")
    print(piv.round(3).to_string())
    print("\nRMSE denso medio:")
    print(traj.groupby("scenario")[
        ["rmse_dense_stage1_net", "rmse_dense_fit_free",
         "rmse_dense_fit_mu_fixed"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
