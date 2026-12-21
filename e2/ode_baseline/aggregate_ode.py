#!/usr/bin/env python3
"""Agregación del baseline ODE directo — E2, bloque 2.

Lee e2/ode_baseline/fits/<escenario>/<paciente>/fit.json y calcula, con
las definiciones EXACTAS del protocolo E1 §6 (mismas funciones que
binn/models/binn_ensemble.py, reimplementadas aquí para no depender de
torch):
  - Por parámetro y escenario (32 pacientes): R², RMSE, MAE, NMAE
    (MAE / rango de los valores verdaderos), SMAPE (%).
  - GSI por escenario (Maestro v1.0): score_p = (R²_p recortado a [0,1]
    + (1-NMAE_p) + (1-SMAPE_p/100))/3; GSI = promedio_p(score_p).
  - RI por parámetro: promedio_n(R²_{p,n,20%}/R²_{p,n,0%}), recortado a
    [0,1]; si R² a 0% es <= 0 en un n, ese n se excluye.
  - RMSE de trayectoria vs limpia en los puntos observados (media sobre
    pacientes; definición idéntica a E1: rmse aplanado T/E/R) y RMSE
    denso (malla de 61 puntos vs trajectories_clean.csv, no interpolado
    desde *_clean).
  - Diagnósticos: fracción de ajustes con theta en un bound, y acuerdo
    entre los 4 inicios (¿mínimos locales distintos o mismo mínimo?).

Comparación con la BINN (variante A): lee
binn/results/e1/e1_per_scenario.csv y e1_per_patient.csv y produce la
tabla lado a lado ODE vs BINN-A por parámetro y escenario. Las cifras
BINN se copian de esos archivos, no se recalculan ni se inventan.

Salidas (en e2/ode_baseline/):
  ode_per_patient.csv   (variant=ODE; mismo esquema que e1_per_patient.csv)
  ode_per_scenario.csv  (métricas ODE + columnas *_binnA de comparación)
  ode_comparison.csv    (tabla larga ODE vs BINN-A por escenario/parámetro)
  ode_stats.json        (resumen, RI, diagnósticos de bounds e inicios)
Uso: python aggregate_ode.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
DATA = ROOT / "dataset" / "data"
E1 = ROOT / "binn" / "results" / "e1"
FITS = HERE / "fits"

PARAMS = ["rho", "alpha", "beta", "mu"]
SCENARIOS = [f"scenario_n{n:02d}_noise{nz:02d}"
             for n in (5, 10, 15, 20) for nz in (0, 5, 10, 20)]
BOUNDS_LO = {"rho": 0.01, "alpha": 0.01, "beta": 0.001, "mu": 0.001}
BOUNDS_HI = {"rho": 1.0, "alpha": 2.0, "beta": 0.5, "mu": 0.5}
FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, kdrug=0.5, T0=0.1, E0=0.2, R0=0.0)


def r2_score(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y, float)
                                  - np.asarray(yhat, float)) ** 2)))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y, float)
                                - np.asarray(yhat, float))))


def nmae(y, yhat):
    y = np.asarray(y, float)
    rng = float(y.max() - y.min())
    if rng == 0:
        return mae(y, yhat)
    return mae(y, yhat) / rng


def smape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = np.abs(y) + np.abs(yhat)
    terms = np.where(denom == 0, 0.0, 2.0 * np.abs(yhat - y) / denom)
    return float(np.mean(terms) * 100.0)


def gsi_from_param_metrics(pm):
    scores = []
    for m in pm:
        r2 = min(max(m["r2"], 0.0), 1.0)
        scores.append((r2 + (1 - m["nmae"]) + (1 - m["smape"] / 100.0)) / 3.0)
    return float(min(max(np.mean(scores), 0.0), 1.0))


def ri_from_r2(r2_at_0, r2_at_20):
    ratios = [a / b for a, b in zip(r2_at_20, r2_at_0) if b > 0]
    if not ratios:
        return float("nan")
    return float(min(max(np.mean(ratios), 0.0), 1.0))


def rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = (FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
          - FIXED["delta"] * E - mu * E * T)
    dR = beta * T - FIXED["kdeg"] * R
    return [dT, dE, dR]


def solve_theta(theta, t_eval):
    sol = solve_ivp(rhs, (0.0, 30.0), [FIXED["T0"], FIXED["E0"], FIXED["R0"]],
                    args=(theta,), t_eval=t_eval, method="RK45",
                    rtol=1e-7, atol=1e-9)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError("solve_ivp falló en agregado denso")
    return sol.y.T


def parse_scenario(stem):
    m = re.match(r"scenario_n(\d+)_noise(\d+)$", stem)
    return int(m.group(1)), int(m.group(2))


def main():
    gt = pd.read_csv(DATA / "ground_truth.csv").set_index("patient_id")
    patients = [f"P{i:03d}" for i in range(32)]
    # Trayectorias limpias densas (301 puntos) para el RMSE denso real.
    traj = pd.read_csv(DATA / "trajectories_clean.csv")
    t_grid = np.linspace(0.0, 30.0, 61)
    clean_dense = {}
    for pid in patients:
        sub = traj[traj["patient_id"] == pid].sort_values("t")
        clean_dense[pid] = np.column_stack([
            np.interp(t_grid, sub["t"].to_numpy(float),
                      sub[c].to_numpy(float)) for c in ("T", "E", "R")])

    # Cargar ajustes ODE.
    fits = {}
    missing = []
    for stem in SCENARIOS:
        for pid in patients:
            fp = FITS / stem / pid / "fit.json"
            if fp.exists():
                fits[(stem, pid)] = json.loads(fp.read_text())
            else:
                missing.append((stem, pid))
    print(f"Ajustes ODE cargados: {len(fits)}/512; faltan: {len(missing)}")
    if missing:
        print(f"  Primeros faltantes: {missing[:10]}")
    if len(fits) < 512:
        print("ADVERTENCIA: malla incompleta; las métricas usan solo los "
              "pacientes presentes en cada escenario.")

    # BINN-A para comparación (cifras copiadas, no recalculadas).
    binn_scen = pd.read_csv(E1 / "e1_per_scenario.csv").set_index("scenario")

    rows, prow, comp_rows = [], [], []
    stats = {"n_fits": len(fits), "n_missing": len(missing),
             "missing": [f"{s}/{p}" for s, p in missing]}
    for stem in SCENARIOS:
        n_obs, noise = parse_scenario(stem)
        pids = [p for p in patients if (stem, p) in fits]
        if not pids:
            continue
        pm = []
        traj_rmses, traj_rmses_dense = [], []
        for p in PARAMS:
            y = np.array([gt.loc[pid, p] for pid in pids])
            yhat = np.array([fits[(stem, pid)]["theta_hat"][p]
                             for pid in pids])
            pm.append({"param": p, "r2": r2_score(y, yhat),
                       "rmse": rmse(y, yhat), "mae": mae(y, yhat),
                       "nmae": nmae(y, yhat), "smape": smape(y, yhat),
                       "corr": float(np.corrcoef(y, yhat)[0, 1])
                       if len(pids) > 2 else float("nan"),
                       "true_mean": float(y.mean()),
                       "true_std": float(y.std(ddof=1)),
                       "pred_mean": float(yhat.mean()),
                       "pred_std": float(yhat.std(ddof=1))})
            for pid, yi, yhi in zip(pids, y, yhat):
                prow.append({"variant": "ODE", "scenario": stem,
                             "n_obs": n_obs, "noise": noise, "patient": pid,
                             "param": p, "true": yi, "pred": yhi,
                             "abs_err": abs(yi - yhi), "err": yhi - yi})
        gsi = gsi_from_param_metrics(pm)
        for pid in pids:
            f = fits[(stem, pid)]
            traj_rmses.append(f["rmse_traj_vs_clean"])
            theta = [f["theta_hat"][p] for p in PARAMS]
            pred_dense = solve_theta(theta, t_grid)
            traj_rmses_dense.append(
                float(np.sqrt(np.mean((pred_dense - clean_dense[pid]) ** 2))))
        row = {"scenario": stem, "n_obs": n_obs, "noise": noise,
               "n_patients": len(pids), "gsi": gsi,
               "traj_rmse": float(np.mean(traj_rmses)),
               "traj_rmse_dense": float(np.mean(traj_rmses_dense)),
               "traj_rmse_binnA": float(binn_scen.loc[stem, "traj_rmse_A"]),
               "traj_rmse_dense_binnA":
                   float(binn_scen.loc[stem, "traj_rmse_dense_A"]),
               "gsi_binnA": float(binn_scen.loc[stem, "gsi"])}
        for m in pm:
            p = m["param"]
            for k in ("r2", "rmse", "mae", "nmae", "smape", "corr",
                      "true_mean", "true_std", "pred_mean", "pred_std"):
                row[f"{p}_{k}"] = m[k]
            # Columnas BINN-A (copiadas de e1_per_scenario.csv).
            for k in ("r2", "rmse", "mae", "nmae", "smape"):
                row[f"{p}_{k}_binnA"] = float(binn_scen.loc[stem, f"{p}_{k}"])
            comp_rows.append({
                "scenario": stem, "n_obs": n_obs, "noise": noise,
                "param": p,
                "r2_ode": m["r2"], "r2_binnA": row[f"{p}_r2_binnA"],
                "nmae_ode": m["nmae"], "nmae_binnA": row[f"{p}_nmae_binnA"],
                "smape_ode": m["smape"], "smape_binnA": row[f"{p}_smape_binnA"],
                "rmse_ode": m["rmse"], "rmse_binnA": row[f"{p}_rmse_binnA"],
                "corr_ode": m["corr"]})
        rows.append(row)

    scen = pd.DataFrame(rows)
    per_patient = pd.DataFrame(prow)
    comp = pd.DataFrame(comp_rows)
    scen.to_csv(HERE / "ode_per_scenario.csv", index=False)
    per_patient.to_csv(HERE / "ode_per_patient.csv", index=False)
    comp.to_csv(HERE / "ode_comparison.csv", index=False)

    # RI por parámetro (Maestro; solo si hay R² a 0% > 0).
    ri = {}
    for p in PARAMS:
        r2_0, r2_20 = [], []
        for n in (5, 10, 15, 20):
            s0 = scen[(scen["n_obs"] == n) & (scen["noise"] == 0)]
            s20 = scen[(scen["n_obs"] == n) & (scen["noise"] == 20)]
            if len(s0) and len(s20):
                r2_0.append(float(s0[f"{p}_r2"].iloc[0]))
                r2_20.append(float(s20[f"{p}_r2"].iloc[0]))
        ri[p] = ri_from_r2(r2_0, r2_20)
    stats["ri"] = {p: (None if np.isnan(v) else v) for p, v in ri.items()}
    stats["ri_r2_at_0"] = {p: [float(scen[(scen["n_obs"] == n)
                                          & (scen["noise"] == 0)]
                                     [f"{p}_r2"].iloc[0])
                               for n in (5, 10, 15, 20)] for p in PARAMS}
    stats["ri_r2_at_20"] = {p: [float(scen[(scen["n_obs"] == n)
                                           & (scen["noise"] == 20)]
                                      [f"{p}_r2"].iloc[0])
                                for n in (5, 10, 15, 20)] for p in PARAMS}

    # Diagnóstico 1: theta en bounds (por parámetro, toda la malla).
    for p in PARAMS:
        vals = np.array([fits[k]["theta_hat"][p] for k in fits])
        lo = np.isclose(vals, BOUNDS_LO[p], rtol=0, atol=1e-9)
        hi = np.isclose(vals, BOUNDS_HI[p], rtol=0, atol=1e-9)
        stats[f"at_bound_{p}"] = {"n_lo": int(lo.sum()),
                                  "n_hi": int(hi.sum()),
                                  "n_total": int(len(vals))}
    # Diagnóstico 2: acuerdo entre los 4 inicios.
    agree, disagree = 0, 0
    max_spread = []
    for k, f in fits.items():
        thetas = np.array([v["theta"] for v in f["starts"].values()
                           if v.get("theta") is not None])
        if len(thetas) < 2:
            continue
        spread = float(np.max(np.max(thetas, axis=0)
                              - np.min(thetas, axis=0)))
        max_spread.append(spread)
        if spread < 1e-6:
            agree += 1
        else:
            disagree += 1
    stats["multistart"] = {"agree_all4": agree, "disagree": disagree,
                           "max_spread_median": float(np.median(max_spread)),
                           "max_spread_max": float(np.max(max_spread))}
    # Resumen por parámetro (media de los 16 escenarios).
    stats["mean_over_scenarios"] = {
        p: {k: float(scen[f"{p}_{k}"].mean()) for k in
            ("r2", "rmse", "nmae", "smape", "corr")} for p in PARAMS}
    stats["mean_over_scenarios_binnA"] = {
        p: {k: float(scen[f"{p}_{k}_binnA"].mean()) for k in
            ("r2", "rmse", "nmae", "smape")} for p in PARAMS}
    stats["gsi"] = {"min": float(scen["gsi"].min()),
                    "max": float(scen["gsi"].max()),
                    "mean": float(scen["gsi"].mean())}
    stats["gsi_binnA"] = {"min": float(scen["gsi_binnA"].min()),
                          "max": float(scen["gsi_binnA"].max()),
                          "mean": float(scen["gsi_binnA"].mean())}
    stats["traj_rmse"] = {"mean": float(scen["traj_rmse"].mean()),
                          "mean_dense": float(scen["traj_rmse_dense"].mean())}
    stats["traj_rmse_binnA"] = {
        "mean": float(scen["traj_rmse_binnA"].mean()),
        "mean_dense": float(scen["traj_rmse_dense_binnA"].mean())}
    (HERE / "ode_stats.json").write_text(json.dumps(stats, indent=2))
    print(scen[["scenario", "gsi"] + [f"{p}_r2" for p in PARAMS]]
          .to_string(index=False))
    print(f"\nGSI ODE: {stats['gsi']['min']:.3f}–{stats['gsi']['max']:.3f} "
          f"(media {stats['gsi']['mean']:.3f}); "
          f"GSI BINN-A: {stats['gsi_binnA']['min']:.3f}–"
          f"{stats['gsi_binnA']['max']:.3f}")
    print(f"RI ODE: {stats['ri']}")
    print(f"Multi-start: acuerdo total en {agree}, desacuerdo en {disagree}")
    print("Salidas: ode_per_scenario.csv, ode_per_patient.csv, "
          "ode_comparison.csv, ode_stats.json")


if __name__ == "__main__":
    main()
