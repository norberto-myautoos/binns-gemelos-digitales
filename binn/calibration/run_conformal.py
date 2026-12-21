#!/usr/bin/env python3
"""
Driver de calibración conformal — piloto antes de E1.

1. Diseño (a) temporal, P000, reutilizando los ensembles ya entrenados
   de UQ_FIX (A y C, n10_noise00 y n10_noise10, 500 épocas): sin
   reentrenar. Score primario normalizado; absoluto como sensibilidad.
2. Diseño (b) por pacientes: entrena ensembles A y C (500 épocas) para
   P001, P002 y P003 en los dos escenarios, y luego:
   - (b) calibración agrupada (pool) con P001+P002, test en P003;
   - (b-sens) calibración temporal propia de cada paciente (P001, P002,
     P003) como referencia.
3. Escribe results/conformal/summary.json, summary.csv y un
   conformal_metrics.json + intervals_test.csv por corrida.

Uso:
    python calibration/run_conformal.py
    (tarda ~10 min: 12 entrenamientos de ~40 s para el diseño (b)).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BINN_DIR = Path(__file__).parent.parent
DATA_DIR = BINN_DIR.parent / "dataset" / "data"
VENV_PY = Path(__file__).parent.parent.parent / ".venv" / "bin" / "python"
OUT_ROOT = BINN_DIR / "results" / "conformal"
VARS = ["T", "E", "R"]

sys.path.insert(0, str(Path(__file__).parent))
from conformal import (  # noqa: E402
    SIGMA_FLOOR, calibrate, conformal_quantile, evaluate, load_eval_points,
    scores_normalized, split_temporal,
)

SCENARIOS = ["scenario_n10_noise00.csv", "scenario_n10_noise10.csv"]
VARIANTS = {
    "A": {"flags": [], "variant": "A_baseline"},
    "C": {"flags": ["--theta-init-mode", "sampled", "--bootstrap"],
          "variant": "C_sampled_bootstrap"},
}


def train_ensemble(variant: str, scenario: str, patient: str) -> Path:
    out_dir = OUT_ROOT / "train" / f"{variant}_{scenario.replace('.csv', '')}_{patient}"
    if (out_dir / "metrics.json").exists():
        print(f"  [reutilizo] {out_dir}")
        return out_dir
    cmd = [str(VENV_PY), str(BINN_DIR / "train.py"),
           "--scenario", scenario, "--patient", patient,
           "--epochs", "500", "--out-dir", str(out_dir),
           "--variant", VARIANTS[variant]["variant"]] + VARIANTS[variant]["flags"]
    print(f"  [entreno] {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise RuntimeError(f"train.py falló: {variant} {scenario} {patient}")
    return out_dir


def theta_error(metrics_path: Path):
    m = json.loads((metrics_path).read_text())
    gt = pd.read_csv(DATA_DIR / "ground_truth.csv")
    row = gt[gt["patient_id"] == m["patient"]].iloc[0]
    errs = {k: float(m["theta_mean"][k] - row[k]) for k in ["rho", "alpha", "beta", "mu"]}
    return errs, m["theta_mean"]


def run_design_a(patient: str, variant: str, scenario: str):
    """Temporal propio, reutilizando predictions de UQ_FIX (solo P000)."""
    short = scenario.replace("scenario_", "").replace(".csv", "")
    pred = BINN_DIR / "results" / "uq_fix" / f"{variant}_{short}" / "predictions.csv"
    df = load_eval_points(pred, DATA_DIR / "trajectories_clean.csv",
                          DATA_DIR / scenario, patient)
    cal, test = split_temporal(df)
    res_norm = calibrate(cal, test, "normalized")
    res_abs = calibrate(cal, test, "absolute")
    out = OUT_ROOT / f"a_temporal_{patient}_{variant}_{scenario.replace('.csv', '')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "conformal_metrics.json").write_text(json.dumps(
        {"design": "a_temporal_own_cal", "patient": patient, "variant": variant,
         "scenario": scenario, "normalized": res_norm, "absolute": res_abs},
        indent=2))
    return {"design": "a_temporal", "patient": patient, "variant": variant,
            "scenario": scenario, "score": "normalized",
            "n_cal": res_norm["n_cal"], "n_test": res_norm["n_test"],
            "q": res_norm["q"],
            "picp_base": res_norm["baseline_test"]["picp_mean"],
            "picp_cal": res_norm["calibrated_test"]["picp_mean"],
            "mpiw_base": res_norm["baseline_test"]["mpiw_mean"],
            "mpiw_cal": res_norm["calibrated_test"]["mpiw_mean"],
            "ece_base": res_norm["baseline_test"]["ece"],
            "ece_cal": res_norm["calibrated_test"]["ece"],
            "rmse": res_norm["calibrated_test"]["rmse_mean"],
            "picp_cal_by_var": res_norm["calibrated_test"]["picp"],
            "mpiw_cal_by_var": res_norm["calibrated_test"]["mpiw"],
            "picp_base_by_var": res_norm["baseline_test"]["picp"],
            "picp_cal_abs": res_abs["calibrated_test"]["picp_mean"],
            "mpiw_cal_abs": res_abs["calibrated_test"]["mpiw_mean"],
            "q_abs": res_abs["q"]}


def run_design_b(variant: str, scenario: str):
    """Pool cal P001+P002 -> test P003, cada uno con su propio ensemble."""
    rows = []
    # Entrenar los 3 pacientes (reutiliza si ya existen).
    pred_paths = {}
    for pid in ["P001", "P002", "P003"]:
        out_dir = train_ensemble(variant, scenario, pid)
        pred_paths[pid] = out_dir / "predictions.csv"
    # (b) pool.
    cal_dfs, test_df = [], None
    for pid in ["P001", "P002"]:
        df = load_eval_points(pred_paths[pid], DATA_DIR / "trajectories_clean.csv",
                              DATA_DIR / scenario, pid)
        cal, _ = split_temporal(df)
        cal_dfs.append(cal)
    df3 = load_eval_points(pred_paths["P003"], DATA_DIR / "trajectories_clean.csv",
                           DATA_DIR / scenario, "P003")
    _, test_df = split_temporal(df3)
    cal_scores = {v: np.concatenate([scores_normalized(c)[v] for c in cal_dfs])
                  for v in VARS}
    q, levels = {}, {}
    for v in VARS:
        q[v], levels[v] = conformal_quantile(cal_scores[v])
    base_hw = {v: 1.96 * test_df[f"{v}_std"].to_numpy() for v in VARS}
    base_sig = {v: test_df[f"{v}_std"].to_numpy() for v in VARS}
    baseline = evaluate(test_df, base_hw, base_sig)
    cal_hw = {v: q[v] * np.maximum(test_df[f"{v}_std"].to_numpy(), SIGMA_FLOOR)
              for v in VARS}
    cal_sig = {v: cal_hw[v] / 1.96 for v in VARS}
    calibrated = evaluate(test_df, cal_hw, cal_sig)
    n_cal = int(sum(len(c) for c in cal_dfs))
    out = OUT_ROOT / f"b_pooled_{variant}_{scenario.replace('.csv', '')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "conformal_metrics.json").write_text(json.dumps(
        {"design": "b_pooled_cal_P001_P002_test_P003", "variant": variant,
         "scenario": scenario, "score": "normalized", "n_cal": n_cal,
         "n_test": int(len(test_df)), "q": q, "level": levels,
         "baseline_test": baseline, "calibrated_test": calibrated}, indent=2))
    errs, _ = theta_error(OUT_ROOT / "train" / f"{variant}_{scenario.replace('.csv', '')}_P003" / "metrics.json")
    rows.append({"design": "b_pooled", "patient": "P003", "variant": variant,
                 "scenario": scenario, "score": "normalized",
                 "n_cal": n_cal, "n_test": int(len(test_df)), "q": q,
                 "picp_base": baseline["picp_mean"], "picp_cal": calibrated["picp_mean"],
                 "mpiw_base": baseline["mpiw_mean"], "mpiw_cal": calibrated["mpiw_mean"],
                 "ece_base": baseline["ece"], "ece_cal": calibrated["ece"],
                 "rmse": calibrated["rmse_mean"],
                 "picp_cal_by_var": calibrated["picp"],
                 "mpiw_cal_by_var": calibrated["mpiw"],
                 "picp_base_by_var": baseline["picp"],
                 "theta_err_rho_P003": errs["rho"]})
    # (b-sens) temporal propio por paciente.
    for pid in ["P001", "P002", "P003"]:
        df = load_eval_points(pred_paths[pid], DATA_DIR / "trajectories_clean.csv",
                              DATA_DIR / scenario, pid)
        cal, test = split_temporal(df)
        res = calibrate(cal, test, "normalized")
        errs, _ = theta_error(OUT_ROOT / "train" / f"{variant}_{scenario.replace('.csv', '')}_{pid}" / "metrics.json")
        rows.append({"design": "b_sens_temporal_own", "patient": pid,
                     "variant": variant, "scenario": scenario,
                     "score": "normalized", "n_cal": res["n_cal"],
                     "n_test": res["n_test"], "q": res["q"],
                     "picp_base": res["baseline_test"]["picp_mean"],
                     "picp_cal": res["calibrated_test"]["picp_mean"],
                     "mpiw_base": res["baseline_test"]["mpiw_mean"],
                     "mpiw_cal": res["calibrated_test"]["mpiw_mean"],
                     "ece_base": res["baseline_test"]["ece"],
                     "ece_cal": res["calibrated_test"]["ece"],
                     "rmse": res["calibrated_test"]["rmse_mean"],
                     "picp_cal_by_var": res["calibrated_test"]["picp"],
                     "mpiw_cal_by_var": res["calibrated_test"]["mpiw"],
                     "picp_base_by_var": res["baseline_test"]["picp"],
                     "theta_err_rho": errs["rho"]})
    return rows


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    print("== Diseño (a) temporal, P000, ensembles UQ_FIX reutilizados ==")
    for variant in ["A", "C"]:
        for scenario in SCENARIOS:
            row = run_design_a("P000", variant, scenario)
            errs, _ = theta_error(BINN_DIR / "results" / "uq_fix" /
                                  f"{variant}_{scenario.replace('scenario_', '').replace('.csv', '')}" / "metrics.json")
            row["theta_err_rho"] = errs["rho"]
            all_rows.append(row)
            print(f"  {variant} {scenario}: PICP base {row['picp_base']:.2f} -> "
                  f"cal {row['picp_cal']:.2f}, MPIW {row['mpiw_base']:.3f} -> "
                  f"{row['mpiw_cal']:.3f}, ECE {row['ece_base']:.2f} -> {row['ece_cal']:.2f}")
    print("== Diseño (b) por pacientes ==")
    for variant in ["A", "C"]:
        for scenario in SCENARIOS:
            rows = run_design_b(variant, scenario)
            all_rows.extend(rows)
            for row in rows:
                print(f"  {row['design']} {variant} {scenario} {row['patient']}: "
                      f"PICP base {row['picp_base']:.2f} -> cal {row['picp_cal']:.2f}, "
                      f"MPIW {row['mpiw_base']:.3f} -> {row['mpiw_cal']:.3f}, "
                      f"ECE {row['ece_base']:.2f} -> {row['ece_cal']:.2f}")
    (OUT_ROOT / "summary.json").write_text(json.dumps(all_rows, indent=2, default=str))
    flat = []
    for r in all_rows:
        f = dict(r)
        f["q"] = json.dumps(r["q"])
        f["picp_cal_by_var"] = json.dumps(r["picp_cal_by_var"])
        f["mpiw_cal_by_var"] = json.dumps(r["mpiw_cal_by_var"])
        f["picp_base_by_var"] = json.dumps(r["picp_base_by_var"])
        if "q_abs" in f:
            f["q_abs"] = json.dumps(f["q_abs"])
        flat.append(f)
    pd.DataFrame(flat).to_csv(OUT_ROOT / "summary.csv", index=False)
    print(f"Resumen en {OUT_ROOT / 'summary.csv'}")


if __name__ == "__main__":
    main()
