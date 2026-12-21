#!/usr/bin/env python3
"""
Piloto BINN del bloque 3 de E2 (sampling) — opcional, secundario.

Compara el diseño ganador del baseline ODE (early) contra el control
(equi) con la BINN mínima de E1 (variante A: theta centrado, sin
bootstrap, lambda_phys=1.0, 500 épocas, 5 miembros, hidden=64,
n_colloc=100), en P000-P003, n=10, ruido 0%.

Reutiliza binn/train.py sin modificarlo: se le pasa un --data-dir
propio (e2/sampling/binn_pilot_data/) con enlaces simbólicos a
ground_truth.csv y trajectories_clean.csv y con los dos escenarios de
muestreo construidos desde designs.csv. Con 4 pacientes no se calcula
R² (n=4 no es significativo); se comparan los errores por paciente
(theta inferido vs. verdadero) y el RMSE de trayectoria.

Uso:
    python run_binn_pilot.py [--workers 3]
Salidas: e2/sampling/binn_pilot/<diseno>/<paciente>/metrics.json
         (+ theta_inferred.csv, predictions.csv, como en E1) y
         e2/sampling/binn_pilot_summary.csv con el agregado por diseño.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
BINN_DIR = HERE.parent.parent / "binn"
DATA_DIR = HERE / "binn_pilot_data"
OUT_DIR = HERE / "binn_pilot"
DESIGNS = ["equi", "early"]
PATIENTS = ["P000", "P001", "P002", "P003"]
EPOCHS = 500


def build_pilot_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    src = HERE.parent.parent / "dataset" / "data"
    for name in ["ground_truth.csv", "trajectories_clean.csv"]:
        link = DATA_DIR / name
        if not link.exists():
            link.symlink_to(src / name)
    designs = pd.read_csv(HERE / "designs.csv")
    for design in DESIGNS:
        sub = designs[(designs["design"] == design)
                      & (designs["noise_frac"] == 0.0)].copy()
        sub["n_obs"] = 10
        sub = sub[["patient_id", "t", "T_obs", "E_obs", "R_obs",
                   "T_clean", "E_clean", "R_clean", "noise_frac", "n_obs"]]
        sub.to_csv(DATA_DIR / f"scenario_sampling_{design}_noise00.csv",
                   index=False)
    print(f"Datos piloto en {DATA_DIR} (2 escenarios, ruido 0%)")


def run_one(job):
    design, patient = job
    scenario = f"scenario_sampling_{design}_noise00.csv"
    out = OUT_DIR / design / patient
    if (out / "metrics.json").exists():
        return design, patient, "ya hecho (saltado)", 0.0
    t0 = time.time()
    # Hilos BLAS a 1, como en binn/run_e1.py: sin esto, cada proceso
    # torch genera varios hilos y las 3 workers se pelean por 1.5 CPU
    # (sin el límite, el primer lote tardó >15 min sin terminar).
    import os
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, str(BINN_DIR / "train.py"),
           "--data-dir", str(DATA_DIR), "--scenario", scenario,
           "--patient", patient, "--epochs", str(EPOCHS),
           "--variant", "sampling_pilot_A",
           "--out-dir", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        (out / "FAILED.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / "FAILED.txt").write_text(proc.stdout + "\n" + proc.stderr)
        return design, patient, f"FALLO rc={proc.returncode}", dt
    return design, patient, "OK", dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    build_pilot_data()
    jobs = [(d, p) for d in DESIGNS for p in PATIENTS]
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for design, patient, status, dt in ex.map(run_one, jobs):
            print(f"  {design} {patient}: {status} ({dt:.0f} s)",
                  flush=True)
    # Agregado por diseño (errores por paciente, no R²: n=4).
    gt = pd.read_csv(DATA_DIR / "ground_truth.csv").set_index("patient_id")
    rows = []
    for design in DESIGNS:
        for patient in PATIENTS:
            mpath = OUT_DIR / design / patient / "metrics.json"
            if not mpath.exists():
                rows.append({"design": design, "patient": patient,
                             "ok": False})
                continue
            m = json.loads(mpath.read_text())
            row = {"design": design, "patient": patient, "ok": True,
                   "rmse_traj_vs_clean": m["rmse_traj_vs_clean"],
                   "rmse_dense_vs_clean": m.get("rmse_dense_vs_clean")}
            for k in ["rho", "alpha", "beta", "mu"]:
                row[f"{k}_true"] = float(gt.loc[patient, k])
                row[f"{k}_hat"] = m["theta_mean"][k]
                row[f"{k}_abs_err"] = abs(m["theta_mean"][k]
                                          - float(gt.loc[patient, k]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "binn_pilot_summary.csv", index=False)
    print(df.to_string(index=False))
    print(f"Total piloto BINN: {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
