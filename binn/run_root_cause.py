#!/usr/bin/env python3
"""Driver del piloto ROOT_CAUSE: correcciones (a) IC, (b) escalado,
(c) C a 1000 épocas, sobre A y C, P000-P003, n10_noise00/n10_noise10.

Uso:  python run_root_cause.py [--workers N] [--dry-run]
Cada corrida: train.py con OMP_NUM_THREADS=1, venv del proyecto.
Resultados en results/root_cause/<config>/<paciente>_<escenario>/.
Si metrics.json ya existe, la corrida se salta (reanudable).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
PY = Path(sys.executable)
PATIENTS = ["P000", "P001", "P002", "P003"]
SCENARIOS = ["scenario_n10_noise00.csv", "scenario_n10_noise10.csv"]

# (nombre, kwargs de train.py)
CONFIGS = [
    ("A_IC", dict(lambda_ic=10.0)),
    ("A_scale", dict(scale_data=True)),
    ("A_IC_scale", dict(lambda_ic=10.0, scale_data=True)),
    ("C_IC", dict(theta_init_mode="sampled", bootstrap=True, lambda_ic=10.0)),
    ("C_scale", dict(theta_init_mode="sampled", bootstrap=True, scale_data=True)),
    ("C_IC_scale", dict(theta_init_mode="sampled", bootstrap=True,
                        lambda_ic=10.0, scale_data=True)),
    ("C_1000", dict(theta_init_mode="sampled", bootstrap=True, epochs=1000)),
    ("C_IC_scale_1000", dict(theta_init_mode="sampled", bootstrap=True,
                             lambda_ic=10.0, scale_data=True, epochs=1000)),
    # Sensibilidades añadidas tras ver los primeros resultados: el peso
    # lambda_ic=10 empeora el ajuste global y el escalado deja
    # lambda_phys=1 despreciable frente a la pérdida escalada.
    ("A_IC1", dict(lambda_ic=1.0)),
    ("C_IC1", dict(theta_init_mode="sampled", bootstrap=True, lambda_ic=1.0)),
    ("A_scale_phys100", dict(scale_data=True, lambda_phys=100.0)),
    ("C_scale_phys100", dict(theta_init_mode="sampled", bootstrap=True,
                             scale_data=True, lambda_phys=100.0)),
]


def build_jobs():
    jobs = []
    for name, kw in CONFIGS:
        epochs = kw.get("epochs", 500)
        for patient in PATIENTS:
            for scenario in SCENARIOS:
                out = HERE / "results" / "root_cause" / name / f"{patient}_{scenario[:-4]}"
                cmd = [str(PY), "train.py", "--scenario", scenario,
                       "--patient", patient, "--epochs", str(epochs),
                       "--variant", name, "--out-dir", str(out)]
                if kw.get("theta_init_mode") == "sampled":
                    cmd += ["--theta-init-mode", "sampled"]
                if kw.get("bootstrap"):
                    cmd += ["--bootstrap"]
                if kw.get("lambda_ic"):
                    cmd += ["--lambda-ic", str(kw["lambda_ic"])]
                if kw.get("scale_data"):
                    cmd += ["--scale-data"]
                if kw.get("lambda_phys"):
                    cmd += ["--lambda-phys", str(kw["lambda_phys"])]
                jobs.append((name, patient, scenario, out, cmd))
    return jobs


def run_job(job):
    name, patient, scenario, out, cmd = job
    if (out / "metrics.json").exists():
        return name, patient, scenario, "skipped"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    log = HERE / "results" / "root_cause" / "run_log.txt"
    with open(log, "a") as f:
        f.write(f"\n===== {name} {patient} {scenario} rc={r.returncode} =====\n")
        f.write(r.stdout[-3000:])
        f.write(r.stderr[-2000:])
    return name, patient, scenario, "ok" if r.returncode == 0 else f"FAIL rc={r.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    jobs = build_jobs()
    print(f"{len(jobs)} corridas planeadas")
    if args.dry_run:
        for j in jobs:
            print(" ".join(j[4]))
        return
    (HERE / "results" / "root_cause").mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futs):
            name, patient, scenario, status = fut.result()
            print(f"{name} {patient} {scenario}: {status}", flush=True)
            if status == "ok" or status == "skipped":
                done += 1
            else:
                failed.append((name, patient, scenario, status))
    print(f"Terminado: {done} ok/saltadas, {len(failed)} fallidas: {failed}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
