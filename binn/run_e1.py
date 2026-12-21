#!/usr/bin/env python3
"""Driver del Experimento E1 completo: A para parámetros, C solo para UQ.

Uso:  python run_e1.py [--workers N] [--dry-run] [--only A|C]
1024 corridas planeadas: 2 variantes x 16 escenarios x 32 pacientes,
500 épocas, 5 miembros por ensemble.
  A: default (theta centrado, sin bootstrap, lambda_phys=1.0)
  C: --theta-init-mode sampled --bootstrap (UQ_FIX, solo PICP/MPIW/ECE)
Resultados en results/e1/<A|C>/<escenario>/<paciente>/.
Si metrics.json ya existe, la corrida se salta (reanudable).
"""
from __future__ import annotations

import argparse
import os
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent
PY = Path(sys.executable)
PATIENTS = [f"P{i:03d}" for i in range(32)]
SCENARIOS = [
    f"scenario_n{n:02d}_noise{nz:02d}.csv"
    for n in (5, 10, 15, 20) for nz in (0, 5, 10, 20)
]


def build_jobs(only):
    jobs = []
    variants = []
    if only in (None, "A"):
        variants.append(("A", []))
    if only in (None, "C"):
        variants.append(("C", ["--theta-init-mode", "sampled", "--bootstrap"]))
    for variant, extra in variants:
        for scenario in SCENARIOS:
            stem = scenario[:-4]
            for patient in PATIENTS:
                out = HERE / "results" / "e1" / variant / stem / patient
                cmd = [str(PY), "train.py", "--scenario", scenario,
                       "--patient", patient, "--epochs", "500",
                       "--variant", variant, "--out-dir", str(out)] + extra
                jobs.append((variant, patient, scenario, out, cmd))
    return jobs


def run_job(job):
    variant, patient, scenario, out, cmd = job
    if (out / "metrics.json").exists():
        return variant, patient, scenario, "skipped"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    r = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    log = HERE / "results" / "e1" / "run_log.txt"
    with open(log, "a") as f:
        f.write(f"\n===== {variant} {patient} {scenario} rc={r.returncode} =====\n")
        f.write(r.stdout[-2000:])
        f.write(r.stderr[-1500:])
    return variant, patient, scenario, "ok" if r.returncode == 0 else f"FAIL rc={r.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["A", "C"], default=None)
    args = ap.parse_args()
    jobs = build_jobs(args.only)
    print(f"{len(jobs)} corridas planeadas", flush=True)
    if args.dry_run:
        for j in jobs[:3]:
            print(" ".join(j[4]))
        return
    (HERE / "results" / "e1").mkdir(parents=True, exist_ok=True)
    done, failed = 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fut in as_completed(futs):
            variant, patient, scenario, status = fut.result()
            print(f"{variant} {patient} {scenario}: {status}", flush=True)
            if status in ("ok", "skipped"):
                done += 1
            else:
                failed.append((variant, patient, scenario, status))
    print(f"Terminado: {done} ok/saltadas, {len(failed)} fallidas: {failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
