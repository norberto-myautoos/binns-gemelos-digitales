#!/usr/bin/env python3
"""Benchmarking formal E2: two-stage-IC vs ODE directo (BINNs).

Cierra E2. Factorial COMPLETO del Maestro v1.0: n_obs 5/10/15/20 x
ruido 0/5/10/20 % (16 escenarios), 32 pacientes, diseño equi.

Métodos (mismas condiciones: mismos 32 pacientes, mismos escenarios,
mismas semillas donde aplique):
  A) ODE directo — YA MEDIDO, factorial completo en
     e2/ode_baseline/ode_per_patient.csv (2048 filas). NO se re-corre.
  B) Two-stage IC t_norm, mu fijado en 0.105 (candidato principal).
  C) Two-stage IC t_norm, mu libre (segundo candidato).
  D) BINN conjunta, física corregida, lambda_phys=1.0.
  E) BINN conjunta E1 original (física rota) — comparador HISTÓRICO,
     factorial completo en binn/results/e1/e1_per_patient.csv.
     NO se re-corre; se etiqueta como histórico.

Trabajo NUEVO de este driver (12 escenarios que faltaban para B/C/D:
n05/n15 x 4 ruidos, n10/n20 x ruido 5/20 %):
  --part ic:    brazo E de ic_driver.py (run_job, arm "E"): la etapa 1
                de la red IC t_norm (lambda=0) es LA MISMA para B y C;
                solo cambia la etapa 2 (fit libre vs mu fijado), que
                run_job calcula en el mismo trabajo. 384 trabajos.
                Salidas en benchmark/runs/E/equi_<esc>/<paciente>/.
  --part joint: BINN conjunta lambda=1 con la física ya corregida en
                binn_ensemble.py, vía failure_experiments.train_ensemble
                (mismo bucle que lambda_sweep.py). 384 trabajos.
                Salidas en benchmark/runs/lam1.0/<esc>/<paciente>/.

Reutilización (no re-corrida): los 4 escenarios ya medidos
(n10/n20 x ruido 0/10 %) se toman de ic_per_patient.csv (B/C) y de
lambda_merged_per_patient.csv (D, lambda=1.0, n=32).

Por qué no se importan twostage.py / lambda_sweep.py directamente:
ic_driver.py ya documenta que importar twostage.py rompe el driver
por set_num_interop_threads doble (por eso fit_dense está copiado
allí); aquí se reutiliza ic_driver.run_job tal cual. Para D se usa
benchmark_jobs.run_joint_job (módulo propio, picklable por el Pool),
que envuelve train_ensemble y añade elapsed_s.

Uso:
    python benchmark_driver.py --part pilot            # verificación
    python benchmark_driver.py --part ic               # 384 trabajos B/C
    python benchmark_driver.py --part joint            # 384 trabajos D
    python benchmark_driver.py --part ic --scenarios equi_n05_noise05 \\
        --patients P000,P001
Reanudable: omite trabajos con su archivo de salida ya existente.
Sin datos reales. No se toca train.py ni sus defaults.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/

ALL_PATIENTS = [f"P{i:03d}" for i in range(32)]
N_OBS = [5, 10, 15, 20]
NOISES = [0, 5, 10, 20]
ALL_SCEN_E = [f"equi_n{n:02d}_noise{noise:02d}" for n in N_OBS for noise in NOISES]
MEASURED_E = ["equi_n10_noise00", "equi_n10_noise10",
              "equi_n20_noise00", "equi_n20_noise10"]
NEW_E = [s for s in ALL_SCEN_E if s not in MEASURED_E]
PILOT_PATIENTS = ["P000", "P001"]


def scen_to_scenarioform(equi_scen: str) -> str:
    return equi_scen.replace("equi_", "scenario_")


def run_ic(scenarios, patients, workers, tag):
    """Brazo E de ic_driver.py (two-stage IC t_norm, B y C a la vez)."""
    sys.path.insert(0, str(ROOT / "e2" / "ic_construction"))
    import ic_driver  # noqa: E402  (fija torch a 1 hilo, como antes)
    jobs = [("E", s, p, str(HERE)) for s in scenarios for p in patients]
    pending = [j for j in jobs
               if not (HERE / "runs" / "E" / j[1] / j[2] / "stage2.json").exists()]
    print(f"[ic] Trabajos: {len(jobs)} (1 brazo x {len(scenarios)} esc. x "
          f"{len(patients)} pac.), pendientes: {len(pending)}, "
          f"{workers} workers", flush=True)
    t0 = time.time()
    results = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(ic_driver.run_job, pending), 1):
                results.append(r)
                if i % 16 == 0 or i == len(pending):
                    print(f"  [ic] {i}/{len(pending)} ({time.time()-t0:.0f}s)",
                          flush=True)
    else:
        for i, j in enumerate(pending, 1):
            results.append(ic_driver.run_job(j))
            print(f"  [ic] {i}/{len(pending)} ({time.time()-t0:.0f}s)", flush=True)
    done = [r for r in results if not r.get("skipped")]
    elapsed = [r["elapsed_s"] for r in done if r.get("elapsed_s")]
    meta = {"part": "ic", "tag": tag, "scenarios": scenarios,
            "patients": patients, "n_jobs_total": len(jobs),
            "n_done_this_run": len(done), "n_pending_at_start": len(pending),
            "elapsed_s": time.time() - t0,
            "elapsed_per_job_s": {"mean": float(sum(elapsed) / len(elapsed))
                                  if elapsed else None,
                                  "min": float(min(elapsed)) if elapsed else None,
                                  "max": float(max(elapsed)) if elapsed else None,
                                  "n": len(elapsed)}}
    (HERE / f"run_ic_{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[ic] Hecho: {len(done)} nuevos, {time.time()-t0:.1f}s "
          f"(media/trabajo {meta['elapsed_per_job_s']['mean']})", flush=True)
    return meta


def run_joint(scenarios_equi, patients, workers, tag):
    """BINN conjunta lambda=1, física corregida (método D)."""
    sys.path.insert(0, str(HERE))
    import benchmark_jobs  # noqa: E402
    jobs = [(p, scen_to_scenarioform(s), f"lam1.0/{scen_to_scenarioform(s)}/{p}")
            for s in scenarios_equi for p in patients]
    pending = [j for j in jobs
               if not (HERE / "runs" / j[2] / "metrics.json").exists()]
    print(f"[joint] Trabajos: {len(jobs)} ({len(scenarios_equi)} esc. x "
          f"{len(patients)} pac.), pendientes: {len(pending)}, "
          f"{workers} workers", flush=True)
    t0 = time.time()
    results = []
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(
                    benchmark_jobs.run_joint_job, pending), 1):
                results.append(r)
                if not r.get("ok"):
                    print(f"  [joint] FALLO {r}", flush=True)
                if i % 16 == 0 or i == len(pending):
                    print(f"  [joint] {i}/{len(pending)} ({time.time()-t0:.0f}s)",
                          flush=True)
    else:
        for i, j in enumerate(pending, 1):
            results.append(benchmark_jobs.run_joint_job(j))
            print(f"  [joint] {i}/{len(pending)} ({time.time()-t0:.0f}s)",
                  flush=True)
    done = [r for r in results if r.get("ok")]
    fails = [r for r in results if not r.get("ok")]
    elapsed = [r["elapsed_s"] for r in done]
    meta = {"part": "joint", "tag": tag, "scenarios": scenarios_equi,
            "patients": patients, "n_jobs_total": len(jobs),
            "n_done_this_run": len(done), "n_fail": len(fails),
            "n_pending_at_start": len(pending),
            "elapsed_s": time.time() - t0,
            "elapsed_per_job_s": {"mean": float(sum(elapsed) / len(elapsed))
                                  if elapsed else None,
                                  "min": float(min(elapsed)) if elapsed else None,
                                  "max": float(max(elapsed)) if elapsed else None,
                                  "n": len(elapsed)},
            "failures": fails}
    (HERE / f"run_joint_{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[joint] Hecho: {len(done)} nuevos, {len(fails)} fallos, "
          f"{time.time()-t0:.1f}s "
          f"(media/trabajo {meta['elapsed_per_job_s']['mean']})", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["pilot", "ic", "joint", "all"],
                    default="pilot")
    ap.add_argument("--scenarios", type=str, default=None,
                    help="Lista equi_... separada por comas. Default: "
                         "piloto (n10_noise00 + n05_noise05) o NEW_12.")
    ap.add_argument("--patients", type=str, default=None,
                    help="'all' (32), 'pilot' (P000-P001) o lista P000,...")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", type=str, default="full")
    args = ap.parse_args()

    if args.patients in (None, "all"):
        patients = ALL_PATIENTS
    elif args.patients == "pilot":
        patients = PILOT_PATIENTS
    else:
        patients = args.patients.split(",")

    if args.part == "pilot":
        scen_ic = ["equi_n10_noise00", "equi_n05_noise05"]
        print("PILOTO: reproducción (equi_n10_noise00, ya medido) + "
              "escenario nuevo (equi_n05_noise05), P000-P001", flush=True)
        run_ic(scen_ic, PILOT_PATIENTS, args.workers, "pilot")
        run_joint(scen_ic, PILOT_PATIENTS, args.workers, "pilot")
        return
    scenarios = (args.scenarios.split(",") if args.scenarios
                 else NEW_E)
    if args.part in ("ic", "all"):
        run_ic(scenarios, patients, args.workers, args.tag)
    if args.part in ("joint", "all"):
        run_joint(scenarios, patients, args.workers, args.tag)


if __name__ == "__main__":
    main()
