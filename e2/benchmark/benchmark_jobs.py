"""Trabajo conjunto (método D) del benchmarking E2.

Un trabajo = un ensemble BINN conjunta, física CORREGIDA (ya en
binn/models/binn_ensemble.py), lambda_phys=1.0, 500 épocas, 5 miembros.
Envuelve failure_experiments.train_ensemble y añade el tiempo por
trabajo (elapsed_s), que train_ensemble no registra.

Se importa failure_experiments aquí (módulo propio, no __main__) para
que el Pool pueda serializar run_joint_job. fe.HERE se redirige a este
directorio para que las salidas queden en benchmark/runs/lam1.0/...,
sin tocar e2/physics_fix/runs/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
FAILURE_DIR = ROOT / "e2" / "failure"
sys.path.insert(0, str(FAILURE_DIR))
import failure_experiments as fe  # noqa: E402

fe.HERE = HERE


def run_joint_job(job):
    """job = (patient, scenario_scenarioform, out_name).

    Devuelve un resumen (el registro completo queda en
    runs/<out_name>/metrics.json).
    """
    patient, scenario, out_name = job
    t0 = time.time()
    try:
        rec = fe.train_ensemble(
            ("LAM_fixed", patient, scenario, 500, 1.0, "center",
             None, None, False, 5, 0, "lam1.0", out_name))
        return {"patient": patient, "scenario": scenario,
                "ok": True, "elapsed_s": time.time() - t0,
                "theta_mean": rec["theta_mean"],
                "rmse_dense": rec.get("rmse_dense_vs_clean"),
                "rmse_traj": rec.get("rmse_traj_vs_clean")}
    except Exception as exc:  # noqa: BLE001
        return {"patient": patient, "scenario": scenario,
                "ok": False, "elapsed_s": time.time() - t0,
                "error": repr(exc)}
