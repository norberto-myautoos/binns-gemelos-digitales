#!/usr/bin/env python3
"""Verificación del piloto del benchmarking E2.

Compara los trabajos de REPRODUCCIÓN del piloto (escenario ya medido
equi_n10_noise00 / scenario_n10_noise00, P000-P001) contra los
resultados originales, que deben reproducirse (mismo código, mismos
seeds, torch a 1 hilo). Umbral: diferencia máxima < 1e-6 (idealmente 0
exacto; se reporta el valor real). También muestra los valores del
escenario NUEVO (equi_n05_noise05) como cordura (finitos, en bounds).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
THETA = ["rho", "alpha", "beta", "mu"]


def load(p):
    return json.loads(Path(p).read_text())


def main():
    print("=== Reproducción IC two-stage (brazo E, equi_n10_noise00) ===")
    for pat in ["P000", "P001"]:
        old = load(ROOT / "e2/ic_construction/runs/E/equi_n10_noise00"
                   / pat / "stage2.json")
        new = load(HERE / "runs/E/equi_n10_noise00" / pat / "stage2.json")
        for key in ["fit_free", "fit_mu_fixed"]:
            d = max(abs(old[key]["theta_hat"][p] - new[key]["theta_hat"][p])
                    for p in THETA)
            print(f"  {pat} {key}: max|Δtheta| = {d:.3e} "
                  f"(old={ {k: round(v, 4) for k, v in old[key]['theta_hat'].items()} } "
                  f"new={ {k: round(v, 4) for k, v in new[key]['theta_hat'].items()} })")
        d = abs(old["rmse_dense_stage1_net"] - new["rmse_dense_stage1_net"])
        print(f"  {pat} rmse_dense_stage1_net: |Δ| = {d:.3e} "
              f"(old={old['rmse_dense_stage1_net']:.6f} "
              f"new={new['rmse_dense_stage1_net']:.6f})")

    print("=== Reproducción conjunta lambda=1 (scenario_n10_noise00) ===")
    for pat in ["P000", "P001"]:
        old = load(ROOT / "e2/physics_fix/runs/lam1.0/scenario_n10_noise00"
                   / pat / "metrics.json")
        new = load(HERE / "runs/lam1.0/scenario_n10_noise00"
                   / pat / "metrics.json")
        d = max(abs(old["theta_mean"][p] - new["theta_mean"][p]) for p in THETA)
        print(f"  {pat} theta_mean: max|Δtheta| = {d:.3e} "
              f"(old={ {k: round(v, 4) for k, v in old['theta_mean'].items()} } "
              f"new={ {k: round(v, 4) for k, v in new['theta_mean'].items()} })")
        d = abs(old["rmse_dense_vs_clean"] - new["rmse_dense_vs_clean"])
        print(f"  {pat} rmse_dense: |Δ| = {d:.3e} "
              f"(old={old['rmse_dense_vs_clean']:.6f} "
              f"new={new['rmse_dense_vs_clean']:.6f})")

    print("=== Escenario nuevo equi_n05_noise05 (cordura) ===")
    for pat in ["P000", "P001"]:
        s2 = load(HERE / "runs/E/equi_n05_noise05" / pat / "stage2.json")
        m = load(HERE / "runs/lam1.0/scenario_n05_noise05"
                 / pat / "metrics.json")
        print(f"  {pat} E free={ {k: round(v, 3) for k, v in s2['fit_free']['theta_hat'].items()} } "
              f"mufix={ {k: round(v, 3) for k, v in s2['fit_mu_fixed']['theta_hat'].items()} } "
              f"rmse_dense_net={s2['rmse_dense_stage1_net']:.4f}")
        print(f"  {pat} D theta={ {k: round(v, 3) for k, v in m['theta_mean'].items()} } "
              f"rmse_dense={m['rmse_dense_vs_clean']:.4f} "
              f"finite={bool(np.all(np.isfinite(list(m['theta_mean'].values()))))}")


if __name__ == "__main__":
    main()
