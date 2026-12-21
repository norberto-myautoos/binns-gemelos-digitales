#!/usr/bin/env python3
"""Correlaciones de los theta inferidos en E1, variante A (E2 bloque 1).

Reutiliza binn/results/e1/e1_per_patient.csv (no reentrena nada).
Escenarios: n20_noise00 y n10_noise00, variante A, 32 pacientes c/u.

Salidas (correlations.csv, formato largo):
  * tipo = "inferido_inferido": Pearson entre theta inferidos (por par).
  * tipo = "error_error": Pearson entre errores (inferido-verdadero).
  * tipo = "inferido_verdadero": Pearson entre inferido y verdadero
    del mismo parámetro (diagonal) y cruzado.
  * tipo = "error_verdadero": Pearson entre error de un parámetro y
    valor verdadero de otro (sesgo dependiente del valor real).
Cada fila: escenario, tipo, param1, param2, r, p, n.
Se reportan también Spearman como robustez en correlations_spearman.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
PARAMS = ["rho", "alpha", "beta", "mu"]
SCEN = ["scenario_n20_noise00", "scenario_n10_noise00"]


def corr_block(df_wide, cols1, cols2, tipo, scen, out):
    for a in cols1:
        for b in cols2:
            if a == b and tipo != "inferido_verdadero":
                continue
            x, y = df_wide[a].to_numpy(float), df_wide[b].to_numpy(float)
            if np.std(x) == 0 or np.std(y) == 0:
                r, p = np.nan, np.nan
            else:
                r, p = pearsonr(x, y)
            rs, ps = (np.nan, np.nan) if (np.std(x) == 0 or np.std(y) == 0) \
                else spearmanr(x, y)
            out.append(dict(scenario=scen, tipo=tipo, param1=a, param2=b,
                            r=float(r), p=float(p), spearman_r=float(rs),
                            spearman_p=float(ps), n=len(df_wide)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    e1 = pd.read_csv(ROOT / "binn" / "results" / "e1" / "e1_per_patient.csv")
    rows = []
    for scen in SCEN:
        sub = e1[(e1.variant == "A") & (e1.scenario == scen)]
        piv_pred = sub.pivot(index="patient", columns="param", values="pred")[PARAMS]
        piv_true = sub.pivot(index="patient", columns="param", values="true")[PARAMS]
        err = piv_pred - piv_true
        pred = piv_pred.rename(columns={p: f"inf_{p}" for p in PARAMS})
        true = piv_true.rename(columns={p: f"true_{p}" for p in PARAMS})
        er = err.rename(columns={p: f"err_{p}" for p in PARAMS})
        corr_block(pred, [f"inf_{p}" for p in PARAMS], [f"inf_{p}" for p in PARAMS],
                   "inferido_inferido", scen, rows)
        corr_block(er, [f"err_{p}" for p in PARAMS], [f"err_{p}" for p in PARAMS],
                   "error_error", scen, rows)
        # inferido vs verdadero (matriz completa 4x4)
        joined = pd.concat([pred, true], axis=1)
        corr_block(joined, [f"inf_{p}" for p in PARAMS], [f"true_{p}" for p in PARAMS],
                   "inferido_verdadero", scen, rows)
        joined2 = pd.concat([er, true], axis=1)
        corr_block(joined2, [f"err_{p}" for p in PARAMS], [f"true_{p}" for p in PARAMS],
                   "error_verdadero", scen, rows)
        # descriptivos del theta inferido vs verdadero
        desc = pd.DataFrame({
            "scenario": scen,
            "param": PARAMS,
            "true_mean": [piv_true[p].mean() for p in PARAMS],
            "true_std": [piv_true[p].std() for p in PARAMS],
            "inf_mean": [piv_pred[p].mean() for p in PARAMS],
            "inf_std": [piv_pred[p].std() for p in PARAMS],
            "err_mean": [err[p].mean() for p in PARAMS],
            "err_std": [err[p].std() for p in PARAMS],
            "n": 32})
        desc.to_csv(args.out_dir / f"e1_theta_descriptives_{scen}.csv", index=False)
    pd.DataFrame(rows).to_csv(args.out_dir / "correlations.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print("filas:", len(rows))


if __name__ == "__main__":
    main()
