#!/usr/bin/env python3
"""Diagnósticos extra para TWO_STAGE.md: fallos, mu en bounds, RMSE
denso por variable de la red de etapa 1, correlación entre error de
interpolación y error de theta, y exactitud del control true_dense."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
rows = []
for s2 in sorted((HERE / "runs").rglob("stage2.json")):
    d = json.loads(s2.read_text())
    pred = pd.read_csv(s2.parent / "predictions.csv")
    traj = pd.read_csv(ROOT / "dataset" / "data" / "trajectories_clean.csv")
    sub = traj[traj["patient_id"] == s2.parent.name].sort_values("t")
    clean = np.stack([np.interp(pred["t"], sub["t"], sub[c])
                      for c in ["T", "E", "R"]], axis=1)
    net = pred[["T_mean", "E_mean", "R_mean"]].to_numpy()
    r = np.sqrt(np.mean((net - clean) ** 2, axis=0))
    f = d["fit_free"]
    rows.append(dict(
        scenario=s2.parent.parent.name, patient=s2.parent.name,
        rmse_net=d["rmse_dense_stage1_net"],
        rmse_net_T=r[0], rmse_net_E=r[1], rmse_net_R=r[2],
        rmse_fit=d["rmse_dense_fit_free"],
        err_rho=abs(f["theta_hat"]["rho"] - d["theta_true"]["rho"]),
        err_alpha=abs(f["theta_hat"]["alpha"] - d["theta_true"]["alpha"]),
        err_beta=abs(f["theta_hat"]["beta"] - d["theta_true"]["beta"]),
        err_mu=abs(f["theta_hat"]["mu"] - d["theta_true"]["mu"]),
        mu_hat=f["theta_hat"]["mu"], mu_true=d["theta_true"]["mu"],
        ok_free=f.get("success"),
        ok_mufix=d["fit_mu_fixed"].get("success"),
        ok_ctrl=d["control_true_dense"].get("success"),
        rmse_true_ctrl=d["rmse_dense_fit_true_dense"]))
df = pd.DataFrame(rows)
print("filas:", len(df), "fallos free/mufix/ctrl:",
      int((~df.ok_free).sum()), int((~df.ok_mufix).sum()),
      int((~df.ok_ctrl).sum()))
at_bound = (df.mu_hat <= 0.0015) | (df.mu_hat >= 0.499)
print("mu_hat en bounds:", int(at_bound.sum()), "de", len(df))
print(df.assign(at_bound=at_bound).groupby("scenario")["at_bound"]
      .sum().to_string())
print("\nRMSE denso neto por variable (media por escenario):")
print(df.groupby("scenario")[["rmse_net_T", "rmse_net_E", "rmse_net_R"]]
      .mean().round(4).to_string())
print("\nMediana RMSE denso neto por escenario:")
print(df.groupby("scenario")["rmse_net"].median().round(4).to_string())
print("\nCorrelación rmse_net vs error |theta|, por escenario:")
for s, g in df.groupby("scenario"):
    print(s, {p: round(float(np.corrcoef(g.rmse_net, g[f"err_{p}"])[0, 1]), 2)
              for p in ["rho", "alpha", "beta", "mu"]})
mx = {}
for s2 in sorted((HERE / "runs").rglob("stage2.json")):
    d = json.loads(s2.read_text())
    f = d["control_true_dense"]["theta_hat"]
    for p in ["rho", "alpha", "beta", "mu"]:
        mx[p] = max(mx.get(p, 0), abs(f[p] - d["theta_true"][p]))
print("\nControl true_dense: max |theta_hat - true|:",
      {k: round(v, 8) for k, v in mx.items()})
print("\nMAE theta twostage_free por escenario:")
print(df.groupby("scenario")[["err_rho", "err_alpha", "err_beta", "err_mu"]]
      .mean().round(4).to_string())
df.to_csv(HERE / "twostage_diagnostics.csv", index=False)
print("\nGuardado: twostage_diagnostics.csv")
