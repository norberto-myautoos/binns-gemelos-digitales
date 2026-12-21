#!/usr/bin/env python3
"""Hessiano Gauss-Newton del SSE ODE en log-theta (H1, versión estable).

El Hessiano por diferencias finitas del SSE es ruidoso porque SSE(true)=0
a ruido 0% y la curvatura en mu es ~1e-4. Aquí se usa J^T J, con J =
d(trayectoria)/d(log theta) por diferencias centrales (h=0.1 en log),
en los puntos observados n10 ruido 0%. Autovalores de 2*J^T J.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "e2/failure")
from failure_experiments import ode_solve, load_gt, PATIENTS
import train as _t  # noqa
sys.path.insert(0, "binn")
import train as train_mod

DATA = Path(__file__).resolve().parent.parent.parent / "dataset" / "data"
rows = []
for patient in PATIENTS:
    t_obs, y_obs, _ = train_mod.load_scenario(DATA, "scenario_n10_noise00.csv", patient)
    th = load_gt(patient)
    x0 = np.log([th[k] for k in ["rho", "alpha", "beta", "mu"]])
    h = 0.1
    # Jacobiano: columnas = d pred / d log theta, pred aplanada (30,)
    Jcols = []
    for i in range(4):
        ei = np.zeros(4); ei[i] = h
        fp = ode_solve(np.exp(x0 + ei), t_obs).ravel()
        fm = ode_solve(np.exp(x0 - ei), t_obs).ravel()
        Jcols.append((fp - fm) / (2 * h))
    J = np.column_stack(Jcols)  # (30, 4)
    H = 2 * (J.T @ J)
    w, V = np.linalg.eigh(H)
    # sensibilidad por parámetro: norma de columna de J
    colnorm = np.linalg.norm(J, axis=0)
    rows.append(dict(patient=patient, eig_min=float(w[0]), eig_2=float(w[1]),
                     eig_3=float(w[2]), eig_max=float(w[3]),
                     cond=float(w[3] / max(w[0], 1e-12)),
                     eigvec_min_rho=float(V[0, 0]), eigvec_min_alpha=float(V[1, 0]),
                     eigvec_min_beta=float(V[2, 0]), eigvec_min_mu=float(V[3, 0]),
                     eigvec_2_rho=float(V[0, 1]), eigvec_2_alpha=float(V[1, 1]),
                     eigvec_2_beta=float(V[2, 1]), eigvec_2_mu=float(V[3, 1]),
                     sens_rho=float(colnorm[0]), sens_alpha=float(colnorm[1]),
                     sens_beta=float(colnorm[2]), sens_mu=float(colnorm[3]),
                     sse_at_true=0.0))
df = pd.DataFrame(rows)
df.to_csv(Path(__file__).resolve().parent / "h1_hessian_gn.csv", index=False)
print(df.round(3).to_string())
print("\nmedian eig:", df[["eig_min","eig_2","eig_3","eig_max","cond"]].median().round(3).to_dict())
print("median sens:", df[["sens_rho","sens_alpha","sens_beta","sens_mu"]].median().round(3).to_dict())
print("median |eigvec_min|:", df[["eigvec_min_rho","eigvec_min_alpha","eigvec_min_beta","eigvec_min_mu"]].abs().median().round(3).to_dict())
