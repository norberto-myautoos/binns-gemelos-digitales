#!/usr/bin/env python3
"""Distribución del efecto verdadero del tratamiento en los 32 pacientes (theta verdadero)."""
import numpy as np
import pandas as pd
from verify_ode_e3 import simulate

gt = pd.read_csv("../dataset/data/ground_truth.csv")
t_dense = np.linspace(0, 30, 301)
interv = {
    "u05_t10": lambda t: 0.5 if t >= 10 else 0.0,
    "u10_t10": lambda t: 1.0 if t >= 10 else 0.0,
    "pulse_t10_20": lambda t: 1.0 if 10 <= t < 20 else 0.0,
    "u10_t05": lambda t: 1.0 if t >= 5 else 0.0,
    "u10_t00": lambda t: 1.0,
}
rows = []
for _, r in gt.iterrows():
    theta = [r.rho, r.alpha, r.beta, r.mu]
    base = simulate(theta, lambda t: 0.0, t_dense)
    tmax_idx = int(np.argmax(base[:, 0]))
    rec = {"patient": r.patient_id, "T_final_base": base[-1, 0], "T_max_base": base[:, 0].max(),
           "t_Tmax": t_dense[tmax_idx], "R_final_base": base[-1, 2]}
    for name, uf in interv.items():
        s = simulate(theta, uf, t_dense)
        rec[f"dTfin_{name}"] = base[-1, 0] - s[-1, 0]
        rec[f"dTmax_{name}"] = base[:, 0].max() - s[:, 0].max()
        rec[f"Rfin_{name}"] = s[-1, 2]
    rows.append(rec)
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.describe().T[["mean", "std", "min", "50%", "max"]])
print("\nPacientes con T_max_base después de t=10:", (df.t_Tmax > 10).sum(), "de 32")
print("Pacientes con T_final_base > 0.05:", (df.T_final_base > 0.05).sum())
print("\nMediana |dT_final| por intervención:")
for c in df.columns:
    if c.startswith("dTfin"):
        print(f"  {c}: mediana {df[c].median():.4f}, media {df[c].mean():.4f}, máx {df[c].max():.4f}, fracción |dT|>0.01: {(df[c].abs()>0.01).mean():.2f}")
print("\nMediana |dT_max| por intervención:")
for c in df.columns:
    if c.startswith("dTmax"):
        print(f"  {c}: mediana {df[c].median():.4f}, media {df[c].mean():.4f}, máx {df[c].max():.4f}, fracción |dT|>0.01: {(df[c].abs()>0.01).mean():.2f}")
df.to_csv("true_effect_check.csv", index=False)
