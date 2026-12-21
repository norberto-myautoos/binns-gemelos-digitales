#!/usr/bin/env python3
"""Verificación previa de E3: el RHS numpy con u(t) reproduce trajectories_clean.csv con u=0."""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1, kdrug=0.5)
Y0 = np.array([0.1, 0.2, 0.0])

def rhs(t, y, theta, ufun):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho*T*(1-T/FIXED["K"]) - alpha*E*T/(1+FIXED["gamma"]*R)
    dE = FIXED["sigma"] + FIXED["c"]*T*E/(FIXED["h"]+T) - FIXED["delta"]*E - mu*E*T
    dR = beta*T - FIXED["kdeg"]*R - FIXED["kdrug"]*ufun(t)*R
    return [dT, dE, dR]

def simulate(theta, ufun, t_eval):
    sol = solve_ivp(rhs, (0.0, 30.0), Y0, args=(theta, ufun), t_eval=t_eval,
                    method="RK45", rtol=1e-9, atol=1e-12)
    assert sol.success
    return sol.y.T  # (n_t, 3)

gt = pd.read_csv("../dataset/data/ground_truth.csv")
clean = pd.read_csv("../dataset/data/trajectories_clean.csv")
t_dense = np.linspace(0, 30, 301)
# 1) u=0 + theta verdadero reproduce trajectories_clean.csv (P000, P015, P031)
for pid in ["P000", "P015", "P031"]:
    row = gt[gt.patient_id == pid].iloc[0]
    theta = [row.rho, row.alpha, row.beta, row.mu]
    sim = simulate(theta, lambda t: 0.0, t_dense)
    ref = clean[clean.patient_id == pid][["T", "E", "R"]].to_numpy()
    assert ref.shape == sim.shape, (ref.shape, sim.shape)
    print(pid, "max|diff| u=0 vs clean:", np.max(np.abs(sim - ref)))
# 2) el tratamiento hace algo: P000, theta verdadero, u=1 desde t=10 vs u=0
row = gt[gt.patient_id == "P000"].iloc[0]
theta = [row.rho, row.alpha, row.beta, row.mu]
base = simulate(theta, lambda t: 0.0, t_dense)
for name, uf in [("u05", lambda t: 0.5 if t >= 10 else 0.0),
                 ("u10", lambda t: 1.0 if t >= 10 else 0.0),
                 ("pulse", lambda t: 1.0 if 10 <= t < 20 else 0.0)]:
    s = simulate(theta, uf, t_dense)
    print("P000", name, "T_final base %.4f trat %.4f dT %.4f | T_max base %.4f trat %.4f dT %.4f | R_final base %.4f trat %.4f"
          % (base[-1,0], s[-1,0], base[-1,0]-s[-1,0], base[:,0].max(), s[:,0].max(),
             base[:,0].max()-s[:,0].max(), base[-1,2], s[-1,2]))
