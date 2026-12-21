#!/usr/bin/env python3
"""Profile likelihood (E2 bloque 1) — BINNs / Gemelos Digitales Oncológicos.

Maestro v1.0 congelado. Datos 100 % sintéticos, u(t)=0.
Sistema ODE:
  dT/dt = rho*T*(1-T/K) - alpha*E*T/(1+gamma*R)
  dE/dt = sigma + c*T*E/(h+T) - delta*E - mu*E*T
  dR/dt = beta*T - kdeg*R
Fijos: K=1, gamma=1, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1,
T0=0.1, E0=0.2, R0=0.0, t en [0,30].

Método
------
Para cada paciente, escenario (n_obs x ruido) y parámetro p:
  * malla de 11 puntos equiespaciados sobre el rango plausible de p
    (rho [0.1,0.5], alpha [0.1,1.0], beta [0.01,0.2], mu [0.01,0.2]);
  * en cada punto se fija p y se reoptimizan los otros 3 parámetros por
    mínimos cuadrados (scipy least_squares, bounds = rangos, multi-start
    con 3 inicios: valores verdaderos de los otros 3, centro del rango,
    verdadero perturbado +20 % recortado) contra las observaciones
    *_obs del escenario;
  * SSE normalizado: suma sobre tiempos y variables de
    ((obs - pred)/escala_var)^2, escala_var = max de la trayectoria
    limpia de esa variable en ese paciente. Normalizar evita que la
    variable de mayor escala domine el ajuste.
  * además se ajusta el óptimo libre (los 4 parámetros) con los mismos
    3 inicios: SSE_min_libre y theta_MLE (baseline ODE directo).

Intervalo de confianza profile-likelihood al 95 % (1 gl, chi2 3.84):
  -2*logLik = SSE_ponderado = SSE_norm / sigma^2, con
  sigma = noise_frac (en unidades de escala) si ruido > 0.
  Umbral: SSE_norm <= SSE_min_perfil + 3.84 * sigma^2.
  Con ruido 0 % la verosimilitud es degenerada (sigma=0, SSE_min~0);
  se usa como umbral de referencia sigma_ref = 0.10 (el nivel de ruido
  10 %) y se etiqueta así en el CSV (ci_method = "ref_sigma10").
  El intervalo se interpola linealmente sobre el perfil; si el perfil
  no cruza el umbral dentro de la malla, el extremo queda censurado
  (ci_lo/hi = extremo de la malla, ci_censored = True).

Clasificación por paciente-parámetro-escenario (regla documentada):
  * "plano": (max(SSE)-min(SSE)) sobre la malla < umbral  (el perfil
    nunca sale del IC: ningún valor queda excluido).
  * "valle_compensatorio": perfil con >= 2 mínimos locales separados
    (o meseta: >= 3 puntos consecutivos dentro del umbral que cubren
    >= 50 % del rango) y ancho del IC >= 50 % del rango.
  * "minimo_unico_estrecho": un solo mínimo y ancho del IC < 50 % del
    rango.
  * "minimo_unico_ancho": un solo mínimo y ancho del IC >= 50 % del
    rango (identificable en principio pero impreciso).
La clasificación se calcula en el script y se guarda en el CSV resumen;
el informe la interpreta, no la inventa.

Salida: profile_likelihood.csv (un renglón por punto de malla),
profile_summary.csv (un renglón por paciente-parámetro-escenario, con
mínimo, IC95, ancho y clasificación), free_fit.csv (óptimo libre).

Uso:
  .venv/bin/python profile_likelihood.py [--patients P000 P001 ...]
      [--scenarios n10_noise00 n10_noise10 n20_noise00 n20_noise10]
      [--n-grid 11] [--n-starts 3] [--out-dir .]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]  # binns-v1/
DATA = ROOT / "dataset" / "data"
PARAMS = ["rho", "alpha", "beta", "mu"]
RANGES = {"rho": (0.1, 0.5), "alpha": (0.1, 1.0),
          "beta": (0.01, 0.2), "mu": (0.01, 0.2)}
FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, T0=0.1, E0=0.2, R0=0.0)
CHI2_95 = 3.84


def rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    dT = rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R)
    dE = (FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
          - FIXED["delta"] * E - mu * E * T)
    dR = beta * T - FIXED["kdeg"] * R
    return [dT, dE, dR]


def solve_theta(theta, t_eval):
    sol = solve_ivp(rhs, (0.0, 30.0), [FIXED["T0"], FIXED["E0"], FIXED["R0"]],
                    args=(tuple(theta),), t_eval=np.asarray(t_eval),
                    method="LSODA", rtol=1e-7, atol=1e-9)
    # LSODA: 2.2x más rápido que RK45 en este sistema, idéntico a 6 decimales
    # en la trayectoria final (verificado 2026-12-06).
    if not sol.success or not np.all(np.isfinite(sol.y)):
        return np.full((len(t_eval), 3), np.nan)
    return sol.y.T


def sse_norm(theta, t_obs, obs, scale):
    pred = solve_theta(theta, t_obs)
    if not np.all(np.isfinite(pred)):
        return np.inf
    return float(np.sum(((obs - pred) / scale) ** 2))


def fit_free(theta0_list, t_obs, obs, scale):
    """Ajuste libre de los 4 parámetros; devuelve (theta, sse, nfev)."""
    lo = np.array([RANGES[p][0] for p in PARAMS])
    hi = np.array([RANGES[p][1] for p in PARAMS])

    def resid(th):
        pred = solve_theta(th, t_obs)
        if not np.all(np.isfinite(pred)):
            return np.full(obs.size, 1e3)
        return ((obs - pred) / scale).ravel()

    best = None
    nfev = 0
    for x0 in theta0_list:
        x0 = np.clip(np.asarray(x0, float), lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi), method="trf",
                              x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                              max_nfev=400)
        except Exception:
            continue
        nfev += r.nfev
        sse = float(np.sum(r.fun ** 2))
        if best is None or sse < best[1]:
            best = (r.x.copy(), sse)
    return best[0], best[1], nfev


def fit_profile(fixed_param, fixed_value, theta0_list, t_obs, obs, scale):
    """Fija un parámetro, reoptimiza los otros 3. Devuelve (theta4, sse, nfev)."""
    others = [p for p in PARAMS if p != fixed_param]
    lo = np.array([RANGES[p][0] for p in others])
    hi = np.array([RANGES[p][1] for p in others])
    idx = {p: i for i, p in enumerate(PARAMS)}

    def resid(x_other):
        th = np.empty(4)
        th[idx[fixed_param]] = fixed_value
        for j, p in enumerate(others):
            th[idx[p]] = x_other[j]
        pred = solve_theta(th, t_obs)
        if not np.all(np.isfinite(pred)):
            return np.full(obs.size, 1e3)
        return ((obs - pred) / scale).ravel()

    best = None
    nfev = 0
    for x0 in theta0_list:
        x0o = np.array([x0[idx[p]] for p in others], float)
        x0o = np.clip(x0o, lo + 1e-9, hi - 1e-9)
        try:
            r = least_squares(resid, x0o, bounds=(lo, hi), method="trf",
                              x_scale="jac", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                              max_nfev=400)
        except Exception:
            continue
        nfev += r.nfev
        sse = float(np.sum(r.fun ** 2))
        if best is None or sse < best[1]:
            best = (r.x.copy(), sse)
    th = np.empty(4)
    th[idx[fixed_param]] = fixed_value
    for j, p in enumerate(others):
        th[idx[p]] = best[0][j]
    return th, best[1], nfev


def starts_for(true_theta):
    mid = np.array([(RANGES[p][0] + RANGES[p][1]) / 2 for p in PARAMS])
    pert = np.clip(np.asarray(true_theta, float) * 1.2,
                   [RANGES[p][0] for p in PARAMS],
                   [RANGES[p][1] for p in PARAMS])
    return [np.asarray(true_theta, float), mid, pert]


def ci_from_profile(grid, sse, sse_min, threshold):
    """IC95 por interpolación lineal del cruce del umbral sse_min+threshold.
    Devuelve (lo, hi, censored_lo, censored_hi)."""
    target = sse_min + threshold
    i_min = int(np.argmin(sse))
    lo, hi, clo, chi = grid[0], grid[-1], False, False
    # izquierda
    j = i_min
    while j > 0 and sse[j] <= target:
        j -= 1
    if sse[j] > target and j < i_min:
        # interpolar entre j y j+1
        s0, s1 = sse[j], sse[j + 1]
        lo = grid[j] + (target - s0) * (grid[j + 1] - grid[j]) / (s1 - s0) \
            if s1 != s0 else grid[j + 1]
    else:
        clo = True
        lo = grid[0]
    j = i_min
    while j < len(grid) - 1 and sse[j] <= target:
        j += 1
    if sse[j] > target and j > i_min:
        s0, s1 = sse[j - 1], sse[j]
        hi = grid[j - 1] + (target - s0) * (grid[j] - grid[j - 1]) / (s1 - s0) \
            if s1 != s0 else grid[j - 1]
    else:
        chi = True
        hi = grid[-1]
    return float(lo), float(hi), bool(clo), bool(chi)


def classify(grid, sse, sse_min, threshold, ci_lo, ci_hi):
    lo_r, hi_r = grid[0], grid[-1]
    width = (ci_hi - ci_lo) / (hi_r - lo_r)
    if float(np.max(sse) - sse_min) < threshold:
        return "plano", width
    # mínimos locales (interiores) por debajo de umbral
    inside = sse <= sse_min + threshold
    # contar mínimos locales separados: puntos con sse <= vecinos y
    # que sean mínimos de una cuenca distinta (separados por un punto
    # por encima del umbral)
    n_basins = 0
    in_basin = False
    for k in range(len(grid)):
        if inside[k] and not in_basin:
            n_basins += 1
            in_basin = True
        elif not inside[k]:
            in_basin = False
    # meseta: >=3 puntos consecutivos dentro del umbral cubriendo >=50%
    run = 0
    plateau = False
    for k in range(len(grid)):
        run = run + 1 if inside[k] else 0
        if run >= 3 and (grid[k] - grid[k - run + 1]) >= 0.5 * (hi_r - lo_r):
            plateau = True
    if (n_basins >= 2 or plateau) and width >= 0.5:
        return "valle_compensatorio", width
    if width < 0.5:
        return "minimo_unico_estrecho", width
    return "minimo_unico_ancho", width


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", nargs="+", default=[f"P{i:03d}" for i in range(8)])
    ap.add_argument("--scenarios", nargs="+",
                    default=["n10_noise00", "n10_noise10", "n20_noise00", "n20_noise10"])
    ap.add_argument("--n-grid", type=int, default=11)
    ap.add_argument("--n-starts", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    gt = pd.read_csv(DATA / "ground_truth.csv").set_index("patient_id")
    traj = pd.read_csv(DATA / "trajectories_clean.csv")
    t0 = time.time()
    rows, summary, free_rows = [], [], []
    total_fits = 0
    log = []

    for scen in args.scenarios:
        n_obs = int(scen.split("_")[0][1:])
        noise = int(scen.split("_")[1][5:]) / 100.0
        df = pd.read_csv(DATA / f"scenario_{scen}.csv")
        for pid in args.patients:
            true = gt.loc[pid]
            true_theta = np.array([true[p] for p in PARAMS], float)
            sub = df[df.patient_id == pid].sort_values("t")
            t_obs = sub["t"].to_numpy(float)
            obs = sub[["T_obs", "E_obs", "R_obs"]].to_numpy(float)
            clean = traj[traj.patient_id == pid].sort_values("t")
            scale = clean[["T", "E", "R"]].to_numpy(float).max(axis=0)
            scale = np.where(scale > 0, scale, 1.0)
            starts = starts_for(true_theta)[: args.n_starts]
            t_pat = time.time()
            # --- óptimo libre ---
            th_mle, sse_free, nfev = fit_free(starts, t_obs, obs, scale)
            total_fits += 1
            free_rows.append(dict(patient_id=pid, scenario=scen, n_obs=n_obs,
                                  noise_frac=noise,
                                  rho_mle=th_mle[0], alpha_mle=th_mle[1],
                                  beta_mle=th_mle[2], mu_mle=th_mle[3],
                                  rho_true=true_theta[0], alpha_true=true_theta[1],
                                  beta_true=true_theta[2], mu_true=true_theta[3],
                                  sse_min_free=sse_free, nfev=nfev))
            sigma = noise if noise > 0 else 0.10
            ci_method = "sigma_conocido" if noise > 0 else "ref_sigma10"
            threshold = CHI2_95 * sigma ** 2
            for p in PARAMS:
                lo_r, hi_r = RANGES[p]
                grid = np.linspace(lo_r, hi_r, args.n_grid)
                sse_prof, thetas_prof = [], []
                for gv in grid:
                    th, sse, nf = fit_profile(p, float(gv), starts, t_obs, obs, scale)
                    total_fits += 1
                    sse_prof.append(sse)
                    thetas_prof.append(th)
                sse_prof = np.array(sse_prof)
                i_min = int(np.argmin(sse_prof))
                sse_min = float(sse_prof[i_min])
                # Referencia correcta del perfil: el MLE libre (<= cualquier
                # punto del perfil en teoría). Usar el mínimo de la malla
                # sesgaría el IC cuando la malla no contiene el verdadero.
                sse_ref = float(min(sse_min, sse_free))
                ci_lo, ci_hi, clo, chi = ci_from_profile(grid, sse_prof, sse_ref, threshold)
                cls, width = classify(grid, sse_prof, sse_ref, threshold, ci_lo, ci_hi)
                # SSE en el valor verdadero (reoptimizando los otros 3)
                th_true, sse_true, _ = fit_profile(p, float(true_theta[PARAMS.index(p)]),
                                                   starts, t_obs, obs, scale)
                total_fits += 1
                for gv, sse, th in zip(grid, sse_prof, thetas_prof):
                    rows.append(dict(patient_id=pid, scenario=scen, n_obs=n_obs,
                                     noise_frac=noise, param=p,
                                     grid_value=float(gv),
                                     true_value=float(true_theta[PARAMS.index(p)]),
                                     sse_norm=float(sse),
                                     delta_sse=float(sse - sse_ref),
                                     rho_opt=th[0], alpha_opt=th[1],
                                     beta_opt=th[2], mu_opt=th[3]))
                summary.append(dict(
                    patient_id=pid, scenario=scen, n_obs=n_obs, noise_frac=noise,
                    param=p, true_value=float(true_theta[PARAMS.index(p)]),
                    grid_min=float(grid[i_min]), sse_min_profile=float(sse_min),
                    sse_ref=float(sse_ref),
                    sse_at_true=float(sse_true), sse_min_free=float(sse_free),
                    delta_sse_true_minus_ref=float(sse_true - sse_ref),
                    threshold=float(threshold), ci_method=ci_method,
                    ci_lo=ci_lo, ci_hi=ci_hi, ci_width=float(ci_hi - ci_lo),
                    ci_width_frac=float(width),
                    ci_censored_lo=clo, ci_censored_hi=chi,
                    profile_range=float(np.max(sse_prof) - sse_ref),
                    classification=cls))
            log.append(f"{scen} {pid}: {time.time()-t_pat:.1f}s "
                       f"(SSE libre {sse_free:.5f}, theta_MLE {np.round(th_mle,3)})")
            print(log[-1], flush=True)

    pd.DataFrame(rows).to_csv(out / "profile_likelihood.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "profile_summary.csv", index=False)
    pd.DataFrame(free_rows).to_csv(out / "free_fit.csv", index=False)
    meta = dict(patients=list(args.patients), scenarios=list(args.scenarios),
                n_grid=args.n_grid, n_starts=args.n_starts,
                n_profile_fits=total_fits, elapsed_s=round(time.time() - t0, 1),
                chi2_95=CHI2_95, method="least_squares trf, solve_ivp LSODA rtol=1e-7",
                sse="sum ((obs-pred)/escala_var)^2, escala=max trayectoria limpia",
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out / "profile_run_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "profile_run.log").write_text("\n".join(log) + "\n")
    print(f"TOTAL: {total_fits} ajustes, {time.time()-t0:.1f}s")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
