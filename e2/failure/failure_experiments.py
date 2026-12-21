#!/usr/bin/env python3
"""Why BINN fails — experimentos de diagnóstico (E2, antes del benchmarking).

Hipótesis (ver WHY_BINN_FAILS.md):
 H1 paisaje/cresta: la pérdida ODE es casi plana a lo largo de la cresta
    rho-alpha-beta que se ve en E1.
 H2 peso de la pérdida física: lambda_phys en {0, 0.1, 1, 10, 100}.
 H3 inicialización/gradientes: theta se queda cerca de su inicio porque
    su gradiente es pequeño frente al de la red; control con theta_init
    = theta verdadero.
 H4 acoplamiento red-theta: con theta fijado (verdadero vs inferido vs
    centro), ¿puede la red compensar un theta equivocado?
 H5 mu fijado: inferir solo rho/alpha/beta con mu = verdadero, ¿mejora
    R2 de los otros tres?

Piloto: P000-P007, escenarios n10/n20 ruido 0%/10%, 500 épocas,
5 miembros por ensemble salvo indicación. Sin datos reales.
Sin cambios al default de train.py: este script replica su bucle de
entrenamiento exactamente (misma pérdida, mismo Adam, mismos
collocation points) y solo añade las opciones que train.py no tiene
(congelar theta, registrar gradientes, theta_init arbitrario).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.integrate import solve_ivp

HERE = Path(__file__).parent
ROOT = HERE.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
DATA = ROOT / "dataset" / "data"
import sys
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(BINN_DIR / "models"))
from models.binn_ensemble import BINN, T_MAX, THETA_NAMES, THETA_INIT  # noqa: E402
import train as train_mod  # noqa: E402  (evaluate_ensemble, load_scenario, ...)

Y0 = np.array([0.1, 0.2, 0.0], dtype=np.float32)
FIXED = dict(K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1,
             kdeg=0.1, kdrug=0.5, T0=0.1, E0=0.2, R0=0.0)
PATIENTS = [f"P{i:03d}" for i in range(8)]  # P000-P007


# ---------------------------------------------------------------- ODE puro
def ode_rhs(t, y, theta):
    T, E, R = y
    rho, alpha, beta, mu = theta
    return [rho * T * (1 - T / FIXED["K"]) - alpha * E * T / (1 + FIXED["gamma"] * R),
            FIXED["sigma"] + FIXED["c"] * T * E / (FIXED["h"] + T)
            - FIXED["delta"] * E - mu * E * T,
            beta * T - FIXED["kdeg"] * R]


def ode_solve(theta, t_eval):
    sol = solve_ivp(ode_rhs, (0.0, 30.0), [FIXED["T0"], FIXED["E0"], FIXED["R0"]],
                    args=(theta,), t_eval=np.asarray(t_eval, float),
                    method="RK45", rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def load_gt(patient):
    gt = pd.read_csv(DATA / "ground_truth.csv")
    row = gt[gt["patient_id"] == patient].iloc[0]
    return {k: float(row[k]) for k in THETA_NAMES}


def load_e1_inferred(patient, scenario="scenario_n10_noise00", variant="A"):
    df = pd.read_csv(ROOT / "binn" / "results" / "e1" / "e1_per_patient.csv")
    sub = df[(df.scenario == scenario) & (df.variant == variant)
             & (df.patient == patient)]
    return {r.param: float(r.pred) for r in sub.itertuples()}


# ---------------------------------------------------------------- H1 paisaje
def h1_landscape():
    """SSE ODE a lo largo de la cresta verdadero->inferido, y Hessiano
    en log-theta en el theta verdadero (ruido 0%)."""
    rows = []
    for patient in PATIENTS:
        for scenario in ["scenario_n10_noise00", "scenario_n10_noise10"]:
            t_obs, y_obs, y_clean = train_mod.load_scenario(DATA, scenario + ".csv", patient)
            dense_t, dense_y = train_mod.load_dense_clean(DATA, patient)
            t_grid = np.linspace(0, 30, 61)
            clean_grid = np.stack([np.interp(t_grid, dense_t, dense_y[:, j])
                                   for j in range(3)], axis=1)
            th_true = load_gt(patient)
            th_inf = load_e1_inferred(patient, scenario)
            tv = np.array([th_true[k] for k in THETA_NAMES])
            iv = np.array([th_inf[k] for k in THETA_NAMES])
            # puntos a lo largo de la recta verdadero -> inferido
            for s in [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
                th = tv + s * (iv - tv)
                pred_obs = ode_solve(th, t_obs)
                pred_grid = ode_solve(th, t_grid)
                sse = float(np.sum((pred_obs - y_obs) ** 2))
                rmse_dense = float(np.sqrt(np.mean((pred_grid - clean_grid) ** 2)))
                rows.append(dict(block="H1", patient=patient, scenario=scenario,
                                 kind="line_true_to_inf", s=s,
                                 rho=th[0], alpha=th[1], beta=th[2], mu=th[3],
                                 sse_obs=sse, rmse_dense=rmse_dense,
                                 n_obs=len(t_obs)))
            # puntos a lo largo de la cresta 1D (PC1 de theta inferido E1,
            # dirección rho+ / alpha- / beta+): se construye por paciente
            # desde el theta inferido, pasos en unidades de su desviación
            # entre pacientes (rho 0.025, alpha 0.025, beta 0.010, mu 0.001
            # en n10_noise00; dirección normalizada abajo).
            crest = np.array([1.0, -1.0, 0.4, -0.04])  # signo PC1 E1
            crest = crest / np.linalg.norm(crest)
            # escala: 1 paso = 0.05 en rho (2 std entre pacientes)
            for k in [-2, -1, 0, 1, 2]:
                th = iv + k * 0.05 * crest * np.array([1.0, 1.0, 0.4, 0.4])
                # la escala por parámetro es aproximada; se guarda theta
                pred_obs = ode_solve(th, t_obs)
                pred_grid = ode_solve(th, t_grid)
                rows.append(dict(block="H1", patient=patient, scenario=scenario,
                                 kind="crest_from_inf", s=k,
                                 rho=th[0], alpha=th[1], beta=th[2], mu=th[3],
                                 sse_obs=float(np.sum((pred_obs - y_obs) ** 2)),
                                 rmse_dense=float(np.sqrt(np.mean((pred_grid - clean_grid) ** 2))),
                                 n_obs=len(t_obs)))
    # Hessiano en log-theta, SSE_obs ruido 0%, n10, en theta verdadero
    hess_rows = []
    for patient in PATIENTS:
        scenario = "scenario_n10_noise00"
        t_obs, y_obs, _ = train_mod.load_scenario(DATA, scenario + ".csv", patient)
        th_true = load_gt(patient)
        x0 = np.log([th_true[k] for k in THETA_NAMES])

        def sse_log(x):
            th = np.exp(x)
            pred = ode_solve(th, t_obs)
            return float(np.sum((pred - y_obs) ** 2))

        h = 0.05
        f0 = sse_log(x0)
        n = 4
        H = np.zeros((n, n))
        for i in range(n):
            ei = np.zeros(n); ei[i] = h
            fp = sse_log(x0 + ei); fm = sse_log(x0 - ei)
            H[i, i] = (fp - 2 * f0 + fm) / h ** 2
            for j in range(i + 1, n):
                ej = np.zeros(n); ej[j] = h
                fpp = sse_log(x0 + ei + ej); fpm = sse_log(x0 + ei - ej)
                fmp = sse_log(x0 - ei + ej); fmm = sse_log(x0 - ei - ej)
                H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h ** 2)
        eig = np.linalg.eigvalsh(H)
        # vector propio del menor autovalor
        w, V = np.linalg.eigh(H)
        hess_rows.append(dict(block="H1", patient=patient, scenario=scenario,
                              kind="hessian_logtheta", sse_at_true=f0,
                              eig_min=float(w[0]), eig_2=float(w[1]),
                              eig_3=float(w[2]), eig_max=float(w[3]),
                              cond=float(w[3] / max(w[0], 1e-12)),
                              eigvec_min_rho=float(V[0, 0]),
                              eigvec_min_alpha=float(V[1, 0]),
                              eigvec_min_beta=float(V[2, 0]),
                              eigvec_min_mu=float(V[3, 0]),
                              eigvec_max_rho=float(V[0, 3]),
                              eigvec_max_alpha=float(V[1, 3]),
                              eigvec_max_beta=float(V[2, 3]),
                              eigvec_max_mu=float(V[3, 3])))
    out = HERE / "h1_landscape.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(hess_rows).to_csv(HERE / "h1_hessian.csv", index=False)
    print(f"H1: {len(rows)} puntos de paisaje, {len(hess_rows)} hessianos -> {out}")
    return rows, hess_rows


# ------------------------------------------------------- entrenamiento genérico
def train_ensemble(job):
    """Un ensemble (5 miembros salvo indicación) con las opciones del job.
    Replica train.train_member exactamente, con congelación de theta y
    registro de gradientes opcionales."""
    torch.set_num_threads(1)
    (exp, patient, scenario, epochs, lambda_phys, theta_init_mode,
     theta_init, freeze, record_grads, n_members, base_seed,
     variant, out_name) = job
    t_obs, y_obs, y_clean = train_mod.load_scenario(DATA, scenario + ".csv", patient)
    gt = load_gt(patient)
    dense_t, dense_y = train_mod.load_dense_clean(DATA, patient)
    # theta_init por miembro
    if theta_init_mode == "true":
        inits = [dict(gt) for _ in range(n_members)]
    elif theta_init_mode == "inferred":
        inf = load_e1_inferred(patient, scenario)
        inits = [dict(inf) for _ in range(n_members)]
    elif theta_init_mode == "sampled":
        from models.binn_ensemble import sample_theta_init
        _rng = np.random.default_rng(42)
        inits = [sample_theta_init(_rng) for _ in range(n_members)]
    elif theta_init is not None:
        inits = [dict(theta_init) for _ in range(n_members)]
    else:
        inits = [None] * n_members

    members, logs, grad_rows = [], [], []
    for i in range(n_members):
        torch.manual_seed(base_seed + i)
        model = BINN(hidden=64, seed=base_seed + i, theta_init=inits[i])
        theta_init_vals = model.theta_values()
        # optimizador: si freeze=all, solo la red; si no, red + raw_theta
        if freeze == "all":
            params = [{"params": model.net.parameters(), "lr": 1e-3}]
        else:
            params = [{"params": model.net.parameters(), "lr": 1e-3},
                      {"params": [model.raw_theta], "lr": 1e-3}]
        opt = torch.optim.Adam(params)
        t_t = torch.tensor(t_obs, dtype=torch.float32).reshape(-1, 1)
        y_t = torch.tensor(y_obs, dtype=torch.float32)
        t_colloc = torch.linspace(0.0, T_MAX, 100)
        rec_epochs = {1, 2, 5, 10, 25, 50, 100, 200, 350, 500} if record_grads else set()
        for epoch in range(1, epochs + 1):
            opt.zero_grad()
            y_pred = model(t_t / T_MAX)
            loss_data = torch.mean((y_pred - y_t) ** 2)
            resid, _ = model.physics_residual(t_colloc)
            loss_phys = torch.mean(resid ** 2)
            loss = loss_data + lambda_phys * loss_phys
            loss.backward()
            if record_grads and epoch in rec_epochs:
                # gradiente de theta en escala cruda y en escala theta
                g_raw = model.raw_theta.grad
                sig = torch.sigmoid(model.raw_theta).detach()
                g_theta = g_raw * sig if g_raw is not None else torch.zeros(4)
                g_net = torch.cat([p.grad.flatten() for p in model.net.parameters()
                                   if p.grad is not None])
                grad_rows.append(dict(exp=exp, patient=patient, scenario=scenario,
                                      member=i, epoch=epoch,
                                      grad_theta_raw_l2=float(torch.norm(g_raw)) if g_raw is not None else 0.0,
                                      grad_theta_l2=float(torch.norm(g_theta)),
                                      grad_theta_per_param=[float(v) for v in g_theta],
                                      grad_net_l2=float(torch.norm(g_net)),
                                      grad_net_rms=float(torch.sqrt(torch.mean(g_net ** 2))),
                                      loss=float(loss.detach()),
                                      loss_data=float(loss_data.detach()),
                                      loss_phys=float(loss_phys.detach()),
                                      theta={k: float(v) for k, v in model.theta_values().items()}))
            # congelar: anular gradiente de raw_theta (todo o solo mu)
            if freeze == "all":
                pass  # raw_theta no está en el optimizador
            elif freeze == ["mu"] and model.raw_theta.grad is not None:
                model.raw_theta.grad[3] = 0.0
            elif isinstance(freeze, list) and model.raw_theta.grad is not None:
                for idx in freeze:
                    model.raw_theta.grad[idx] = 0.0
            opt.step()
        members.append(model)
        logs.append({"loss": float(loss.detach()),
                     "loss_data": float(loss_data.detach()),
                     "loss_phys": float(loss_phys.detach())})
    # evaluación idéntica a train.py
    metrics, pred_df = train_mod.evaluate_ensemble(
        members, t_obs, y_obs, y_clean, gt, dense_t, dense_y)
    theta_rows = [m.theta_values() for m in members]
    out_dir = HERE / "runs" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(theta_rows).to_csv(out_dir / "theta_inferred.csv", index=False)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    rec = dict(exp=exp, patient=patient, scenario=scenario, epochs=epochs,
               lambda_phys=lambda_phys, theta_init_mode=theta_init_mode,
               freeze=str(freeze), variant=variant, n_members=n_members,
               theta_init_per_member=inits, theta_mean=metrics["theta_mean"],
               theta_std=metrics["theta_std"], theta_true=gt,
               rmse_traj_vs_clean=metrics["rmse_traj_vs_clean"],
               rmse_dense_vs_clean=metrics.get("rmse_dense_vs_clean"),
               picp_dense_T=metrics.get("picp_dense_T"),
               picp_dense_E=metrics.get("picp_dense_E"),
               picp_dense_R=metrics.get("picp_dense_R"),
               mpiw_dense_T=metrics.get("mpiw_dense_T"),
               mpiw_dense_E=metrics.get("mpiw_dense_E"),
               mpiw_dense_R=metrics.get("mpiw_dense_R"),
               train_logs=logs)
    (out_dir / "metrics.json").write_text(json.dumps(rec, indent=2, default=str))
    if grad_rows:
        pd.DataFrame(grad_rows).to_csv(out_dir / "gradients.csv", index=False)
    print(f"  {exp} {patient} {scenario} lam={lambda_phys} "
          f"theta={ {k: round(v,3) for k,v in metrics['theta_mean'].items()} } "
          f"rmse_dense={metrics.get('rmse_dense_vs_clean')}")
    return rec


def r2_nmae(true_vals, pred_vals):
    true_vals = np.asarray(true_vals, float); pred_vals = np.asarray(pred_vals, float)
    ss_res = float(np.sum((true_vals - pred_vals) ** 2))
    ss_tot = float(np.sum((true_vals - true_vals.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    rng = true_vals.max() - true_vals.min()
    nmae = float(np.mean(np.abs(true_vals - pred_vals)) / rng) if rng else 0.0
    return r2, nmae, float(np.mean(np.abs(true_vals - pred_vals)))


def aggregate(records, tag):
    """Agrega R2/NMAE/MAE por parámetro sobre los pacientes de `records`."""
    rows = []
    for param in THETA_NAMES:
        tv = [r["theta_true"][param] for r in records]
        pv = [r["theta_mean"][param] for r in records]
        r2, nmae, mae = r2_nmae(tv, pv)
        rows.append(dict(exp=tag, param=param, r2=r2, nmae=nmae, mae=mae,
                         true_mean=float(np.mean(tv)), pred_mean=float(np.mean(pv)),
                         true_std=float(np.std(tv)), pred_std=float(np.std(pv)),
                         n=len(records)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-h1", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_h1:
        h1_landscape()

    jobs = []  # (exp, patient, scenario, epochs, lambda, init_mode, init_dict, freeze, rec_grads, members, seed, variant, out_name)
    # H2: lambda_phys sweep, A, P000-P007, n10 noise0/10
    for lam in [0.0, 0.1, 1.0, 10.0, 100.0]:
        for sc in ["scenario_n10_noise00", "scenario_n10_noise10"]:
            for p in PATIENTS:
                jobs.append(("H2_lambda", p, sc, 500, lam, "center", None, None,
                             False, 5, 0, f"lam{lam}", f"H2/lam{lam}/{sc}/{p}"))
    # H3a: gradientes, 1 miembro, P000-P002, lambda 1 y 10
    for lam in [1.0, 10.0]:
        for p in ["P000", "P001", "P002"]:
            jobs.append(("H3_grad", p, "scenario_n10_noise00", 500, lam, "center", None,
                         None, True, 1, 0, f"grad_lam{lam}", f"H3/grad_lam{lam}/{p}"))
    # H3b: control theta_init = verdadero, ensembles, P000-P007, n10 noise00
    for p in PATIENTS:
        jobs.append(("H3_trueinit", p, "scenario_n10_noise00", 500, 1.0, "true", None,
                     None, False, 5, 0, "trueinit", f"H3/trueinit/{p}"))
    # H3c: control theta_init = inferido E1, P000-P003
    for p in PATIENTS[:4]:
        jobs.append(("H3_infinit", p, "scenario_n10_noise00", 500, 1.0, "inferred", None,
                     None, False, 5, 0, "infinit", f"H3/infinit/{p}"))
    # H4: theta congelado, 1 miembro, P000-P007 n10 noise00; P000-P003 n10 noise10
    for setting, mode, init in [("true", "true", None), ("inferred", "inferred", None),
                                ("center", "center", None)]:
        for p in PATIENTS:
            jobs.append(("H4_frozen", p, "scenario_n10_noise00", 500, 1.0, mode, init,
                         "all", False, 1, 0, f"frozen_{setting}", f"H4/frozen_{setting}/n10_noise00/{p}"))
        for p in PATIENTS[:4]:
            jobs.append(("H4_frozen", p, "scenario_n10_noise10", 500, 1.0, mode, init,
                         "all", False, 1, 0, f"frozen_{setting}", f"H4/frozen_{setting}/n10_noise10/{p}"))
    # H5: mu fijado en verdadero, resto libre, ensembles, P000-P007
    # Se implementa con theta_init_mode="mu_true": inits con mu=true, resto centro.
    # (train_ensemble lo resuelve abajo mediante theta_init dict por paciente)
    h5_jobs = []
    for sc in ["scenario_n10_noise00", "scenario_n10_noise10", "scenario_n20_noise00"]:
        for p in PATIENTS:
            gt = load_gt(p)
            init = dict(THETA_INIT); init["mu"] = gt["mu"]
            h5_jobs.append(("H5_mu_fixed", p, sc, 500, 1.0, "custom", init,
                            ["mu"], False, 5, 0, "mu_fixed", f"H5/mu_fixed/{sc}/{p}"))
    jobs.extend(h5_jobs)

    # train_ensemble no conoce "custom": lo resolvemos pasando theta_init dict
    # y theta_init_mode="custom" -> inits = [dict(theta_init)]...
    # (parche: en train_ensemble, theta_init_mode "custom" cae en `elif theta_init is not None`)
    print(f"Total jobs: {len(jobs)}  (H2 80, H3 18, H4 33, H5 24)")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(train_ensemble, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                print("FALLO", futs[fut], repr(exc))
    elapsed = time.time() - t0
    # guardar resumen crudo
    flat = []
    for r in results:
        for param in THETA_NAMES:
            flat.append(dict(exp=r["exp"], patient=r["patient"], scenario=r["scenario"],
                             lambda_phys=r["lambda_phys"], variant=r["variant"],
                             param=param, true=r["theta_true"][param],
                             pred=r["theta_mean"][param],
                             pred_std=r["theta_std"][param],
                             rmse_dense=r.get("rmse_dense_vs_clean"),
                             rmse_traj=r["rmse_traj_vs_clean"]))
    pd.DataFrame(flat).to_csv(HERE / "failure_summary.csv", index=False)
    # agregados por exp x escenario x lambda/variant
    agg = []
    for (exp, sc, lam, var), grp in pd.DataFrame(flat).groupby(
            ["exp", "scenario", "lambda_phys", "variant"]):
        recs = [r for r in results if r["exp"] == exp and r["scenario"] == sc
                and r["lambda_phys"] == lam and r["variant"] == var]
        for row in aggregate(recs, f"{exp}|{sc}|lam{lam}|{var}"):
            row.update(scenario=sc, lambda_phys=lam, variant=var)
            row["rmse_dense_mean"] = float(np.mean([r.get("rmse_dense_vs_clean") or np.nan for r in recs]))
            agg.append(row)
    pd.DataFrame(agg).to_csv(HERE / "failure_aggregate.csv", index=False)
    print(f"OK: {len(results)}/{len(jobs)} jobs en {elapsed/60:.1f} min")
    (HERE / "run_meta.json").write_text(json.dumps(
        dict(n_jobs=len(jobs), n_ok=len(results), elapsed_min=elapsed / 60,
             patients=PATIENTS), indent=2))


if __name__ == "__main__":
    main()
