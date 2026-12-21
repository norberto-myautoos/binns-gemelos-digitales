#!/usr/bin/env python3
"""
Entrenamiento BINN mínima — Experimento E1 (Maestro v1.0).

Entrena un Deep Ensemble de 5 miembros sobre UN paciente y UN escenario
del dataset sintético. Pérdida = MSE(datos) + lambda_phys * MSE(residual ODE)
en puntos de colocación, con autograd.

Uso (smoke test, rápido, verifica que todo corre):
    python train.py --smoke-test

Uso (un paciente, un escenario):
    python train.py --scenario scenario_n10_noise00.csv --patient P000 --epochs 500

Épocas por defecto: 500. El piloto (ver README.md) mostró que con
2000 épocas la trayectoria mejora pero theta se desplaza a una solución
compensatoria errónea; 500 épocas es el valor calibrado para esta BINN
mínima. No subir épocas sin repetir el piloto.

Uso (E1 completo, NO ejecutar entero sin tiempo: 16 escenarios x 32 pacientes):
    ver protocolo-e1.md; comando por escenario/paciente en bucle, o:
    python train.py --all-patients --scenario scenario_n10_noise00.csv --epochs 500

Salidas en --out-dir: theta_inferred.csv, predictions.csv, metrics.json.
Solo usa columnas *_obs para entrenar; *_clean solo para evaluar.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from models.binn_ensemble import (  # noqa: E402
    BINN, T_MAX, ece_gaussian, mae, nmae, picp_mpiw, r2_score, rmse, smape,
)

THETA_NAMES = ["rho", "alpha", "beta", "mu"]
# Condición inicial conocida (dataset, todos los pacientes):
Y0 = np.array([0.1, 0.2, 0.0], dtype=np.float32)


def load_scenario(data_dir: Path, scenario: str, patient: str):
    df = pd.read_csv(data_dir / scenario)
    sub = df[df["patient_id"] == patient].sort_values("t")
    if sub.empty:
        raise ValueError(f"Paciente {patient} no encontrado en {scenario}")
    t = sub["t"].to_numpy(dtype=np.float32)
    y_obs = sub[["T_obs", "E_obs", "R_obs"]].to_numpy(dtype=np.float32)
    y_clean = sub[["T_clean", "E_clean", "R_clean"]].to_numpy(dtype=np.float32)
    return t, y_obs, y_clean


def load_ground_truth(data_dir: Path, patient: str):
    gt = pd.read_csv(data_dir / "ground_truth.csv")
    row = gt[gt["patient_id"] == patient]
    if row.empty:
        return None
    return {k: float(row.iloc[0][k]) for k in THETA_NAMES}


def train_member(model, t_obs, y_obs, epochs, lr, lambda_phys, n_colloc,
                 seed, theta_lr_mult=1.0, log_every=500,
                 lambda_ic=0.0, data_scales=None):
    """Entrena un miembro.

    Pérdida = loss_data (+escalada por variable si data_scales no es None:
    loss_data = media_v[ media_t( ((pred-obs)/scale_v)^2 ) ], con
    scale_v = std de y_obs por variable, piso 0.05) + lambda_phys *
    loss_phys + lambda_ic * loss_ic, donde loss_ic = media((pred(t=0) -
    Y0)^2), Y0 = (0.1, 0.2, 0.0) conocidos. Con lambda_ic=0 y
    data_scales=None el comportamiento es idéntico al original.
    """
    torch.manual_seed(seed)
    t_t = torch.tensor(t_obs, dtype=torch.float32).reshape(-1, 1)
    y_t = torch.tensor(y_obs, dtype=torch.float32)
    y0_t = torch.tensor(Y0, dtype=torch.float32)
    scales_t = (torch.tensor(data_scales, dtype=torch.float32)
                if data_scales is not None else None)
    t_colloc = torch.linspace(0.0, T_MAX, n_colloc)
    t0 = torch.tensor([[0.0]], dtype=torch.float32)
    opt = torch.optim.Adam([
        {"params": model.net.parameters(), "lr": lr},
        {"params": [model.raw_theta], "lr": lr * theta_lr_mult},
    ])
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        y_pred = model(t_t / T_MAX)
        if scales_t is not None:
            loss_data = torch.mean(((y_pred - y_t) / scales_t) ** 2)
        else:
            loss_data = torch.mean((y_pred - y_t) ** 2)
        resid, _ = model.physics_residual(t_colloc)
        loss_phys = torch.mean(resid ** 2)
        if lambda_ic:
            y_pred0 = model(t0)
            loss_ic = torch.mean((y_pred0 - y0_t) ** 2)
        else:
            loss_ic = torch.tensor(0.0)
        loss = loss_data + lambda_phys * loss_phys + lambda_ic * loss_ic
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(f"    epoch {epoch:5d}  loss={float(loss.detach()):.6f}  "
                  f"data={float(loss_data.detach()):.6f}  "
                  f"phys={float(loss_phys.detach()):.6f}  "
                  f"ic={float(loss_ic.detach()):.6f}  "
                  f"theta={model.theta_values()}")
    return {"loss": float(loss.detach()), "loss_data": float(loss_data.detach()),
            "loss_phys": float(loss_phys.detach()),
            "loss_ic": float(loss_ic.detach())}


def evaluate_ensemble(members, t_obs, y_obs, y_clean, gt_theta,
                      dense_t=None, dense_y_clean=None):
    t_grid = np.linspace(0, T_MAX, 61)
    # Predicción del ensemble en la malla y en los tiempos observados.
    def ens_predict(t_np):
        t = torch.tensor(np.asarray(t_np, dtype=np.float32)).reshape(-1, 1)
        with torch.no_grad():
            preds = np.stack([m(t / T_MAX).numpy() for m in members], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    mean_obs, std_obs = ens_predict(t_obs)
    mean_grid, std_grid = ens_predict(t_grid)
    picp, mpiw = picp_mpiw(y_obs, mean_obs, np.maximum(std_obs, 1e-6))
    # Error en la condición inicial: predicción media en t=0 vs Y0.
    mean0, _ = ens_predict(np.array([0.0]))
    ic_pred = {k: float(mean0[0][i]) for i, k in enumerate(["T", "E", "R"])}
    ic_error = {k: float(mean0[0][i] - Y0[i])
                for i, k in enumerate(["T", "E", "R"])}
    # Theta: media del ensemble por parámetro, comparada con el verdadero.
    theta_rows = [m.theta_values() for m in members]
    theta_mean = {k: float(np.mean([r[k] for r in theta_rows]))
                  for k in THETA_NAMES}
    theta_std = {k: float(np.std([r[k] for r in theta_rows]))
                 for k in THETA_NAMES}
    metrics = {
        "picp_T": float(picp[0]), "picp_E": float(picp[1]),
        "picp_R": float(picp[2]),
        "mpiw_T": float(mpiw[0]), "mpiw_E": float(mpiw[1]),
        "mpiw_R": float(mpiw[2]),
        "ece_trajectory": float(ece_gaussian(y_obs, mean_obs,
                                             np.maximum(std_obs, 1e-6))),
        "rmse_traj_vs_clean": float(rmse(y_clean, mean_obs)),
        "mae_traj_vs_clean": float(mae(y_clean, mean_obs)),
        "theta_mean": theta_mean, "theta_std": theta_std,
        "ic_pred_t0": ic_pred, "ic_error_t0": ic_error,
    }
    # Métricas densas (malla de 61 puntos vs trayectoria limpia
    # interpolada): PICP con pasos de 1/61, más estable que la de
    # 10 observaciones. Solo si se pasa la trayectoria densa.
    if dense_t is not None and dense_y_clean is not None:
        dense_clean_grid = np.stack([
            np.interp(t_grid, dense_t, dense_y_clean[:, j])
            for j in range(3)], axis=1)
        picp_d, mpiw_d = picp_mpiw(dense_clean_grid, mean_grid,
                                   np.maximum(std_grid, 1e-6))
        metrics.update({
            "picp_dense_T": float(picp_d[0]), "picp_dense_E": float(picp_d[1]),
            "picp_dense_R": float(picp_d[2]),
            "mpiw_dense_T": float(mpiw_d[0]), "mpiw_dense_E": float(mpiw_d[1]),
            "mpiw_dense_R": float(mpiw_d[2]),
            "rmse_dense_vs_clean": float(rmse(dense_clean_grid, mean_grid)),
            "ece_dense": float(ece_gaussian(dense_clean_grid, mean_grid,
                                            np.maximum(std_grid, 1e-6))),
        })
    if gt_theta is not None:
        true = np.array([gt_theta[k] for k in THETA_NAMES])
        pred = np.array([theta_mean[k] for k in THETA_NAMES])
        # R²/NMAE/SMAPE por parámetro con UN solo paciente no son
        # significativos (n=1); se reportan solo como diagnóstico y se
        # marcan así. Las métricas de E1 se agregan sobre 32 pacientes.
        metrics["theta_true"] = gt_theta
        metrics["theta_rmse_single_patient"] = float(rmse(true, pred))
        metrics["theta_mae_single_patient"] = float(mae(true, pred))
        metrics["note"] = ("R2/NMAE/SMAPE por parametro requieren los 32 "
                           "pacientes; ver protocolo-e1.md (agregacion).")
    pred_df = pd.DataFrame({
        "t": t_grid,
        "T_mean": mean_grid[:, 0], "T_std": std_grid[:, 0],
        "E_mean": mean_grid[:, 1], "E_std": std_grid[:, 1],
        "R_mean": mean_grid[:, 2], "R_std": std_grid[:, 2],
    })
    return metrics, pred_df


def load_dense_clean(data_dir, patient):
    """Trayectoria limpia densa (301 puntos) de trajectories_clean.csv."""
    traj = pd.read_csv(Path(data_dir) / "trajectories_clean.csv")
    sub = traj[traj["patient_id"] == patient].sort_values("t")
    if sub.empty:
        return None, None
    return (sub["t"].to_numpy(dtype=float),
            sub[["T", "E", "R"]].to_numpy(dtype=float))


def run_one(data_dir, scenario, patient, out_dir, epochs, lr, lambda_phys,
            n_members, hidden, n_colloc, base_seed, theta_lr_mult=1.0,
            theta_init_mode="center", theta_init_seed=42, bootstrap=False,
            lambda_phys_cycle=None, variant="baseline",
            lambda_ic=0.0, scale_data=False):
    print(f"== {scenario} / {patient}  epochs={epochs} "
          f"members={n_members} lambda_phys={lambda_phys} "
          f"variant={variant} theta_init={theta_init_mode} "
          f"bootstrap={bootstrap} lambda_ic={lambda_ic} "
          f"scale_data={scale_data}")
    t_obs, y_obs, y_clean = load_scenario(data_dir, scenario, patient)
    gt_theta = load_ground_truth(data_dir, patient)
    dense_t, dense_y = load_dense_clean(data_dir, patient)
    print(f"   observaciones: {len(t_obs)}  theta verdadero: {gt_theta}")
    # Escalado por variable (ROOT_CAUSE, b): scale_v = std de y_obs por
    # variable, piso 0.05. Documentado en ROOT_CAUSE_FIX.md.
    if scale_data:
        data_scales = np.maximum(np.std(y_obs, axis=0), 0.05).astype(float)
    else:
        data_scales = None
    print(f"   escalas por variable: {data_scales}")
    # Inicialización de theta por miembro (variante B): log-uniforme en
    # los rangos del dataset, rng sembrado con theta_init_seed (mismos
    # inits en todos los escenarios con la misma semilla).
    if theta_init_mode == "sampled":
        from models.binn_ensemble import sample_theta_init
        _rng = np.random.default_rng(theta_init_seed)
        theta_inits = [sample_theta_init(_rng) for _ in range(n_members)]
    else:
        theta_inits = [None] * n_members
    # lambda_phys por miembro (variante D): ciclo sobre la lista dada.
    if lambda_phys_cycle:
        lambdas = [lambda_phys_cycle[i % len(lambda_phys_cycle)]
                   for i in range(n_members)]
    else:
        lambdas = [lambda_phys] * n_members
    members, train_logs, boot_idx = [], [], []
    for i in range(n_members):
        print(f"  miembro {i} (semilla {base_seed + i}, "
              f"theta_init={theta_inits[i]}, lambda_phys={lambdas[i]}):")
        model = BINN(hidden=hidden, seed=base_seed + i,
                     theta_init=theta_inits[i])
        # Bootstrap de observaciones (variante C): muestra con reemplazo
        # del mismo n, rng sembrado por miembro (base_seed+5000+i).
        if bootstrap:
            _brng = np.random.default_rng(base_seed + 5000 + i)
            idx = _brng.integers(0, len(t_obs), size=len(t_obs))
            t_tr, y_tr = t_obs[idx], y_obs[idx]
            boot_idx.append([int(v) for v in idx])
        else:
            t_tr, y_tr = t_obs, y_obs
            boot_idx.append(list(range(len(t_obs))))
        log = train_member(model, t_tr, y_tr, epochs, lr, lambdas[i],
                           n_colloc, seed=base_seed + i,
                           theta_lr_mult=theta_lr_mult,
                           lambda_ic=lambda_ic, data_scales=data_scales)
        members.append(model)
        train_logs.append(log)
    out_dir.mkdir(parents=True, exist_ok=True)
    theta_rows = []
    for i, m in enumerate(members):
        row = {"member": i, **m.theta_values()}
        if theta_inits[i] is not None:
            row.update({f"{k}_init": theta_inits[i][k] for k in THETA_NAMES})
        row["lambda_phys"] = lambdas[i]
        theta_rows.append(row)
    theta_df = pd.DataFrame(theta_rows)
    theta_df.to_csv(out_dir / "theta_inferred.csv", index=False)
    metrics, pred_df = evaluate_ensemble(members, t_obs, y_obs, y_clean,
                                         gt_theta, dense_t, dense_y)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    full = {"scenario": scenario, "patient": patient, "epochs": epochs,
            "lr": lr, "lambda_phys": lambda_phys,
            "lambda_phys_per_member": lambdas,
            "theta_lr_mult": theta_lr_mult, "n_members": n_members,
            "hidden": hidden, "n_colloc": n_colloc, "base_seed": base_seed,
            "variant": variant, "theta_init_mode": theta_init_mode,
            "theta_init_seed": theta_init_seed,
            "theta_init_per_member": theta_inits,
            "bootstrap": bootstrap,
            "bootstrap_indices_per_member": boot_idx,
            "lambda_ic": lambda_ic, "scale_data": scale_data,
            "data_scales": (None if data_scales is None
                            else [float(v) for v in data_scales]),
            "train": train_logs, **metrics}
    (out_dir / "metrics.json").write_text(json.dumps(full, indent=2))
    print(f"   theta media del ensemble: {metrics['theta_mean']}")
    print(f"   IC t=0 predicha: {metrics['ic_pred_t0']}  "
          f"error: {metrics['ic_error_t0']}")
    if "rmse_dense_vs_clean" in metrics:
        print(f"   PICP denso (T,E,R): {metrics['picp_dense_T']:.2f}, "
              f"{metrics['picp_dense_E']:.2f}, {metrics['picp_dense_R']:.2f}  "
              f"RMSE denso: {metrics['rmse_dense_vs_clean']:.4f}")
    print(f"   PICP (T,E,R): {metrics['picp_T']:.2f}, "
          f"{metrics['picp_E']:.2f}, {metrics['picp_R']:.2f}")
    print(f"   MPIW (T,E,R): {metrics['mpiw_T']:.3f}, "
          f"{metrics['mpiw_E']:.3f}, {metrics['mpiw_R']:.3f}")
    print(f"   RMSE trayectoria vs. limpia: "
          f"{metrics['rmse_traj_vs_clean']:.4f}")
    print(f"   Guardado en: {out_dir.resolve()}")
    return full


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path,
                    default=Path(__file__).parent.parent
                    / "dataset" / "data")
    ap.add_argument("--scenario", default="scenario_n10_noise00.csv")
    ap.add_argument("--patient", default="P000")
    ap.add_argument("--all-patients", action="store_true",
                    help="Entrena los 32 pacientes del escenario (lento).")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--theta-lr-mult", type=float, default=1.0,
                    help="Multiplicador del lr para theta (def. 1.0; "
                         "10x hizo divergir theta en el piloto, ver README).")
    ap.add_argument("--lambda-phys", type=float, default=1.0)
    ap.add_argument("--lambda-phys-cycle", type=str, default=None,
                    help="Lista '0.5,1.0,2.0' de lambda_phys por miembro, "
                         "en ciclo (variante D de UQ_FIX). Sin ella, todos "
                         "los miembros usan --lambda-phys.")
    ap.add_argument("--theta-init-mode", choices=["center", "sampled"],
                    default="center",
                    help="center: todos parten de (0.3,0.5,0.1,0.1) "
                         "(defecto, no rompe la interfaz). sampled: cada "
                         "miembro parte de un theta log-uniforme en los "
                         "rangos del dataset (variante B de UQ_FIX).")
    ap.add_argument("--theta-init-seed", type=int, default=42,
                    help="Semilla del muestreo de theta_init (def. 42).")
    ap.add_argument("--bootstrap", action="store_true",
                    help="Cada miembro entrena con una muestra bootstrap "
                         "con reemplazo de las observaciones (variante C).")
    ap.add_argument("--variant", type=str, default="baseline",
                    help="Nombre de la variante, guardado en metrics.json.")
    ap.add_argument("--lambda-ic", type=float, default=0.0,
                    help="Peso de la penalización de la condición inicial "
                         "mean((pred(t=0)-Y0)^2), Y0=(0.1,0.2,0.0) "
                         "(ROOT_CAUSE a). Def. 0.0 = sin penalización, "
                         "comportamiento original.")
    ap.add_argument("--scale-data", action="store_true",
                    help="Escala la pérdida de datos por variable: "
                         "media_v[ media_t(((pred-obs)/scale_v)^2) ], "
                         "scale_v = std de y_obs por variable, piso 0.05 "
                         "(ROOT_CAUSE b). Def. apagado.")
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-colloc", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path,
                    default=Path(__file__).parent / "results")
    ap.add_argument("--smoke-test", action="store_true",
                    help="Modo rápido: 1 paciente, 10 obs, 30 épocas.")
    args = ap.parse_args()

    if args.smoke_test:
        args.scenario, args.patient = "scenario_n10_noise00.csv", "P000"
        args.epochs, args.n_members = 30, 5
        args.out_dir = Path(__file__).parent / "results" / "smoke_test"
        print("SMOKE TEST: 1 paciente (P000), escenario n10_noise00, "
              "30 épocas, 5 miembros")

    lambda_cycle = ([float(v) for v in args.lambda_phys_cycle.split(",")]
                    if args.lambda_phys_cycle else None)

    if args.all_patients:
        gt = pd.read_csv(args.data_dir / "ground_truth.csv")
        for pid in gt["patient_id"]:
            run_one(args.data_dir, args.scenario, pid,
                    args.out_dir / args.scenario.replace(".csv", "")
                    / pid, args.epochs, args.lr, args.lambda_phys,
                    args.n_members, args.hidden, args.n_colloc,
                    args.base_seed, args.theta_lr_mult,
                    args.theta_init_mode, args.theta_init_seed,
                    args.bootstrap, lambda_cycle, args.variant,
                    args.lambda_ic, args.scale_data)
    else:
        run_one(args.data_dir, args.scenario, args.patient,
                args.out_dir, args.epochs, args.lr, args.lambda_phys,
                args.n_members, args.hidden, args.n_colloc, args.base_seed,
                args.theta_lr_mult, args.theta_init_mode,
                args.theta_init_seed, args.bootstrap, lambda_cycle,
                args.variant, args.lambda_ic, args.scale_data)


if __name__ == "__main__":
    main()
