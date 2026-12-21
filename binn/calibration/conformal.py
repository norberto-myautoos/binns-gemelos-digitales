#!/usr/bin/env python3
"""
Calibración conformal split (split conformal prediction) para la BINN
mínima — Maestro v1.0, antes de E1 completo.

Idea
----
El ensemble (variantes A y C, ver UQ_FIX.md) da media y std por variable,
pero sus intervalos del 95 % (media ± 1.96·std) no cubren: en P000 el
PICP es ~0.03 (A) y ~0.65 (C). La calibración conformal no reentrena la
red ni toca la media: aprende, en un conjunto de CALIBRACIÓN reservado,
un factor de ensanchamiento por variable y lo aplica en TEST.

Protocolo anti-fuga (definido aquí, no negociable)
-------------------------------------------------
- Los 10 puntos de observación del escenario son los de ENTRENAMIENTO
  del ensemble y NUNCA entran en calibración ni en test.
- Calibración y test se construyen sobre la trayectoria LIMPIA densa
  (trajectories_clean.csv, 301 puntos, t en [0,30] paso 0.1), evaluada
  en la malla de predictions.csv (61 puntos, paso 0.5) EXCLUYENDO los
  tiempos de entrenamiento (en la malla coinciden 0, 10, 20 y 30).
  La y verdadera es la trayectoria limpia, no la observación ruidosa:
  así la calibración mide error de la trayectoria, no ruido de medida.
- Diseño (a) temporal, un paciente: calibración t <= 15, test t > 15.
  Es extrapolación temporal, así que la intercambiabilidad que exige
  el conformal clásico NO se cumple estrictamente; se reporta como
  piloto, no como garantía.
- Diseño (b) por pacientes: cada paciente tiene SU PROPIO ensemble
  (entrenado con sus 10 observaciones). La calibración se agrupa
  (pool) con los scores de los pacientes de calibración (P001+P002)
  y se aplica al paciente de test (P003), que tiene su propio
  ensemble. No es transferencia de un modelo entre pacientes: es
  transferencia del CUANTIL entre pacientes.

Nonconformity score (primario, normalizado)
--------------------------------------------
    s_i = |y_i - media_i| / max(std_i, sigma_floor)
    sigma_floor = 0.001 (evita dividir por ~0; los std del ensemble
    llegan a ~0.0004).

Cuantil conformal al 95 % (alpha = 0.05), por variable, con corrección
de muestra finita:
    level = ceil((n_cal + 1) * (1 - alpha)) / n_cal
    q = cuantil(level) de {s_i}, método 'higher' (conservador).
Con n_cal = 30, level = ceil(31*0.95)/30 = 30/30 = 1.0, es decir
q = max(s_cal). Con n_cal = 60 (pool de 2 pacientes),
level = ceil(61*0.95)/60 = 58/60 = 0.9667.

Intervalo calibrado (normalizado):
    media ± q * max(std, sigma_floor)
Score secundario (absoluto, solo como sensibilidad):
    s_i = |y_i - media_i|, intervalo media ± q_abs.

La media no se toca: el RMSE es idéntico antes y después de calibrar.
La ECE se calcula con sigma efectivo = q*max(std,floor)/1.96 para el
caso normalizado (así el nivel 95 % calibrado corresponde a z=1.96),
y q_abs/1.96 para el absoluto.

Uso:
    python conformal.py --predictions binn/results/uq_fix/A_n10_noise00/predictions.csv \\
        --patient P000 --scenario scenario_n10_noise00.csv \\
        --out-dir binn/results/conformal/P000_A_n10_noise00
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.binn_ensemble import ece_gaussian, rmse  # noqa: E402

VARS = ["T", "E", "R"]
ALPHA = 0.05
SIGMA_FLOOR = 0.001
SPLIT_T = 15.0


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """Cuantil conformal con corrección de muestra finita.

    Devuelve (q, level). level = ceil((n+1)*(1-alpha))/n; si level > 1
    se recorta a 1 (q = max). Método 'higher': conservador.
    """
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("sin scores de calibración")
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(level, 1.0)
    q = float(np.quantile(scores, level, method="higher"))
    return q, level


def load_eval_points(pred_path: Path, traj_path: Path, scenario_path: Path,
                     patient: str) -> pd.DataFrame:
    """Puntos de evaluación: malla de predictions.csv, y verdadera =
    trayectoria limpia interpolada, EXCLUYENDO tiempos de entrenamiento.
    """
    pred = pd.read_csv(pred_path)
    traj = pd.read_csv(traj_path)
    sub_traj = traj[traj["patient_id"] == patient].sort_values("t")
    if sub_traj.empty:
        raise ValueError(f"paciente {patient} no está en trajectories_clean.csv")
    sc = pd.read_csv(scenario_path)
    obs_t = sc[sc["patient_id"] == patient]["t"].to_numpy(dtype=float)
    rows = []
    for _, r in pred.iterrows():
        t = float(r["t"])
        if np.min(np.abs(obs_t - t)) < 1e-6:
            continue  # tiempo de entrenamiento: fuera de cal/test
        row = {"t": t}
        for v in VARS:
            y_clean = float(np.interp(t, sub_traj["t"].to_numpy(),
                                      sub_traj[v].to_numpy()))
            row[f"{v}_clean"] = y_clean
            row[f"{v}_mean"] = float(r[f"{v}_mean"])
            row[f"{v}_std"] = float(r[f"{v}_std"])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    return df


def split_temporal(df: pd.DataFrame, split_t: float = SPLIT_T):
    cal = df[df["t"] <= split_t].reset_index(drop=True)
    test = df[df["t"] > split_t].reset_index(drop=True)
    return cal, test


def scores_normalized(df: pd.DataFrame, sigma_floor: float = SIGMA_FLOOR):
    return {v: np.abs(df[f"{v}_clean"].to_numpy() - df[f"{v}_mean"].to_numpy())
            / np.maximum(df[f"{v}_std"].to_numpy(), sigma_floor)
            for v in VARS}


def scores_absolute(df: pd.DataFrame):
    return {v: np.abs(df[f"{v}_clean"].to_numpy() - df[f"{v}_mean"].to_numpy())
            for v in VARS}


def evaluate(df: pd.DataFrame, halfwidth: dict, sigma_eff: dict):
    """PICP/MPIW/ECE/RMSE en df con semianchos dados por variable."""
    picp, mpiw, rmse_v = {}, {}, {}
    y_true = np.stack([df[f"{v}_clean"].to_numpy() for v in VARS], axis=1)
    y_mean = np.stack([df[f"{v}_mean"].to_numpy() for v in VARS], axis=1)
    sig_eff = np.stack([sigma_eff[v] for v in VARS], axis=1)
    for i, v in enumerate(VARS):
        lo = y_mean[:, i] - halfwidth[v]
        hi = y_mean[:, i] + halfwidth[v]
        picp[v] = float(((y_true[:, i] >= lo) & (y_true[:, i] <= hi)).mean())
        mpiw[v] = float(np.mean(hi - lo))
        rmse_v[v] = float(rmse(y_true[:, i], y_mean[:, i]))
    ece = float(ece_gaussian(y_true, y_mean, np.maximum(sig_eff, 1e-9)))
    return {
        "picp": picp, "picp_mean": float(np.mean(list(picp.values()))),
        "mpiw": mpiw, "mpiw_mean": float(np.mean(list(mpiw.values()))),
        "rmse": rmse_v,
        "rmse_mean": float(np.mean(list(rmse_v.values()))),
        "ece": ece,
    }


def calibrate(cal_df: pd.DataFrame, test_df: pd.DataFrame,
              score: str = "normalized",
              sigma_floor: float = SIGMA_FLOOR,
              alpha: float = ALPHA):
    """Calibra con cal_df y evalúa en test_df. Devuelve dict completo."""
    if score == "normalized":
        cal_scores = scores_normalized(cal_df, sigma_floor)
    elif score == "absolute":
        cal_scores = scores_absolute(cal_df)
    else:
        raise ValueError(f"score desconocido: {score}")
    q, levels = {}, {}
    for v in VARS:
        q[v], levels[v] = conformal_quantile(cal_scores[v], alpha)
    # Baseline sin calibrar en test: media ± 1.96·std.
    base_hw = {v: 1.96 * test_df[f"{v}_std"].to_numpy() for v in VARS}
    base_sig = {v: test_df[f"{v}_std"].to_numpy() for v in VARS}
    baseline = evaluate(test_df, base_hw, base_sig)
    # Calibrado.
    if score == "normalized":
        cal_hw = {v: q[v] * np.maximum(test_df[f"{v}_std"].to_numpy(), sigma_floor)
                  for v in VARS}
        cal_sig = {v: cal_hw[v] / 1.96 for v in VARS}
    else:
        cal_hw = {v: np.full(len(test_df), q[v]) for v in VARS}
        cal_sig = {v: np.full(len(test_df), q[v] / 1.96) for v in VARS}
    calibrated = evaluate(test_df, cal_hw, cal_sig)
    return {
        "score": score, "alpha": alpha, "sigma_floor": sigma_floor,
        "n_cal": int(len(cal_df)), "n_test": int(len(test_df)),
        "q": q, "level": levels,
        "baseline_test": baseline, "calibrated_test": calibrated,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--scenario", default="scenario_n10_noise00.csv")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="Por defecto: <repo>/dataset/data (relativo a binn/).")
    ap.add_argument("--split-t", type=float, default=SPLIT_T)
    ap.add_argument("--score", choices=["normalized", "absolute"],
                    default="normalized")
    ap.add_argument("--sigma-floor", type=float, default=SIGMA_FLOOR)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    binn_dir = Path(__file__).parent.parent
    data_dir = args.data_dir or (binn_dir.parent / "dataset" / "data")
    df = load_eval_points(args.predictions, data_dir / "trajectories_clean.csv",
                          data_dir / args.scenario, args.patient)
    cal_df, test_df = split_temporal(df, args.split_t)
    result = calibrate(cal_df, test_df, args.score, args.sigma_floor, args.alpha)
    result.update({"patient": args.patient, "scenario": args.scenario,
                   "predictions": str(args.predictions),
                   "split": f"temporal t<={args.split_t} cal / t>{args.split_t} test",
                   "excluded_train_times": True})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "conformal_metrics.json").write_text(json.dumps(result, indent=2))
    # Intervalos calibrados en test, para inspección.
    test_out = test_df.copy()
    for v in VARS:
        if args.score == "normalized":
            hw = result["q"][v] * np.maximum(test_df[f"{v}_std"].to_numpy(),
                                              args.sigma_floor)
        else:
            hw = np.full(len(test_df), result["q"][v])
        test_out[f"{v}_lo_cal"] = test_df[f"{v}_mean"].to_numpy() - hw
        test_out[f"{v}_hi_cal"] = test_df[f"{v}_mean"].to_numpy() + hw
    test_out.to_csv(args.out_dir / "intervals_test.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
