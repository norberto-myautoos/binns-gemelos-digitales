#!/usr/bin/env python3
"""
Construye los diseños de muestreo del bloque 3 de E2 (sampling) —
BINNs / Gemelos Digitales Oncológicos (Maestro v1.0 congelado).

A partir de las trayectorias limpias densas (301 puntos/paciente) se
generan observaciones con n=10 puntos por paciente, ruido 0% y 10%
(gaussiano relativo, misma convención que dataset/generate_synthetic.py:
desviación = ruido * máximo de la trayectoria limpia de esa variable en
ese paciente; observaciones recortadas a >= 0).

Diseños (n=10 en todos, para comparar limpio con el escenario n10 de E1):
  equi   (control): np.linspace(0, 30, 10) — réplica exacta del n10 de E1.
  early  (temprano concentrado): [0,1,2,3,4,5,6,7,8,15] — 9/10 puntos en
         [0,8], donde T crece desde 0.1 y R sube (mediana: R llega al 50%
         de su máximo en t=3.4 y al 90% en t=7.0); 1 ancla en t=15.
  peak   (pico de E / fase de resistencia): np.linspace(10, 20, 10) —
         ventana común [10,20]. Medido en las trayectorias limpias: el
         pico de E tiene mediana t=17.3 (IQR 15.2-26.9; 8/32 pacientes
         siguen subiendo en t=30). OJO: R ya está cerca de su meseta en
         esta ventana (90% del máximo en t=7.0 mediana), así que aquí
         beta se ve sobre todo vía el nivel de R (~beta*T/kdeg), no vía
         su crecimiento.
  mixed  (mixto informativo): [0,1,2,4,6,12,14,16,18,30] — 5 puntos
         tempranos (0-6), 4 en la ventana del pico de E (12-18) y 1 en
         t=30 (ancla final).

Ruido: RNG por diseño default_rng(43100 + índice_de_diseño), pacientes
en orden P000..P031 (misma convención que generate_synthetic.py, que
usa 42000 + índice de escenario). Ruido 0% no usa RNG.

Salidas (en el directorio de este script):
  designs.csv          — una fila por observación: design, noise_frac,
                         patient_id, t, T_obs, E_obs, R_obs,
                         T_clean, E_clean, R_clean
  designs_manifest.json — mallas exactas, semillas, estadísticos de las
                         ventanas medidos en las trayectorias limpias.

Uso:
    python make_designs.py [--data-dir ../../dataset/data] [--out-dir .]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NOISE_SEED_BASE = 43100  # base de semilla por diseño (ver docstring)
N_OBS = 10
NOISE_LEVELS = [0.0, 0.10]

# Mallas exactas (n=10). Definidas aquí, no generadas al azar.
DESIGNS = {
    "equi": np.linspace(0.0, 30.0, N_OBS),
    "early": np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 15], dtype=float),
    "peak": np.linspace(10.0, 20.0, N_OBS),
    "mixed": np.array([0, 1, 2, 4, 6, 12, 14, 16, 18, 30], dtype=float),
}


def add_noise(clean, noise_frac, rng):
    """Misma convención que dataset/generate_synthetic.py:add_noise."""
    scale = clean.max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    if noise_frac == 0.0:
        return clean.copy()
    noisy = clean + rng.normal(0.0, noise_frac * scale, size=clean.shape)
    return np.clip(noisy, 0.0, None)


def window_stats(traj: pd.DataFrame) -> dict:
    """Estadísticos medidos en las trayectorias limpias que justifican
    las ventanas de los diseños (pico de E, crecimiento de R)."""
    t_peak_E, t_R50, t_R90 = [], [], []
    for _, sub in traj.groupby("patient_id"):
        sub = sub.sort_values("t")
        t = sub["t"].to_numpy()
        E = sub["E"].to_numpy()
        R = sub["R"].to_numpy()
        t_peak_E.append(float(t[np.argmax(E)]))
        rmax = R.max()
        t_R50.append(float(t[np.argmax(R >= 0.5 * rmax)]))
        t_R90.append(float(t[np.argmax(R >= 0.9 * rmax)]))
    def summ(x):
        x = np.asarray(x)
        return {"median": float(np.median(x)),
                "q25": float(np.percentile(x, 25)),
                "q75": float(np.percentile(x, 75)),
                "min": float(x.min()), "max": float(x.max())}
    return {"t_peak_E": summ(t_peak_E), "t_R50pct_of_max": summ(t_R50),
            "t_R90pct_of_max": summ(t_R90),
            "n_patients_E_still_rising_at_t30": int(
                sum(1 for v in t_peak_E if v >= 30.0))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path,
                    default=Path(__file__).parent.parent.parent
                    / "dataset" / "data")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    traj = pd.read_csv(args.data_dir / "trajectories_clean.csv")
    gt = pd.read_csv(args.data_dir / "ground_truth.csv")
    patients = list(gt["patient_id"])
    clean_by_patient = {}
    for pid, sub in traj.groupby("patient_id"):
        sub = sub.sort_values("t")
        clean_by_patient[pid] = (sub["t"].to_numpy(),
                                 sub[["T", "E", "R"]].to_numpy(dtype=float))

    rows = []
    for d_idx, (design, t_obs) in enumerate(DESIGNS.items()):
        for noise_frac in NOISE_LEVELS:
            rng = np.random.default_rng(NOISE_SEED_BASE + d_idx)
            for pid in patients:
                t_dense, y_dense = clean_by_patient[pid]
                clean = np.column_stack([
                    np.interp(t_obs, t_dense, y_dense[:, j])
                    for j in range(3)])
                obs = add_noise(clean, noise_frac, rng)
                rows.append(pd.DataFrame({
                    "design": design, "noise_frac": noise_frac,
                    "patient_id": pid, "t": t_obs,
                    "T_obs": obs[:, 0], "E_obs": obs[:, 1],
                    "R_obs": obs[:, 2],
                    "T_clean": clean[:, 0], "E_clean": clean[:, 1],
                    "R_clean": clean[:, 2],
                }))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out / "designs.csv", index=False)

    manifest = {
        "n_obs": N_OBS,
        "noise_levels": NOISE_LEVELS,
        "noise_seed_base": NOISE_SEED_BASE,
        "noise_seed_rule": "default_rng(43100 + indice_de_diseno), "
                           "pacientes en orden P000..P031",
        "noise_convention": "gaussiano, desv = ruido * max(trayectoria "
                            "limpia de la variable en el paciente), "
                            "recorte a >= 0 (igual que generate_synthetic.py)",
        "designs": {d: [float(v) for v in t] for d, t in DESIGNS.items()},
        "window_stats_from_clean_trajectories": window_stats(traj),
        "rows": len(df),
        "patients": patients,
    }
    (out / "designs_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"designs.csv: {len(df)} filas "
          f"({len(DESIGNS)} diseños x {len(NOISE_LEVELS)} ruidos x "
          f"{len(patients)} pacientes x {N_OBS} puntos)")
    for d, t in DESIGNS.items():
        print(f"  {d:6s}: {np.round(t, 2).tolist()}")
    print(f"Manifiesto: {(out / 'designs_manifest.json').resolve()}")


if __name__ == "__main__":
    main()
