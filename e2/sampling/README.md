# Bloque 3 de E2 — Diseño de muestreo

¿Varía *dónde* van los puntos (no solo cuántos) la recuperación de
theta? n=10 por paciente, diseños equi / early / peak / mixed, ruido
0% y 10%. Método principal: baseline ODE directo (mínimos cuadrados);
piloto BINN pequeño (opcional) con el diseño ganador vs. control.

## Archivos

| Archivo | Contenido |
|---|---|
| `make_designs.py` | Construye `designs.csv` desde las trayectorias limpias densas |
| `designs.csv` | 2 560 filas: 4 diseños × 2 ruidos × 32 pacientes × 10 puntos |
| `designs_manifest.json` | Mallas exactas, semillas, estadísticos de ventanas medidos |
| `fit_sampling.py` | Baseline ODE directo (solve_ivp + least_squares, 5 inicios) |
| `sampling_fits.csv` | 256 ajustes: theta inferido, coste, RMSE de trayectoria densa |
| `sampling_results.csv` | R²/RMSE/MAE/NMAE/SMAPE por diseño × ruido × parámetro + GSI |
| `sampling_run.json` | Tiempo, corridas, fallos, bounds, inicios |
| `run_binn_pilot.py` | Piloto BINN (early vs. equi, P000–P003, ruido 0%, 500 épocas) |
| `binn_pilot_summary.csv` | Agregado del piloto BINN por diseño y paciente |
| `binn_pilot/` | `metrics.json` / `theta_inferred.csv` / `predictions.csv` por corrida |
| `binn_pilot_data/` | Escenarios piloto + enlaces a `ground_truth.csv` y `trajectories_clean.csv` |
| `SAMPLING_REPORT.md` | Informe completo con veredicto |
| `fit_log.txt`, `binn_pilot_log.txt` | Registros de ejecución |

## Cómo reproducir

```bash
cd e2/sampling
../../.venv/bin/python make_designs.py
../../.venv/bin/python -u fit_sampling.py --n-patients 32 --workers 3
../../.venv/bin/python -u run_binn_pilot.py --workers 3   # opcional
```

`fit_sampling.py` es reanudable: si existe `sampling_fits.csv`, salta
los ajustes ya hechos. Veredicto en una frase: sin ruido, cualquier
diseño recupera theta exactamente con el ODE directo; con ruido 10%,
`early` es el mejor diseño (GSI 0.514) y `peak` el peor (0.361), pero
ninguno rescata rho/alpha/mu (R² < 0); solo beta se mantiene (R² 0.77–0.96).
