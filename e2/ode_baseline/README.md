# Baseline ODE directo — E2, bloque 2

Ajuste directo por mínimos cuadrados de theta = {rho, alpha, beta, mu}
sobre el sistema ODE del Documento Maestro v1.0, sin red neuronal y sin
pérdida física extra. Solo SSE contra las observaciones (`*_obs`).

## Archivos

- `fit_ode.py` — ajuste por paciente x escenario (solve_ivp RK45 +
  `scipy.optimize.least_squares`, 4 inicios deterministas por ajuste,
  bounds rho [0.01, 1.0], alpha [0.01, 2.0], beta [0.001, 0.5],
  mu [0.001, 0.5]). Escribe cada `fit.json` al terminar el ajuste
  (reanudable: omite los ya hechos salvo `--force`).
- `aggregate_ode.py` — métricas idénticas al protocolo E1 §6 (R², RMSE,
  MAE, NMAE, SMAPE, GSI, RI) + comparación con la BINN-A de E1.
- `ODE_BASELINE_REPORT.md` — informe completo con veredicto.
- `ode_per_patient.csv` — 2 048 filas (16 escenarios x 32 pacientes x
  4 parámetros), mismo esquema que `e1_per_patient.csv` (variant=ODE).
- `ode_per_scenario.csv` — 16 filas, métricas ODE + columnas `*_binnA`.
- `ode_comparison.csv` — 64 filas (16 escenarios x 4 parámetros),
  lado a lado ODE vs BINN-A.
- `ode_stats.json` — resumen, RI, diagnósticos de bounds y multi-start.
- `fits/` — `fit.json` por ajuste (512) + `fits_summary.csv` +
  `run_meta.json`. `fit_chunk1.log` / `fit_chunk2.log`: logs de ejecución.

## Cómo reproducir

```bash
cd e2/ode_baseline
python fit_ode.py --all-scenarios \
    --all-patients --n-jobs 4 --out-dir fits
python aggregate_ode.py
```

Malla ejecutada: 16 escenarios (n_obs 5/10/15/20 x ruido 0/5/10/20 %)
x 32 pacientes = **512 ajustes, 512/512 éxitos, 0 fallos**.
Tiempo de cómputo exitoso: 274.3 s (128 ajustes, bloque clave) +
531.9 s (384 ajustes, resto) = **806 s (~13.4 min)** con 4 workers.
Versiones: Python 3.12.3, scipy 1.18.1, numpy 2.5.5, pandas 3.1.2.

## Resultado en una frase

Sin ruido el ODE recupera theta exactamente (R² = 1.000 en los 4
parámetros, incluso con n=5) mientras la BINN no lo recupera en ningún
escenario; con ruido ≥ 10 % el ODE directo tampoco identifica rho,
alpha ni mu (R² muy negativos, thetas en los bounds, valles planos),
pero sí recupera beta (R² ≥ 0.70 en 13/16 escenarios) mientras la
BINN lo sobreestima sistemáticamente (R² ≈ −2.5). Veredicto mixto,
parámetro por parámetro: ver `ODE_BASELINE_REPORT.md` §6.
