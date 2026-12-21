# E2 bloque 1 — Identificabilidad (profile likelihood)

Proyecto BINNs – Gemelos Digitales Oncológicos. Maestro v1.0 congelado.
Datos 100 % sintéticos, u(t)=0. No se tocó nada fuera de `e2/profile/`
salvo leer el dataset y `binn/results/e1/e1_per_patient.csv`.

## Archivos

| Archivo | Contenido |
|---|---|
| `profile_likelihood.py` | Profile likelihood + ajuste libre ODE directo (LSODA, `least_squares` multi-start ×3) |
| `sensitivity.py` | Sensibilidades locales por diferencias centrales (h = 1 % de theta) |
| `correlations.py` | Correlaciones de los theta inferidos en E1, variante A (reutiliza `e1_per_patient.csv`) |
| `run_all.sh` | Orquesta las 32 unidades (8 pacientes × 4 escenarios), 4 en paralelo, y fusiona los CSV |
| `profile_likelihood.csv` | 1 408 filas: un renglón por punto de malla (11 por perfil) |
| `profile_summary.csv` | 128 filas: mínimo, IC95, ancho y clasificación por paciente-parámetro-escenario |
| `free_fit.csv` | 32 filas: theta MLE del ajuste ODE directo libre + SSE |
| `correlations.csv` | 112 filas: Pearson (+ Spearman) inferido/inferido, error/error, inferido/verdadero, error/verdadero |
| `sensitivity.csv` / `sensitivity_summary.csv` | Sensibilidad normalizada por paciente / promedio P000–P007 |
| `e1_theta_descriptives_*.csv` | Media/std de theta verdadero vs. inferido (E1, A) en n20/n10 ruido 0 % |
| `PROFILE_REPORT.md` | Informe completo en español (método, tablas, veredicto) |
| `parts/` y `logs/` | Resultados y logs por unidad (paciente × escenario) |

## Cómo reproducir

```bash
python sensitivity.py
python correlations.py
bash run_all.sh   # ~15 min en pared con 4 workers (32 unidades)
```

## Resultado en una frase

Con ruido 0 % el ajuste ODE directo recupera theta **exacto**
(MAE 0.0000): rho, alpha y beta son estructuralmente identificables
con estos datos; **mu no lo es en la práctica** (perfil plano/valle en
26/32 casos, IC95 mediano cubre 63–86 % del rango, sensibilidad ~10×
menor). El fracaso de E1 es del estimador BINN, no del problema.
Ver `PROFILE_REPORT.md`.
