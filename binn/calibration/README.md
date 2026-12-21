# Calibración conformal — BINN mínima (antes de E1)

Split conformal prediction encima del ensemble ya entrenado. No
reentrena la red ni toca la media: aprende un factor de ensanchamiento
por variable en un conjunto de calibración reservado.

## Archivos

| Archivo | Contenido |
|---------|-----------|
| `conformal.py` | Librería + CLI: puntos de evaluación, scores, cuantil conformal con corrección de muestra finita, evaluación PICP/MPIW/ECE/RMSE |
| `run_conformal.py` | Driver de los dos diseños: (a) temporal en P000 con ensembles UQ_FIX reutilizados, (b) por pacientes con ensembles entrenados para P001–P003 |
| `../CONFORMAL_CALIBRATION.md` | Informe completo con método, fórmulas, tablas y recomendación para E1 |

## Protocolo anti-fuga (resumen)

- Los 10 puntos de observación del escenario son de entrenamiento y
  nunca entran en calibración ni test.
- Calibración/test: trayectoria limpia densa (301 puntos) evaluada en
  la malla de `predictions.csv` (61 puntos), excluyendo los tiempos de
  entrenamiento (0, 10, 20, 30). y verdadera = trayectoria limpia.
- (a) temporal: calibración t ≤ 15, test t > 15.
- (b) por pacientes: cada paciente tiene su propio ensemble; el
  cuantil se agrupa (pool) con P001+P002 y se aplica a P003.

## Score primario (normalizado)

`s = |y - media| / max(std, 0.001)`, cuantil al 95 % con
`level = ceil((n_cal+1)·0.95)/n_cal`, método `higher`. Intervalo:
`media ± q · max(std, 0.001)`. Score secundario: absoluto
`s = |y - media|`, intervalo `media ± q_abs`.

## Uso

```bash
cd binn
# Una corrida (diseño a, P000, A, ruido 0 %):
../.venv/bin/python calibration/conformal.py \
  --predictions results/uq_fix/A_n10_noise00/predictions.csv \
  --patient P000 --scenario scenario_n10_noise00.csv \
  --out-dir results/conformal/ejemplo
# Todo el piloto (diseños a y b, ~7 min: 12 entrenamientos):
../.venv/bin/python calibration/run_conformal.py
```

Resultados en `results/conformal/` (`summary.csv`, `summary.json` y un
`conformal_metrics.json` por corrida). Veredicto: ver
`../CONFORMAL_CALIBRATION.md`. En corto: el conformal no cierra el
PICP en 0.95 limpiamente — lo sobrepasa en A (0.98–1.00, MPIW ×14–33)
y lo deja corto en C temporal (0.67–0.81 en ruido 0 %); el mejor
compromiso medido es C + conformal agrupado (PICP 0.94–1.00).
