# ROOT_CAUSE_FIX — Atacar la causa raíz del sesgo de la BINN (piloto)

Fecha: 5 de diciembre de 2026. Maestro v1.0, sin cambios de diseño.
Piloto: pacientes P000–P003, escenarios n10_noise00 y n10_noise10,
500 épocas salvo indicación, 5 miembros por ensemble. Sin datos reales.
No es un resultado de E1: son 96 corridas nuevas en
`results/root_cause/` (64 principales + 32 de sensibilidad) más 19
baselines reutilizados (A y C de UQ_FIX / CONFORMAL_CALIBRATION y
C_tlr3/tlr5 de P000). Total: 115 filas en `results/root_cause/summary.csv`.

## 1. Pregunta

El informe de calibración conformal concluyó que el error es sesgo
sistemático, no ruido: la red no ajusta la condición inicial
(T(0) predicho 0.22 vs 0.10 real en P000/A) y el std del ensemble no
mide el error. ¿Atacar la causa raíz — (a) penalizar la condición
inicial, (b) escalar la pérdida por variable, (c) más épocas / mayor
lr de theta para C — arregla la incertidumbre sin romper la
recuperación de parámetros?

## 2. Método

### 2.1 Correcciones implementadas (`train.py`, nuevas opciones, defaults sin cambio)

- **(a) Penalización de la condición inicial** — `--lambda-ic` (def. 0.0):
  `loss_ic = media((pred(t=0) − Y0)^2)`, Y0 = (T0, E0, R0) = (0.1, 0.2, 0.0)
  conocidos. Pérdida total = loss_data + lambda_phys·loss_phys +
  lambda_ic·loss_ic. Probado con lambda_ic = 10.0 y, como sensibilidad,
  1.0. Nota: t=0 ya es un punto de observación, así que la penalización
  no añade información nueva: solo le da más peso a ese punto.
- **(b) Escalado por variable en la pérdida de datos** — `--scale-data`:
  `loss_data = media_v[ media_t( ((pred−obs)/scale_v)^2 ) ]`, con
  `scale_v = std(y_obs[:, v])` por paciente-escenario, piso 0.05.
  Escalas típicas medidas: T ≈ 0.08, E ≈ 0.6, R ≈ 0.05 — es decir,
  el escalado multiplica el peso de T y R por ~50–150× respecto al
  MSE sin escalar. Como sensibilidad se probó además
  `--lambda-phys 100` junto con el escalado, para reequilibrar la
  pérdida física frente a la pérdida escalada.
- **(c) Más épocas / mayor lr de theta para C** — `--epochs 1000` y
  `--theta-lr-mult 3/5`. Los runs C_tlr3/tlr5 (500 épocas, P000) ya
  existían en `results/uq_fix/` de un experimento previo no
  documentado en UQ_FIX.md; se reutilizan aquí como evidencia, no se
  re-corrieron. A 1000 épocas se probó C_1000 y C_IC_scale_1000.

### 2.2 Métricas nuevas

Además de las métricas existentes (PICP/MPIW/ECE en los 10 puntos
observados, RMSE vs. limpia en esos puntos), se añaden en
`metrics.json`: `ic_pred_t0` / `ic_error_t0` (predicción media en
t=0 menos Y0, por variable) y métricas **densas** sobre la malla de
61 puntos vs. la trayectoria limpia interpolada (`picp_dense`,
`mpiw_dense`, `rmse_dense`, `ece_dense`), con pasos de PICP de 1/61
en vez de 1/10. Para los baselines, el error IC y las métricas densas
se recomputaron desde su `predictions.csv` con los mismos cálculos
(`aggregate_root_cause.py`).

### 2.3 Comandos

```bash
cd binn
python run_root_cause.py --workers 3   # 96 corridas, ~11 min en 3 workers
python aggregate_root_cause.py         # summary.csv / summary_by_config.csv
# Ejemplo de una corrida:
python train.py --scenario scenario_n10_noise00.csv --patient P000 \
  --epochs 500 --theta-init-mode sampled --bootstrap --lambda-ic 10 \
  --variant C_IC --out-dir results/root_cause/C_IC/P000_scenario_n10_noise00
```

Interrupción real durante la corrida: un reinicio del runtime cortó
el driver de sensibilidad con 30/32 corridas hechas; se verificó por
archivo (94 `metrics.json`, 0 FAIL) y se re-ejecutó el driver, que
salta las corridas ya hechas y completó las 2 restantes (P003 de
C_scale_phys100). Total final: 96 corridas, 0 fallidas.

## 3. Resultados medidos

Medias sobre P000–P003. `err_*_abs` = media del |error| de la media
del ensemble vs. verdadero. PICP denso = cobertura media (T,E,R) en
la malla de 61 puntos. Baselines: A y C (UQ_FIX / CONFORMAL).

### 3.1 Tabla agregada, ruido 0 %

| Config | err_rho | err_alpha | err_beta | err_mu | rmse_dense | picp_dense | mpiw_dense | ece_dense | \|IC_T\| | \|IC_E\| |
|--------|---------|-----------|----------|--------|------------|------------|------------|-----------|---------|---------|
| A | 0.053 | 0.056 | 0.065 | 0.065 | 0.031 | 0.087 | 0.009 | — | 0.102 | 0.065 |
| A_IC (λ=10) | 0.053 | 0.067 | 0.046 | 0.069 | 0.071 | 0.101 | 0.020 | 0.456 | 0.003 | 0.002 |
| A_IC1 (λ=1) | 0.062 | 0.063 | 0.056 | 0.064 | 0.038 | 0.118 | 0.015 | 0.456 | 0.022 | 0.011 |
| A_scale | 0.062 | 0.056 | 0.047 | 0.064 | 0.075 | 0.187 | 0.056 | 0.446 | 0.083 | 0.202 |
| A_IC_scale | 0.069 | 0.064 | 0.054 | 0.064 | 0.058 | 0.201 | 0.046 | 0.438 | 0.058 | 0.013 |
| A_scale_phys100 | 0.061 | 0.057 | 0.043 | 0.065 | 0.114 | 0.048 | 0.025 | 0.482 | 0.082 | 0.342 |
| C | 0.070 | 0.069 | 0.023 | 0.058 | 0.043 | 0.596 | 0.096 | — | 0.100 | 0.074 |
| C_IC (λ=10) | 0.085 | 0.077 | 0.017 | 0.062 | 0.083 | 0.299 | 0.089 | 0.382 | 0.003 | 0.002 |
| C_IC1 (λ=1) | 0.073 | 0.069 | 0.018 | 0.058 | 0.052 | 0.425 | 0.085 | 0.342 | 0.020 | 0.010 |
| C_scale | 0.068 | 0.069 | 0.018 | 0.058 | 0.090 | 0.503 | 0.160 | 0.323 | 0.095 | 0.208 |
| C_IC_scale | 0.074 | 0.071 | 0.019 | 0.057 | 0.081 | 0.477 | 0.145 | 0.326 | 0.060 | 0.017 |
| C_scale_phys100 | 0.083 | 0.070 | 0.018 | 0.059 | 0.117 | 0.353 | 0.120 | 0.369 | 0.087 | 0.317 |
| C_1000 | 0.093 | 0.101 | 0.133 | 0.057 | 0.034 | 0.731 | 0.088 | 0.206 | 0.068 | 0.056 |
| C_IC_scale_1000 | 0.093 | 0.126 | 0.122 | 0.049 | 0.039 | 0.758 | 0.091 | 0.193 | 0.022 | 0.005 |
| C_tlr3 (P000) | 0.158 | 0.110 | 0.246 | 0.015 | 0.045 | 0.650 | 0.111 | — | 0.106 | 0.067 |
| C_tlr5 (P000) | 0.332 | 0.149 | 0.476 | 0.020 | 0.044 | 0.612 | 0.105 | — | 0.088 | 0.055 |

### 3.2 Tabla agregada, ruido 10 %

| Config | err_rho | err_alpha | err_beta | err_mu | rmse_dense | picp_dense | mpiw_dense | ece_dense | \|IC_T\| | \|IC_E\| |
|--------|---------|-----------|----------|--------|------------|------------|------------|-----------|---------|---------|
| A | 0.049 | 0.060 | 0.062 | 0.065 | 0.053 | 0.079 | 0.014 | — | 0.100 | 0.147 |
| A_IC (λ=10) | 0.054 | 0.067 | 0.046 | 0.068 | 0.075 | 0.126 | 0.021 | 0.448 | 0.003 | 0.003 |
| A_IC1 (λ=1) | 0.062 | 0.066 | 0.055 | 0.064 | 0.054 | 0.070 | 0.016 | 0.473 | 0.023 | 0.021 |
| A_scale | 0.060 | 0.055 | 0.044 | 0.065 | 0.096 | 0.072 | 0.047 | 0.475 | 0.084 | 0.282 |
| A_scale_phys100 | 0.059 | 0.057 | 0.040 | 0.065 | 0.119 | 0.041 | 0.024 | 0.485 | 0.079 | 0.399 |
| C | 0.071 | 0.071 | 0.022 | 0.058 | 0.071 | 0.628 | 0.198 | — | 0.099 | 0.140 |
| C_IC (λ=10) | 0.085 | 0.077 | 0.018 | 0.062 | 0.096 | 0.428 | 0.163 | 0.321 | 0.003 | 0.004 |
| C_IC1 (λ=1) | 0.073 | 0.072 | 0.017 | 0.058 | 0.073 | 0.551 | 0.183 | 0.248 | 0.019 | 0.024 |
| C_1000 | 0.076 | 0.106 | 0.122 | 0.057 | 0.070 | 0.689 | 0.201 | 0.178 | 0.063 | 0.147 |
| C_IC_scale_1000 | 0.088 | 0.130 | 0.119 | 0.049 | 0.066 | 0.721 | 0.180 | 0.175 | 0.024 | 0.014 |

(ece_dense de los baselines A/C es NaN: sus `metrics.json` viejos no
la traían y la agregación no la recomputó para ellos; el ECE de los
10 puntos observados sí está en sus archivos originales.)

### 3.3 Por paciente (ruido 0 %, lo que decide el veredicto)

- **Error IC, A:** T = [+0.118, +0.067, +0.105, +0.118] en
  P000–P003 (siempre positivo: la red predice T(0) ≈ 0.2 en vez de
  0.1 en los 4 pacientes). **A_IC:** [0.003, 0.001, 0.002, 0.005].
  **A_IC1:** ≈ 0.02. La penalización sí arregla el síntoma, en
  todos los pacientes, no solo en P000.
- **Pero el RMSE denso empeora en los 4 pacientes con A_IC:**
  [0.081, 0.044, 0.065, 0.093] vs. A [0.035, 0.022, 0.031, 0.036].
  Con λ=1, [0.038, ~0.03, ~0.04, ~0.05] (tabla completa en
  summary.csv): casi todo el daño desaparece, pero también gran
  parte de la mejora de IC no se necesita.
- **C_1000, error de rho por paciente:** [+0.084, +0.148, +0.026,
  +0.114] vs. C [−0.085, +0.016, −0.131, −0.049]. El signo se
  invierte en 3 de 4 pacientes y beta empeora en los 4
  (C_1000: [+0.126, +0.097, +0.126, +0.183] vs. C:
  [+0.006, +0.004, +0.012, +0.071]). Es la misma deriva
  compensatoria que a 2000 épocas en P000, ahora confirmada en
  los 4 pacientes: a más épocas, mejor trayectoria, peor theta.
- **Dispersión del ensemble (theta_std de rho, ruido 0 %):**
  A 0.009, A_IC 0.007, C 0.141, C_1000 0.186. Ninguna corrección
  cambia el orden de magnitud: A sigue colapsado, C sigue disperso
  por su inicialización.

## 4. Lectura: por qué pasa esto

1. **(a) La penalización de IC arregla el síntoma y rompe el
   ajuste global.** Con λ=10, el error IC cae ×35 (T: 0.102 →
   0.003), pero la pérdida final de datos sube de 0.0015 (A) a
   0.0054 (A_IC): el optimizador sacrifica el ajuste de los datos
   para clavar un solo punto. El RMSE denso empeora en las tres
   variables y en ventana temprana Y tardía (P000/A_IC: T
   0.079 vs. 0.037, E 0.086 vs. 0.026, R 0.079 vs. 0.041; temprano
   y tardío por igual). La salida de la MLP en t=0 está acoplada a
   toda su forma: forzarla con un peso alto deforma la curva
   entera. Con λ=1 el daño casi desaparece (RMSE 0.038 vs. 0.031)
   y el error IC queda en 0.022, pero el PICP denso sigue en
   ~0.12 y rho no mejora (0.062 vs. 0.053). Conclusión: el sesgo
   de IC no era la causa; era el síntoma visible de una media
   sesgada en toda la trayectoria.
2. **(b) El escalado empeora todo, en cualquier balance.**
   A_scale: RMSE denso 0.031 → 0.075, PICP denso 0.087 → 0.187
   (mejora cosmética, lejos de 0.95), theta igual o peor.
   Mecanismo: al escalar, la pérdida de datos crece ~50–150× y
   lambda_phys=1 se vuelve despreciable — la física deja de
   regularizar. Rebalancear con lambda_phys=100 es peor aún
   (RMSE 0.114, PICP 0.048): ahora manda la física con un theta
   equivocado y se sacrifica el ajuste a los datos. El MSE sin
   escalar ya estaba aproximadamente balanceado para este problema;
   E domina la pérdida, pero E también es la variable con más
   información (rango 0.2–4.7 frente a T 0–0.5).
3. **(c) Más épocas: mejor trayectoria y cobertura, peor theta.**
   C_1000: RMSE denso 0.043 → 0.034, PICP denso 0.60 → 0.73,
   ECE denso 0.21, pero rho pasa de −0.062 a +0.093 (signo
   invertido), beta de 0.023 a 0.133 y alpha de 0.069 a 0.101.
   C_IC_scale_1000 tiene el mejor PICP denso medido (0.76) y el
   peor theta (alpha 0.126, beta 0.122). Mayor lr de theta es
   catastrófico: C_tlr3 rho +0.158 y beta +0.246; C_tlr5 rho
   +0.332 y beta +0.476, con PICP igual que C. Con 10
   observaciones, theta está débilmente identificado: hay
   (theta, trayectoria) compensatorios que ajustan igual de bien
   los datos, y entrenar más encuentra esos atajos.
4. **Ninguna configuración mejora theta Y PICP a la vez.**
   Mejor rho: A (0.053). Mejor PICP denso: C_IC_scale_1000
   (0.758) con rho 0.093 y alpha 0.126. El trueque es estructural,
   no de hiperparámetros: lo que mejora el ajuste (más épocas)
   empeora la identificación, y lo que constriñe el modelo (IC,
   escalado) empeora el ajuste.

## 5. Veredicto

**Ninguna de las tres correcciones arregla la incertidumbre sin
romper la recuperación de parámetros. El default no cambia: A sigue
siendo el default para parámetros.**

- La penalización de IC es la única que cumple lo que promete
  (error IC ≈ 0), pero no es la causa raíz: no mejora ni theta,
  ni RMSE, ni PICP. Con λ=1 es un compromiso aceptable y
  documentado — error IC ×5 mejor con RMSE 0.031 → 0.038 y rho
  0.053 → 0.062 — si en la tesis importa reportar la condición
  inicial bien ajustada. Con λ=10 no se recomienda.
- El escalado por variable no se recomienda en ninguna de sus
  formas probadas (solo, con IC, o con lambda_phys=100).
- 1000 épocas no se recomienda para recuperar theta. Solo es
  usable como segunda pasada de UQ (trayectoria + cobertura),
  nunca para reportar theta.
- Mayor lr de theta (3×, 5×) queda descartado: destruye theta
  sin mejorar cobertura.

## 6. Recomendación concreta para E1

1. **E1 principal con A** (default actual, 500 épocas) para
   R²/NMAE/SMAPE y GSI/RI. Opcional y documentado: A_IC1
   (lambda_ic=1.0) como variante secundaria si se quiere mostrar
   la condición inicial bien ajustada; no mezclar sus theta con
   los de A.
2. **Segunda pasada de UQ con C (500 épocas)** para PICP/MPIW/ECE,
   como ya se recomendó en UQ_FIX. Opcional: C_1000 como tercera
   pasada solo de trayectoria/cobertura (PICP denso ~0.71, ECE
   ~0.19), etiquetada como tal y sin reportar su theta.
3. **No usar** escalado, lambda_phys=100, theta-lr > 1, ni
   1000 épocas para theta. No promediar A y C.
4. **No interpretar el PICP de E1 como 0.95:** ni la mejor
   variante medida llega a 0.76 denso. Si se reporta PICP, que
   sea con el conformal agrupado de CONFORMAL_CALIBRATION.md
   encima de C, y reportando también el score absoluto.

## 7. Pendientes (no probados, no afirmados)

- **Imponer la IC por construcción** en vez de penalizarla:
  `y(t) = Y0 + t · net(t)` (o `t_norm`), que garantiza IC exacta
  sin un término de pérdida que compita con los datos. Es la
  versión que sí podría arreglar el síntoma sin romper el ajuste.
- Escalado por variable **en la pérdida física** (no en la de
  datos) o normalización de las variables a [0,1] antes de
  entrenar, con lambda_phys reequilibrado desde cero.
- Early stopping por estabilidad de theta, o anclar theta con un
  prior (MAP) en vez de dejarlo libre.
- Ver si n=20 observaciones mejora la identificabilidad: el
  factorial de E1 lo mostrará (n5 vs. n20), sin necesidad de un
  piloto aparte.
- Conformal sobre C_1000 (no probado): podría acercar el PICP
  a 0.95 sobre la mejor cobertura medida.

## 8. Cambios de código (esta tarea)

- `train.py`: `--lambda-ic` (def. 0.0), `--scale-data` (def.
  apagado), métricas nuevas `ic_pred_t0`, `ic_error_t0`,
  `picp_dense_*`, `mpiw_dense_*`, `rmse_dense_vs_clean`,
  `ece_dense` (desde `trajectories_clean.csv`). Sin estas
  opciones el comportamiento es idéntico al original: el smoke
  test reproduce los valores originales (theta media, PICP
  0.20/0.30/0.60, RMSE 0.229).
- `run_root_cause.py`: driver de las 96 corridas (reanudable:
  salta las que ya tienen `metrics.json`), 3 workers.
- `aggregate_root_cause.py`: agrega `summary.csv`,
  `summary.json`, `summary_by_config.csv`; recomputa IC y
  métricas densas de los baselines desde su `predictions.csv`.
- `binn/README.md`: actualizada la limitación sobre escalado
  (ahora evaluado: empeora) y añadido el puntero a este informe.
