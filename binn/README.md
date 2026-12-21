# BINN mínima — Gemelos Digitales Oncológicos (E1)

Documento Maestro v1.0, congelado 2026-12-05. Implementación mínima en
PyTorch, runnable en CPU. No usa datos reales.

## Archivos

| Archivo | Contenido |
|---------|-----------|
| `models/binn_ensemble.py` | `BINN` (MLP t→[T,E,R] + theta entrenable vía Softplus), `BINNEnsemble` (Deep Ensemble), RHS del ODE en torch, métricas R²/NMAE/SMAPE/RMSE/MAE/PICP/MPIW/ECE y funciones `gsi_from_param_metrics` / `ri_from_r2` (definiciones del Maestro) |
| `train.py` | Entrenamiento por paciente y escenario, guardado de theta, trayectorias y métricas |
| `requirements.txt` | `torch` (CPU), `numpy`, `pandas`, `scipy` |

## Instalación

```bash
# Opción recomendada: venv del proyecto (ya creado en binns-v1/.venv)
python3 -m venv .venv
pip install -r requirements.txt
# Si pip no encuentra torch en PyPI, instalarlo desde el índice CPU:
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
```

## Uso

```bash
cd binn
# Smoke test (rápido, verifica que todo corre sin error):
python train.py --smoke-test
# Un paciente, un escenario (500 épocas por defecto, valor calibrado):
python train.py --scenario scenario_n10_noise00.csv --patient P000 --epochs 500
# Un escenario completo, 32 pacientes (lento; ver protocolo-e1.md):
python train.py --all-patients --scenario scenario_n10_noise00.csv --epochs 500
```

## Hallazgo del piloto — P000, escenario n10_noise00 (10 obs, ruido 0 %)

Theta verdadero: rho=0.410, alpha=0.393, beta=0.131, mu=0.079.
Resultados reales (en `results/pilot_p000_*` y `results/smoke_test`):

| Épocas | Pérdida final | Theta media (rho, alpha, beta, mu) | RMSE trayectoria | PICP (T,E,R) |
|--------|---------------|------------------------------------|------------------|--------------|
| 30 (smoke) | 0.051–0.067 | (0.307, 0.489, 0.102, 0.102) | 0.229 | 0.20, 0.30, 0.60 |
| 500 | 0.0043–0.0047 | (0.419, 0.390, 0.178, 0.104) | 0.041 | 0.00, 0.10, 0.00 |
| 2000 | 0.00079 | (0.963, 0.230, 0.640, 0.102) | 0.014 | 0.00, 0.10, 0.00 |

Lectura: a 500 épocas rho y alpha se recuperan bien (error ≤ 0.01),
beta y mu peor (error ~0.05 y ~0.025). A 2000 épocas la trayectoria
mejora pero theta se desplaza a una solución compensatoria errónea:
la red flexible compensa un theta equivocado y la pérdida baja.
**Por eso el valor por defecto es 500 épocas, no 2000.**
También se corrigió un error real encontrado en el piloto: el lr de
theta era 10× el de la red y hacía divergir theta; ahora es 1×
(`--theta-lr-mult`, por defecto 1.0).

**PICP ≈ 0 en el piloto:** los 5 miembros convergen a casi lo mismo
(theta y red casi idénticos, MPIW ≈ 0.01), así que los intervalos del
95 % son demasiado estrechos. El ensemble, tal como está, no
cuantifica bien la incertidumbre. Es una limitación real de esta
implementación mínima, no un resultado de E1. Para E1, considerar
diversificar miembros (inicialización de theta distinta por miembro,
bootstrap de observaciones) y reportar PICP/MPIW junto a RMSE siempre.

Tiempo medido: 500 épocas × 5 miembros ≈ 40 s por paciente-escenario
en esta CPU; 2000 épocas ≈ 100 s. E1 completo a 500 épocas:
512 ensembles × 40 s ≈ 5.7 h secuenciales (paralelizable por escenario).

## Modelo

- Entrada: `t_norm = t / 30` en [0, 1]. Salida: Softplus → T, E, R ≥ 0.
- MLP: 3 capas ocultas de 64 unidades, Tanh.
- Theta_bio = {rho, alpha, beta, mu}: parámetros entrenables, positivos
  vía Softplus, inicializados en (0.3, 0.5, 0.1, 0.1), centro de los
  rangos de muestreo del dataset.
- Fijos (mismos que el dataset): K=1.0, gamma=1.0, sigma=0.1, c=0.5,
  h=0.5, delta=0.1, kdeg=0.1, kdrug=0.5, u(t)=0 en E1.
- Pérdida: `MSE(datos) + lambda_phys * MSE(residual ODE)`,
  `lambda_phys=1.0` por defecto. El residual se calcula con
  `torch.autograd.grad` (derivada respecto a t, con el factor 1/30 por
  la normalización) en 100 puntos de colocación equiespaciados en [0, 30].
- Optimizador: Adam, lr 1e-3 para la red y para theta (multiplicador
  1.0; ver hallazgo del piloto en este README).
- Deep Ensemble: 5 miembros, semillas base_seed … base_seed+4.
  Limitación: los miembros parten de la misma inicialización de theta
  y convergen a casi lo mismo; ver PICP en el piloto.

## Salidas (por paciente/escenario, en `results/`)

| Archivo | Contenido |
|---------|-----------|
| `theta_inferred.csv` | Una fila por miembro: `member, rho, alpha, beta, mu` |
| `predictions.csv` | Malla t en [0,30] (61 puntos): media y std del ensemble por variable |
| `metrics.json` | Pérdidas, theta media/std, PICP/MPIW (95 %), ECE, RMSE/MAE de trayectoria vs. limpia |

**Regla de uso:** el entrenamiento usa solo `*_obs`. Las métricas de
recuperación paramétrica de E1 (R²/NMAE/SMAPE por parámetro) se calculan
agregando los 32 pacientes de un escenario, no con un solo paciente
(con n=1, R² no es significativo; `train.py` lo marca como diagnóstico).

## Limitaciones conocidas (mínima, no es el modelo final)

- Sin escalado de variables en la pérdida de datos (E llega a ~4.7,
  T a ~0.5): la pérdida está dominada por E. Evaluado en
  `ROOT_CAUSE_FIX.md`: el escalado por variable empeora el RMSE
  denso (A: 0.031 → 0.075) y no cierra el PICP; tampoco con
  lambda_phys=100. No usarlo en E1.
- Sin early stopping ni validación temporal: el protocolo E1 usa
  extrapolación temporal como validación, no implementada aquí.
- El ensemble cuantifica incertidumbre epistémica entre miembros, no
  incertidumbre aleatoria del ruido de observación.
- Penalización de la condición inicial y 1000 épocas: ver
  `ROOT_CAUSE_FIX.md`. La IC con λ=10 fija el error en t=0 pero
  empeora el RMSE global; con λ=1 es un compromiso aceptable. A
  1000 épocas la trayectoria mejora pero theta deriva a una
  solución compensatoria (rho cambia de signo). Default sin cambio:
  A, 500 épocas, sin escalado, lambda_ic=0.
