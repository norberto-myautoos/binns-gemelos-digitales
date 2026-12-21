# UQ_FIX — Arreglo del colapso del Deep Ensemble (piloto P000)

Fecha: 5 de diciembre de 2026. Maestro v1.0, sin cambios de diseño.
Solo P000, 500 épocas, 5 miembros por variante. Sin datos reales.
No es un resultado de E1: es un piloto con n=1 paciente y 10 observaciones
por escenario, así que cada PICP salta en pasos de 0.10 (un punto = 0.10).

## Problema

Baseline (A): los 5 miembros parten del mismo theta inicial
(0.3, 0.5, 0.1, 0.1) y convergen a casi lo mismo. Theta std de rho
≈ 0.011, MPIW ≈ 0.01, PICP ≈ 0. La dispersión del ensemble no es
incertidumbre, es ausencia de diversidad.

Theta verdadero P000: rho=0.410, alpha=0.393, beta=0.131, mu=0.079.

## Variantes probadas

- **A — Baseline:** theta inicial centrado para todos, sin bootstrap,
  lambda_phys=1.0 para todos.
- **B — Theta inicial muestreado:** cada miembro parte de un theta
  log-uniforme en los rangos del dataset (rho [0.1,0.5], alpha [0.1,1.0],
  beta [0.01,0.2], mu [0.01,0.2]), `np.random.default_rng(42)`, mismos
  inits en los dos escenarios. Opción `--theta-init-mode sampled`
  (por defecto `center`, no rompe la interfaz).
- **C — B + bootstrap:** cada miembro entrena con una muestra con
  reemplazo de las 10 observaciones (mismo n), rng por miembro
  `default_rng(base_seed+5000+i)`. Opción `--bootstrap`.
- **D — C + lambda_phys por miembro:** ciclo [0.5, 1.0, 2.0, 0.5, 1.0].
  Opción `--lambda-phys-cycle 0.5,1.0,2.0`. Se probó porque B/C mejoran
  PICP pero empeoran rho (ver abajo).

Comandos (ejemplo, variante C, ruido 10%):

```bash
cd binn
python train.py \
  --scenario scenario_n10_noise10.csv --patient P000 --epochs 500 \
  --theta-init-mode sampled --bootstrap \
  --variant C_sampled_bootstrap --out-dir results/uq_fix/C_n10_noise10
```

## Tabla comparativa (P000, 500 épocas, 5 miembros)

PICP medio = promedio de PICP(T,E,R). Pérdida final = rango entre miembros.

| Variante | Escenario | PICP (T,E,R) | PICP medio | MPIW (T,E,R) | RMSE tray. | ECE | Theta media (rho, alpha, beta, mu) | Error rho | Pérdida final |
|----------|-----------|--------------|------------|--------------|------------|-----|-------------------------------------|-----------|---------------|
| A | n10_noise00 | 0.00 / 0.10 / 0.00 | 0.03 | 0.011 / 0.010 / 0.010 | 0.0409 | 0.496 | (0.419, 0.390, 0.178, 0.104) | +0.009 | 0.0043–0.0047 |
| A | n10_noise10 | 0.10 / 0.00 / 0.00 | 0.03 | 0.019 / 0.017 / 0.013 | 0.0548 | 0.496 | (0.427, 0.382, 0.181, 0.104) | +0.017 | 0.0076–0.0081 |
| B | n10_noise00 | 0.50 / 0.20 / 0.00 | 0.23 | 0.057 / 0.023 / 0.018 | 0.0420 | 0.441 | (0.322, 0.373, 0.141, 0.089) | −0.088 | 0.0032–0.0080 |
| B | n10_noise10 | 0.60 / 0.10 / 0.20 | 0.30 | 0.065 / 0.027 / 0.023 | 0.0545 | 0.359 | (0.328, 0.367, 0.144, 0.089) | −0.082 | 0.0062–0.0122 |
| C | n10_noise00 | 0.70 / 0.80 / 0.40 | 0.63 | 0.106 / 0.194 / 0.068 | 0.0536 | 0.281 | (0.324, 0.372, 0.136, 0.089) | −0.086 | 0.0032–0.0073 |
| C | n10_noise10 | 0.70 / 1.00 / 0.30 | 0.67 | 0.098 / 0.466 / 0.058 | 0.0578 | 0.211 | (0.327, 0.367, 0.138, 0.089) | −0.083 | 0.0045–0.0117 |
| D | n10_noise00 | 0.60 / 1.00 / 0.50 | 0.70 | 0.108 / 0.205 / 0.074 | 0.0541 | 0.285 | (0.323, 0.373, 0.136, 0.089) | −0.087 | 0.0022–0.0081 |
| D | n10_noise10 | 0.80 / 0.90 / 0.30 | 0.67 | 0.105 / 0.494 / 0.063 | 0.0566 | 0.200 | (0.327, 0.368, 0.138, 0.089) | −0.083 | 0.0032–0.0117 |

Errores completos de theta media vs. verdadero (rho, alpha, beta, mu):
- A noise00: (+0.009, −0.003, +0.047, +0.025); A noise10: (+0.017, −0.011, +0.050, +0.025)
- B noise00: (−0.088, −0.020, +0.010, +0.010); B noise10: (−0.082, −0.026, +0.013, +0.010)
- C noise00: (−0.086, −0.021, +0.005, +0.010); C noise10: (−0.083, −0.026, +0.007, +0.010)
- D noise00: (−0.087, −0.020, +0.005, +0.010); D noise10: (−0.083, −0.025, +0.007, +0.010)

Resultados en `results/uq_fix/<variante>_<escenario>/`
(`theta_inferred.csv`, `predictions.csv`, `metrics.json`).

## Lectura: por qué pasa esto

1. **La dispersión de B/C/D es, en gran parte, dispersión inicial
   congelada, no incertidumbre aprendida.** Con 500 épocas, theta se
   mueve poco desde su inicio (a 30 épocas casi no se mueve; a 500
   épocas los miembros quedan lejos de su punto de partida, pero sin
   converger entre sí). La media de los inits muestreados de rho es
   0.223 y la media final es 0.324, a medio camino del verdadero 0.410.
   Por eso rho queda sesgado a la baja en B/C/D, mientras en A —cuyo
   inicio centrado 0.3 está cerca del verdadero— rho se recupera bien.
   En cambio beta y mu mejoran con B/C/D (error de beta de +0.047 a
   +0.005, mu de +0.025 a +0.010).
2. **C sí arregla gran parte del colapso de cobertura, pero no lo
   cierra.** PICP medio pasa de 0.03 (A) a 0.65 (C) y ECE de 0.50 a
   ~0.24, a costa de RMSE +31% en ruido 0% (0.041 → 0.054) y +5% en
   ruido 10%, y del sesgo de rho ya dicho. R sigue siendo la variable
   peor cubierta (PICP 0.30–0.50 en C/D); E en ruido 10% llega a 1.00
   pero con MPIW 0.47–0.49, es decir, intervalo ancho.
3. **D no aporta nada sobre C.** Mismos theta, mismo RMSE, mismo PICP
   medio (0.70 vs. 0.63 en ruido 0% es un punto de 10 observaciones;
   0.67 vs. 0.67 en ruido 10%). Variar lambda_phys por miembro no
   diversifica más. No usar D.

## Veredicto

**Ninguna variante gana claramente. No hay cambio de default.**

- C es la mejor para incertidumbre (PICP/ECE), A es la mejor para
  recuperación de rho y trayectoria. Es un trueque, no una victoria.
- Por eso `binn/README.md` no se actualiza: el default sigue siendo
  A (theta centrado, sin bootstrap, lambda_phys=1.0, 500 épocas).

## Recomendación concreta para E1

1. **E1 principal con A** (default actual) para las métricas de
   recuperación paramétrica (R²/NMAE/SMAPE) y GSI/RI: es la variante
   que recupera rho.
2. **Correr C en paralelo, como segunda pasada de UQ**, solo para
   reportar PICP/MPIW/ECE, etiquetada como variante de incertidumbre,
   no como la corrida de theta. No mezclar: no promediar A y C.
3. **No interpretar PICP de E1 sin calibración.** Antes de E1
   completo, el siguiente paso es calibración conformal (split
   conformal sobre puntos temporales o pacientes reservados) encima
   del ensemble, o bien probar si más épocas / mayor lr de theta
   cierran el sesgo de rho de la variante C manteniendo su cobertura.
   Esos son experimentos pendientes, sin resultados todavía; no se
   afirma aquí que funcionen.
4. **No usar D** en E1: no mejora nada sobre C.

## Cambios de código (esta tarea)

- `models/binn_ensemble.py`: `sample_theta_init(rng)` (log-uniforme en
  `THETA_RANGES`), `BINN(..., theta_init=...)`,
  `BINNEnsemble(..., theta_init_mode, theta_init_seed)`.
- `train.py`: `--theta-init-mode {center,sampled}` (def. `center`),
  `--theta-init-seed` (def. 42), `--bootstrap`,
  `--lambda-phys-cycle` (p. ej. `0.5,1.0,2.0`), `--variant`.
  `metrics.json` guarda variante, inits por miembro, índices de
  bootstrap por miembro y lambdas por miembro. La interfaz anterior
  sigue funcionando igual sin estas opciones.
- `results/smoke_test/` se re-ejecutó al final en su forma original
  para dejarlo como estaba (pérdida 0.051–0.067, PICP 0.20/0.30/0.60,
  RMSE 0.229).
