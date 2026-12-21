# Brazo two-stage — E2 (antes del benchmarking)

Fecha: 6 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Sigue a `../failure/WHY_BINN_FAILS.md` §8.2.1, donde el two-stage quedó
como candidato principal: separar los dos trabajos — la red interpola,
el ODE identifica — para localizar si el fallo de la BINN conjunta está
en el entrenamiento conjunto o en la interpolación de la red.
Sin datos reales. No es E1 de nuevo ni E3.

## 0. Resumen ejecutivo

**El two-stage rescata un solo parámetro: β. No rescata ρ, α ni μ.**

- **β pasa el control:** R² 0.87–0.91 sin ruido y 0.75–0.85 con ruido
  10 % (equi), MAE 0.011–0.019, frente a R² −2.5 y MAE 0.073 de la BINN
  conjunta. La separación red → ODE sí arregla β: su fallo era del
  entrenamiento conjunto.
- **ρ y α no se rescatan:** R² −0.71…0.09 sin ruido, MAE ρ 0.12–0.13,
  α 0.17–0.20 — iguales o peores que la BINN conjunta (MAE ρ 0.096,
  α 0.189). Con μ fijado en 0.105 mejoran algo (α R² 0.26–0.33,
  ρ R² −0.07…0.02 sin ruido; GSI 0.55–0.57), pero quedan muy lejos del
  ODE directo (R² = 1.000 sin ruido).
- **μ sigue sin identificarse:** R² −1.7…−4.6, y cae en el borde del
  rango (0.001 o 0.5) en 91 de 192 ajustes (47 %), también sin ruido
  (22/32 en n10, 20/32 en n20).
- **El fallo está en la interpolación de la red (etapa 1), no en el
  ajuste ODE (etapa 2):** el control — mismo ajuste ODE sobre la
  trayectoria limpia densa verdadera — recupera θ con error máximo
  4·10⁻⁸ (GSI 1.000 en los 6 escenarios). La red interpola con RMSE
  denso de solo 0.023 sin ruido (equi), y aun así ρ/α salen mal. El
  error de interpolación no es grande: es **estructurado** (la red
  deforma la forma de la trayectoria de manera compatible con un θ
  equivocado). Prueba: la correlación entre RMSE denso de la red y
  error |θ| es incluso negativa en equi (ρ −0.5, α −0.6): menos error
  de interpolación no da mejor θ.
- **Diseño `early`: catastrófico para el two-stage.** La red
  extrapola en el hueco t ∈ (8, 15]: RMSE denso 0.12–0.13 (×5–6 vs.
  equi), GSI 0.21–0.29. El diseño que más ayuda al ODE directo es el
  que más destruye la etapa de red. No usar `early` con redes.
- **Veredicto:** el two-stage **no rescata la inferencia de θ** como
  método general. Confirma que el fallo de la BINN conjunta tiene dos
  capas: una de entrenamiento conjunto (β, rescatable) y otra de
  interpolación (ρ/α/μ, no rescatable con esta red). El mejor
  candidato de la familia BINN es two-stage con μ fijado (GSI
  0.55–0.57 sin ruido; con ruido 10 % empata al ODE directo,
  0.47–0.53 vs. 0.46–0.53), pero a ruido 0 % sigue muy lejos del ODE
  directo (1.000). **No benchmarkear la BINN conjunta en θ; si se
  benchmarkea algo, que sea two-stage con μ fijado, y solo como
  candidato secundario.**

## 1. Diseño y decisiones

### 1.1 Método

- **Etapa 1 — red solo con datos:** MLP t→[T,E,R] idéntica a E1
  (3×64, Tanh, Softplus), variante A, ensemble de 5 miembros,
  500 épocas, lr 1e-3, **λ_phys = 0** (sin física, sin θ libre).
  Reutiliza `binn/train.py::train_member` y `evaluate_ensemble` sin
  modificar `train.py`. Con λ = 0 el gradiente de θ es cero: θ queda
  en su inicio (0.3, 0.5, 0.1, 0.1) y se guarda pero no se interpreta.
- **Etapa 2 — mínimos cuadrados ODE sobre la trayectoria densa de la
  red:** malla de 61 puntos en [0, 30] (la misma de E1 para RMSE
  denso), media del ensemble como target. Reutiliza
  `e2/ode_baseline/fit_ode.py::solve_theta`, los 4 inicios
  deterministas y los bounds (ρ [0.01, 1.0], α [0.01, 2.0],
  β [0.001, 0.5], μ [0.001, 0.5]), `least_squares` trf, SSE crudo
  sin ponderar.
- **Variantes de etapa 2** (mismo target denso, sin reentrenar):
  `free` (θ libre, 4 parámetros) y `mu_fixed` (μ fijado en 0.105,
  centro del rango y valor de colapso de E1; se ajustan ρ/α/β).
- **Control `true_dense`:** mismo ajuste ODE sobre la trayectoria
  limpia densa verdadera (61 puntos, de `trajectories_clean.csv`).
  Mide el techo del ajuste ODE y separa el error de interpolación
  (etapa 1) del error de ajuste (etapa 2).
- **Comparadores** en las mismas condiciones (mismos pacientes y
  escenarios): BINN conjunta A de E1 (`binn/results/e1/`,
  θ libre, λ = 1) y ODE directo sobre los puntos observados de E2
  (`e2/ode_baseline/`, y `e2/sampling/sampling_fits.csv` para
  `early`). Métricas del Maestro v1.0 (`binn_ensemble`: R², NMAE
  con rango verdadero del conjunto, SMAPE, MAE, GSI).

### 1.2 Escenarios

| Clave | Observaciones | Ruido | Fuente |
|---|---|---|---|
| equi_n10_noise00 | 10, equiespaciadas | 0 % | `dataset/data/scenario_n10_noise00.csv` |
| equi_n10_noise10 | 10, equiespaciadas | 10 % | `scenario_n10_noise10.csv` |
| equi_n20_noise00 | 20, equiespaciadas | 0 % | `scenario_n20_noise00.csv` |
| equi_n20_noise10 | 20, equiespaciadas | 10 % | `scenario_n20_noise10.csv` |
| early_n10_noise00 | 10, t = 0…8, 15 | 0 % | `e2/sampling/designs.csv`, diseño `early` |
| early_n10_noise10 | 10, t = 0…8, 15 | 10 % | `e2/sampling/designs.csv`, diseño `early` |

Decisión documentada: `early` solo en n10 porque los diseños de
muestreo de E2 solo existen en n10 (t = 0…8, 15). No se inventó un
diseño `early` n20.

### 1.3 Ejecución

- Piloto P000–P007, 6 escenarios, 48 trabajos: 7.2 min, 4 workers.
  El piloto mostró señal clara (β rescatado, ρ/α no, `early` roto),
  así que se extendió a los 32 pacientes en los 6 escenarios, como
  estaba acordado.
- Total: **192 trabajos (6 escenarios × 32 pacientes), 192/192
  correctos, 0 fallos.** Piloto 7.2 min + extensión 23.4 min
  (144 trabajos nuevos) + 1 trabajo previo de verificación.
- Incidencia de cómputo: con 4 workers en paralelo los hilos de
  torch competían (35 % CPU por worker, ~4× más lento). Se fijó
  `torch.set_num_threads(1)` en `twostage.py` y
  `OMP_NUM_THREADS=1` al lanzar; después, ~35–40 s por trabajo.
  El driver es reanudable (omite `stage2.json` existentes).
- Verificación del driver antes del piloto: P000 n10 ruido 0 %,
  control `true_dense` recupera θ con error ≤ 10⁻⁷; en los 192
  trabajos el error máximo del control es 4·10⁻⁸.

## 2. Resultados (32 pacientes)

### 2.1 GSI por método y escenario

| Escenario | BINN conjunta A | ODE directo | two-stage free | two-stage μ fijado | Control true_dense |
|---|---|---|---|---|---|
| equi_n10_noise00 | 0.406 | **1.000** | 0.410 | 0.546 | 1.000 |
| equi_n10_noise10 | 0.407 | 0.463 | 0.399 | 0.469 | 1.000 |
| equi_n20_noise00 | 0.407 | **1.000** | 0.432 | 0.566 | 1.000 |
| equi_n20_noise10 | 0.407 | 0.532 | 0.437 | **0.534** | 1.000 |
| early_n10_noise00 | 0.367¹ | **1.000** | 0.234 | 0.282 | 1.000 |
| early_n10_noise10 | —² | 0.451 | 0.210 | 0.288 | 1.000 |

¹ BINN conjunta `early` ruido 0 %: solo piloto P000–P003 (n = 4),
de `e2/sampling/binn_pilot_summary.csv`; no comparable en n con el
resto de la tabla. ² Sin BINN conjunta `early` con ruido 10 %.

Lectura: sin ruido, el two-stage libre apenas empata a la BINN
conjunta en GSI (0.41–0.43 vs. 0.41) y queda a años luz del ODE
directo (1.000). Con μ fijado sube a 0.55–0.57, el mejor GSI de la
familia BINN medido hasta ahora, pero sigue lejos de 1.000. Con
ruido 10 %, two-stage con μ fijado empata al ODE directo (0.47–0.53
vs. 0.46–0.53): ahí el ODE directo también sufre (su GSI cae de
1.000 a ~0.5), así que el empate no es un rescate, es un techo común
del ruido.

### 2.2 R² por parámetro (equi, 32 pacientes)

| Escenario | Método | ρ | α | β | μ |
|---|---|---|---|---|---|
| n10, 0 % | BINN conjunta A | −0.07 | −0.03 | −2.57 | −0.00 |
| n10, 0 % | ODE directo | 1.00 | 1.00 | 1.00 | 1.00 |
| n10, 0 % | **two-stage free** | −0.71 | 0.02 | **0.87** | −1.93 |
| n10, 0 % | **two-stage μ fijado** | −0.07 | 0.26 | 0.74 | −0.00³ |
| n20, 0 % | BINN conjunta A | −0.06 | −0.03 | −2.52 | −0.01 |
| n20, 0 % | ODE directo | 1.00 | 1.00 | 1.00 | 1.00 |
| n20, 0 % | **two-stage free** | −0.58 | 0.09 | **0.91** | −1.73 |
| n20, 0 % | **two-stage μ fijado** | 0.02 | 0.33 | 0.80 | −0.00³ |
| n10, 10 % | BINN conjunta A | −0.09 | −0.03 | −2.52 | 0.00 |
| n10, 10 % | ODE directo | −2.41 | −2.40 | 0.92 | −2.45 |
| n10, 10 % | **two-stage free** | −1.18 | −0.62 | **0.75** | −2.96 |
| n10, 10 % | **two-stage μ fijado** | −1.28 | −0.46 | 0.64 | −0.00³ |
| n20, 10 % | BINN conjunta A | −0.06 | −0.03 | −2.50 | −0.01 |
| n20, 10 % | ODE directo | −1.28 | −0.88 | 0.95 | −4.14 |
| n20, 10 % | **two-stage free** | −0.90 | −0.46 | **0.85** | −4.57 |
| n20, 10 % | **two-stage μ fijado** | −0.94 | −0.24 | 0.85 | −0.00³ |

³ μ fijado en 0.105: su R² es −0.004 por construcción (predicción
constante, MAE = |μ_verdadero − 0.105| medio = 0.047); no es una
estimación, es una renuncia a estimarlo.

Lectura: **β es el único parámetro rescatado.** En los 4 escenarios
equi, two-stage free tiene β R² 0.75–0.91, mientras la BINN conjunta
tiene −2.5. ρ y α no se rescatan en ningún escenario: R² ≤ 0.09
(free) y ≤ 0.33 (μ fijado, solo α sin ruido). Con ruido 10 %,
ρ/α/μ tienen R² negativo en **todos** los métodos, incluido el ODE
directo: ahí el problema es de identificabilidad con ruido, no del
método (coherente con E2). La diferencia entre métodos con ruido
10 % está en β, y ahí two-stage (0.75–0.85) se acerca al ODE
directo (0.92–0.95) y deja atrás a la BINN conjunta (−2.5).

### 2.3 MAE por parámetro (equi, 32 pacientes)

| Escenario | Método | ρ | α | β | μ |
|---|---|---|---|---|---|
| n10, 0 % | BINN conjunta A | 0.096 | 0.189 | 0.073 | 0.047 |
| n10, 0 % | ODE directo | 0.000 | 0.000 | 0.000 | 0.000 |
| n10, 0 % | **two-stage free** | 0.132 | 0.174 | **0.014** | 0.080 |
| n10, 0 % | **two-stage μ fijado** | 0.099 | 0.137 | 0.021 | 0.047³ |
| n20, 0 % | BINN conjunta A | 0.096 | 0.188 | 0.073 | 0.047 |
| n20, 0 % | ODE directo | 0.000 | 0.000 | 0.000 | 0.000 |
| n20, 0 % | **two-stage free** | 0.127 | 0.168 | **0.011** | 0.078 |
| n20, 0 % | **two-stage μ fijado** | 0.094 | 0.130 | 0.019 | 0.047³ |
| n10, 10 % | BINN conjunta A | 0.097 | 0.190 | 0.073 | 0.047 |
| n10, 10 % | ODE directo | 0.157 | 0.267 | 0.010 | 0.076 |
| n10, 10 % | **two-stage free** | 0.130 | 0.204 | **0.019** | 0.084 |
| n10, 10 % | **two-stage μ fijado** | 0.144 | 0.197 | 0.023 | 0.047³ |
| n20, 10 % | BINN conjunta A | 0.096 | 0.188 | 0.073 | 0.047 |
| n20, 10 % | ODE directo | 0.102 | 0.165 | 0.007 | 0.089 |
| n20, 10 % | **two-stage free** | 0.120 | 0.181 | **0.015** | 0.098 |
| n20, 10 % | **two-stage μ fijado** | 0.118 | 0.162 | 0.014 | 0.047³ |

Lectura en MAE: el two-stage libre **empeora** ρ y μ respecto a la
BINN conjunta sin ruido (ρ 0.13 vs. 0.096; μ 0.08 vs. 0.047) y solo
mejora α levemente (0.17 vs. 0.19). β mejora ×5–6 (0.011–0.014 vs.
0.073). Con μ fijado, ρ/α vuelven al nivel de la BINN conjunta
(ρ 0.094–0.099, α 0.130–0.137) y β queda en 0.019–0.021. Con ruido
10 %, two-stage libre tiene mejor MAE que el ODE directo en ρ/α
(ρ 0.12–0.13 vs. 0.10–0.16; α 0.18–0.20 vs. 0.17–0.27) pero peor en
β/μ; en conjunto empatan en GSI (§2.1). Ningún método rescata
ρ/α/μ con ruido 10 %.

### 2.4 ¿Dónde se pierde la información? (etapa 1 vs. etapa 2)

| Escenario | RMSE denso red (etapa 1) | RMSE denso ODE ajustado (etapa 2, free) | RMSE denso control true_dense |
|---|---|---|---|
| equi_n10_noise00 | 0.0229 | 0.0104 | 0.0000 |
| equi_n10_noise10 | 0.0552 | 0.0318 | 0.0000 |
| equi_n20_noise00 | 0.0230 | 0.0096 | 0.0000 |
| equi_n20_noise10 | 0.0434 | 0.0237 | 0.0000 |
| early_n10_noise00 | 0.1222 | 0.1187 | 0.0000 |
| early_n10_noise10 | 0.1299 | 0.1136 | 0.0000 |

- **La etapa 2 funciona:** el ajuste ODE sobre la trayectoria
  limpia densa es perfecto (error máximo 4·10⁻⁸, GSI 1.000), y el
  ajuste sobre la trayectoria de la red incluso *mejora* su RMSE
  denso (0.023 → 0.010 sin ruido): la etapa 2 suaviza la trayectoria
  de la red hacia la familia ODE. Pero una trayectoria que ajusta
  bien no implica θ correcto: con RMSE denso 0.010, ρ/α/μ siguen
  mal. Ajuste de trayectoria ≠ identificación de parámetros.
- **La etapa 1 es el cuello de botella:** la red interpola con RMSE
  denso 0.023 sin ruido y 0.043–0.055 con ruido 10 % (equi). Ese
  error es pequeño en valor absoluto y aun así destruye ρ/α: el
  profile likelihood de E2 ya mostró que la SSE de la ODE crece de
  0 a 0.43 entre θ verdadero e inferido, así que una deformación
  pequeña de la trayectoria basta para mover θ mucho.
- **El error de la red es estructurado, no de magnitud:** la
  correlación de Pearson entre RMSE denso de la red y error |θ| por
  paciente es **negativa** en equi (ρ −0.52…−0.17, α −0.60…−0.25,
  β −0.39…−0.27, μ −0.43…−0.34). Los pacientes cuya red interpola
  *mejor* no tienen mejor θ; si acaso, peor. Por variable, el error
  denso de la red sin ruido se concentra en T (0.029) y R (0.021),
  no en E (0.013); con ruido 10 % domina E (0.064–0.086). La red
  suaviza el pico de T y la subida de R de forma sistemática, y esa
  deformación es exactamente la que un θ equivocado puede explicar.
- **μ colapsa al borde:** en two-stage free, μ̂ cae en el borde del
  rango (0.001 o 0.5) en 91/192 ajustes (47 %): 22/32 y 20/32 sin
  ruido (n10/n20), 17/32 y 14/32 con ruido 10 %. Es la misma
  no-identificabilidad de E2 (perfiles planos, sensibilidad 15×
  menor), ahora visible como colapso al borde al ajustar sobre la
  trayectoria interpolada.

### 2.5 Diseño `early`: el peor escenario para la red

| Escenario | GSI two-stage free | GSI two-stage μ fijado | GSI ODE directo | RMSE denso red |
|---|---|---|---|---|
| early_n10_noise00 | 0.234 | 0.282 | 1.000 | 0.1222 |
| early_n10_noise10 | 0.210 | 0.288 | 0.451 | 0.1299 |

- R² two-stage free (32 pacientes): ρ −4.72/−3.75, α −2.52/−4.60,
  β 0.27/−0.13, μ −1.57/−6.50. MAE ρ 0.26/0.23, α 0.38/0.40.
- La red no tiene puntos entre t = 8 y t = 15 ni entre 15 y 30, y
  extrapola mal ahí: el error denso se concentra en E (0.19–0.21).
  La etapa 2 no puede arreglarlo (RMSE denso 0.11–0.12 después del
  ajuste). Fijar μ no ayuda (GSI 0.28–0.29).
- Contraste: el ODE directo con `early` es perfecto sin ruido
  (GSI 1.000) y el mejor con ruido 10 % (0.451). El diseño `early`
  maximiza la información *para el ODE*; para la red, la quita
  donde la red más la necesita (la cola de la trayectoria).
  **Regla práctica: diseño de muestreo y método no se eligen por
  separado; `early` + red es una mala combinación.**

### 2.6 El piloto sobreestimó el two-stage (por eso se extendió)

Con 8 pacientes, two-stage free daba GSI 0.50–0.63 y β R² 0.86–0.93
con α R² 0.29–0.53; con 32 pacientes, GSI 0.40–0.44 y α R²
0.02–0.09. La extensión cambió el veredicto de "mejora clara" a
"mejora solo en β". R² con n = 8 es ruidoso, como se advirtió en
WHY_BINN_FAILS.md; todas las conclusiones de este informe usan los
32 pacientes.

## 3. Respuestas a las 4 preguntas

1. **¿Two-stage recupera θ mejor que la BINN conjunta?** Parcial y
   solo en β. β: sí, de forma decisiva (R² −2.5 → 0.75–0.91;
   MAE 0.073 → 0.011–0.019). ρ/α/μ: no (R² ≤ 0.09 sin ruido en
   free; MAE iguales o peores). En GSI global sin ruido, free
   empata (0.41–0.43 vs. 0.41) y μ fijado mejora (0.55–0.57 vs.
   0.41); con ruido 10 %, μ fijado empata al ODE directo.
2. **¿Dónde se pierde la información?** En la etapa 1. El control
   true_dense es perfecto (GSI 1.000, error ≤ 4·10⁻⁸), así que la
   etapa 2 no pierde nada. La red interpola con RMSE denso 0.023
   sin ruido y esa deformación —pequeña pero estructurada, con
   correlación negativa con el error de θ— basta para perder
   ρ/α/μ. La etapa 2 incluso mejora el RMSE denso (0.023 → 0.010)
   sin recuperar θ.
3. **¿β sigue siendo control positivo en two-stage?** Sí, y es el
   único parámetro que lo pasa: R² 0.87–0.91 sin ruido, 0.75–0.85
   con ruido 10 % (equi). En `early` no lo pasa (R² 0.27/−0.13):
   el control también detecta el mal diseño.
4. **¿μ sigue sin identificarse, y fijarlo cambia algo?** Sigue sin
   identificarse: R² negativo y colapso al borde en el 47 % de los
   ajustes libres. Fijarlo en 0.105 **sí cambia algo en two-stage**
   (a diferencia de la BINN conjunta, donde H5 mostró que no
   cambiaba nada): α R² 0.02–0.09 → 0.26–0.33 sin ruido, ρ MAE
   0.13 → 0.09, GSI 0.41–0.43 → 0.55–0.57. Con ruido 10 % la
   ganancia es menor (GSI 0.40–0.44 → 0.47–0.53). Explicación:
   al quitar el parámetro que colapsa al borde, la etapa 2 deja de
   compensar ρ/α contra un μ espurio. Pero fijar μ no rescata
   ρ/α: siguen con R² ≤ 0.33.

## 4. Veredicto y recomendación para el resto de E2

**El two-stage no rescata la inferencia de θ.** Localiza el fallo
con más precisión que WHY_BINN_FAILS.md:

- **Capa 1 — entrenamiento conjunto (rescatable):** β fallaba en la
  BINN conjunta por el acoplamiento red–θ y se recupera al separar
  las etapas. Esta capa ya está explicada y cerrada.
- **Capa 2 — interpolación (no rescatable con esta red):** ρ/α/μ
  fallan también en two-stage, donde no hay entrenamiento conjunto.
  La red MLP, aun con RMSE denso 0.023, produce una trayectoria
  cuya forma es compatible con un θ equivocado. Más datos densos
  (61 puntos) no son más información: son la misma interpolación
  sesgada repetida 61 veces, y el ajuste ODE la cree.

Recomendación:

1. **No benchmarkear la BINN conjunta en recuperación de θ.** El
   resultado ya se conoce (E1 + este informe).
2. **Si se benchmarkea un método de la familia BINN, que sea
   two-stage con μ fijado** (GSI 0.55–0.57 sin ruido, 0.47–0.53
   con ruido 10 %), con β como control obligatorio y diseño
   **equi** (nunca `early` con red). Es el único candidato que
   mejora a la BINN conjunta sin ruido y empata al ODE directo
   con ruido 10 %.
3. **No invertir más en recuperar ρ/α/μ con esta red.** La vía que
   queda por probar —y es la única que ataca la capa 2— es mejorar
   la interpolación misma: imponer la condición inicial por
   construcción y(t) = Y0 + t·net(t) (pendiente desde
   ROOT_CAUSE_FIX.md), o interpolar con un método que respete la
   forma ODE (p. ej. usar la física solo como suavizado de la
   interpolación, no como pérdida conjunta). Sin un piloto que
   demuestre que la interpolación mejora en forma (no solo en
   RMSE), no hay más benchmarking de θ que hacer.
4. **Reportar la BINN en su papel real:** ajuste de trayectoria y
   UQ. La etapa 1 interpola bien (RMSE denso 0.023 sin ruido) y la
   etapa 2 la lleva a 0.010; ese es el valor de la red, no θ.
   En la tesis, E1 + WHY_BINN_FAILS.md + este informe forman el
   resultado negativo con mecanismo explicado en dos capas.

## 5. Limitaciones

- Un solo seed de entrenamiento por configuración (ensembles de 5
  miembros varían la inicialización de la red, no el seed global),
  igual que E1 y WHY_BINN_FAILS.md.
- La etapa 2 usa la media del ensemble como target; no se probó
  ajustar sobre cada miembro por separado ni ponderar por la
  incertidumbre del ensemble.
- La malla densa es de 61 puntos; una malla más fina (301) no
  añadiría información real porque el target seguiría siendo la
  misma interpolación.
- `early` solo existe en n10 en los diseños de E2; no se probó
  `early` n20.
- La correlación negativa entre RMSE denso de la red y error de θ
  (§2.4) se reporta como observada; su mecanismo (sesgo de forma
  vs. magnitud) es una interpretación, no un experimento aparte.

## 6. Archivos

En `e2/twostage/`:

- `TWO_STAGE.md` — este informe.
- `twostage.py` — driver (etapa 1 con `train_member` λ = 0,
  etapa 2 con `solve_theta`/`least_squares` de `fit_ode.py`,
  control true_dense, variantes free/mu_fixed).
- `analyze_twostage.py` — agregación R²/NMAE/SMAPE/MAE/GSI y
  comparadores (BINN conjunta A, ODE directo equi y `early`).
- `diagnose_twostage.py` — diagnósticos de §2.4 (μ en bounds,
  RMSE por variable, correlaciones, exactitud del control).
- `twostage_per_patient.csv` — 192 pacientes × 3 métodos × 4
  parámetros (two-stage free, mu_fixed, control).
- `twostage_per_scenario.csv` — R²/RMSE/MAE/NMAE/SMAPE/GSI por
  método, escenario y parámetro (incluye comparadores).
- `twostage_traj.csv` — RMSE denso etapa 1 / etapa 2 por trabajo.
- `twostage_diagnostics.csv` — diagnósticos por trabajo.
- `twostage_analysis.txt` — salida completa de la agregación.
- `runs/<escenario>/<paciente>/` — 192 trabajos, cada uno con
  `stage1.json` (métricas de la red λ = 0), `stage2.json`
  (ajustes free/mu_fixed/control), `predictions.csv` (malla 61),
  `theta_stage1.csv` (θ sin entrenar, no interpretado).
- `run_pilot.log`, `run_full.log`, `run_meta.json` — registros
  (piloto 48 trabajos, 7.2 min; extensión 144 trabajos, 23.4 min).

Referencias: `../E1_RESULTS.md`, `../E2_IDENTIFIABILITY.md`,
`../failure/WHY_BINN_FAILS.md`, `../../binn/train.py`,
`../ode_baseline/fit_ode.py`, `../sampling/SAMPLING_REPORT.md`.
