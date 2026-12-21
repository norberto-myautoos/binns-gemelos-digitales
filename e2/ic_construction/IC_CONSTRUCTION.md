# Condición inicial por construcción — E2 (antes del benchmarking)

Fecha: 6 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Sigue a `../twostage/TWO_STAGE.md` §4.3: la única vía que quedaba por
probar para ρ/α/μ era mejorar la interpolación misma, y la candidata
era imponer la condición inicial por construcción, `y(t) = Y0 + t·net(t)`
(pendiente desde `../../binn/ROOT_CAUSE_FIX.md` §7). Sin datos reales.
No es E1 de nuevo ni E3.

## 0. Resumen ejecutivo

**La IC por construcción SÍ mejora la interpolación y rescata θ — pero
solo en la forma bien condicionada (`t_norm`), y sobre todo en el
two-stage. El criterio de éxito pre-registrado se cumple.**

- **Two-stage con IC (`t_norm`, brazo E): el mejor método de la familia
  BINN medido hasta ahora.** Sin ruido, 32 pacientes: GSI 0.649–0.663
  (two-stage sin IC: 0.410–0.432; con μ fijado: 0.546–0.566; ODE
  directo: 1.000). R²: ρ 0.29–0.33 (antes −0.71…−0.58), α 0.58–0.60
  (antes 0.02–0.09), β 0.96 (antes 0.87–0.91), μ 0.20–0.24 (antes
  −1.93…−1.73). Con μ fijado: GSI 0.700–0.703, α R² 0.68–0.70,
  ρ R² 0.45–0.47. Con ruido 10 % empata al ODE directo en GSI
  (0.48–0.51 vs. 0.46–0.53) y β R² 0.91–0.94 (ODE: 0.92–0.95).
- **BINN conjunta con IC (`t_norm`, brazo D): la mejor conjunta medida.**
  GSI 0.571–0.586 en 32 pacientes (E1: 0.406–0.407; control de física
  corregida: 0.459–0.472 en piloto). R² sin ruido: α 0.32–0.33,
  β 0.62–0.63, μ 0.13–0.24, ρ 0.06–0.07. Rescata α/β/μ en la
  conjunta, pero **ρ sigue sin recuperarse en la conjunta** (R² ≈ 0.07).
- **La forma especificada en la tarea, `y = Y0 + t·net(t)` (brazo A/B),
  FALLA por optimización, no por representación.** La conjunta diverge
  (RMSE denso 2.4–3.9, predicciones hasta −24, pérdida final mediana
  94) y el two-stage con esa escala interpola peor que sin IC
  (RMSE denso 0.041 vs. 0.023). La variante `t_norm` representa las
  mismas funciones (net se reescala por 1/30) y entrena bien.
- **Hallazgo secundario, importante: el residual físico de la BINN
  original estaba mal implementado.** `BINN.physics_residual` usa
  `autograd.grad(y, t, ones)` que devuelve la SUMA de las tres
  derivadas, no la derivada por componente. En la solución verdadera
  el residual roto vale 0.072 RMS (el correcto: 1.2·10⁻⁴). Toda la
  física de E1, WHY_BINN_FAILS (H2) y ROOT_CAUSE_FIX se midió con
  ese término defectuoso. Corregir solo la física (brazo C, piloto
  n=8) ya rescata β en la conjunta (R² −5.6 → 0.23, GSI 0.40 → 0.47)
  sin tocar la IC. La conclusión "la física no fija θ" (H2) debe
  revisarse: era cierta para la física rota; con la física correcta,
  la física sí mueve θ, aunque no basta sola.
- **Veredicto: la IC por construcción (forma `t_norm`) vale la pena y
  cambia el candidato para el benchmarking.** El candidato es
  two-stage con IC `t_norm` y μ fijado (GSI 0.70 sin ruido), con β
  como control obligatorio y diseño equi. La conjunta con IC `t_norm`
  es el segundo candidato. No usar la forma `t·net(t)` con lr 1e-3.

## 1. Diseño y decisiones

### 1.1 Implementación (`ic_model.py`, `train.py` sin cambios)

- **IC por construcción:** `y(t) = Y0 + t·net(t)`, Y0 = (0.1, 0.2, 0.0)
  fijo. `y(0) = Y0` exacto (verificado: error 0.0).
- **Salida LIBRE de net(t) (sin Softplus):** las tres variables son no
  monótonas en los datos reales (medido en `trajectories_clean.csv`:
  T sube a ~0.23 y cae a ~0.005; E sube a ~1.8 y cae; R sube a ~0.17 y
  cae). Con Softplus, `y = Y0 + t·net(t)` sería monótona creciente por
  componente y no podría reproducir las caídas. Consecuencia vigilada:
  la salida libre puede dar valores negativos; en D/E el mínimo denso
  es T −0.051/−0.010, R −0.0001/−0.0008 (despreciable frente a los
  rangos 0–0.24 y 0–0.17). En el brazo divergente A llega a −24.
- **Derivada correcta:** `dy/dt = net(t) + t·dnet/dt`, obtenida por
  autograd sobre `y(t)` construido (no sobre `net(t)` directamente).
  Verificada contra diferencias finitas (ver §1.3).
- **Brazos** (500 épocas, 5 miembros, lr 1e-3, mismos seeds que E1):
  - A) `ic_joint`: BINN_IC (`t`), θ libre, λ_phys=1, física correcta.
  - B) `ic_twostage`: BINN_IC (`t`) etapa 1 (λ=0) + ODE denso.
  - C) `fixedphys_joint`: BINN original (Softplus) con física
    CORREGIDA, θ libre, λ=1. Control: separa corregir la física de
    imponer la IC.
  - D) `ic_joint_tnorm`: BINN_IC_TN (`y = Y0 + t_norm·net`), θ libre,
    λ=1, física correcta. Misma clase de funciones que A (net se
    reescala por 1/30); solo cambia el condicionamiento.
  - E) `ic_twostage_tnorm`: BINN_IC_TN etapa 1 (λ=0) + ODE denso.
- **Etapa 2** (B/E): igual que `twostage.py` — `least_squares` sobre la
  malla de 61 puntos, variantes free y mu_fixed=0.105, control
  true_dense. `fit_dense` se copió en `ic_driver.py` (no se importó
  `twostage.py`: su código de nivel de módulo fija hilos de torch y
  chocaba con este driver).
- **Escenarios:** equi n10/n20, ruido 0 %/10 % (diseño equi solo;
  `early` ya se sabe catastrófico con redes, no se repitió).
- **Criterio de éxito fijado antes de ver resultados:** mejora en GSI
  de θ (two-stage o conjunta) de al menos +0.10 en ruido 0 % equi, o
  mejora clara en ρ/α R², sin empeorar el RMSE denso más de un 20 %.
  **Se cumple** (ver §4).

### 1.2 Ejecución

- Piloto P000–P007, 4 escenarios, 5 brazos: 160 trabajos, 160/160
  correctos, 0 fallos, 19.7 min, 4 workers. La señal fue clara (D y E
  ganan; A diverge; B peor que sin IC), así que se extendieron **D y E
  a los 32 pacientes** en los 4 escenarios: 192 trabajos nuevos,
  192/192 correctos, 24.8 min. **Total: 352/352 trabajos, 0 fallos.**
- A/B/C quedan en piloto n=8 (sus veredictos no dependen de n: A
  diverge, B es peor que sin IC, C es solo un control).
- Incidencia: importar `twostage.py` rompía el driver por
  `set_num_interop_threads` doble; se resolvió copiando `fit_dense`.

### 1.3 Verificación del modelo (antes del piloto)

- `y(0) = Y0` exacto en BINN_IC y BINN_IC_TN (error máximo 0.0).
- Derivada autograd vs. diferencias finitas: BINN_IC_TN 2.5·10⁻⁵
  (ruido float32); BINN_IC 0.0068 (dominado por cancelación float32
  con h=10⁻⁴; la derivada es la misma fórmula).
- **Bug del residual físico original** (`binn_ensemble.py`,
  `BINN.physics_residual`): `autograd.grad(y, t_norm, ones_like(y))`
  devuelve Σ_j dy_j/dt (forma N×1), que al restar el RHS (N×3) da
  `[Σ_j dy_j/dt − rhs_j]` por componente. Verificación con semilla 0:
  sum-grad 0.0496 = 0.0212+0.0242+0.0042 (componentes T, E, R).
  En la solución verdadera de P000 (solve_ivp, θ verdadero): residual
  CORRECTO RMS 1.2·10⁻⁴ (≈ 0, ruido de diferencias finitas) vs.
  residual ROTO RMS 0.0724 (por componente: T 0.091, E 0.023, R 0.083),
  comparable a los RHS típicos (T 0.012, E 0.068, R 0.010). Es decir,
  **la pérdida física de E1 penalizaba activamente la solución
  verdadera**. Todas las variantes de este experimento usan el
  residual correcto por componente (tres llamadas a autograd, una por
  componente con vector base e_j).

## 2. Resultados — piloto (P000–P007) y extensión (32 pacientes, D/E)

### 2.1 GSI por método y escenario

| Escenario | BINN conjunta A (E1) | Física corr. C (n=8) | IC joint A `t` (n=8) | IC joint D `t_norm` | IC 2-stage B `t` (n=8) | 2-stage sin IC | IC 2-stage E `t_norm` | E + μ fijado | ODE directo |
|---|---|---|---|---|---|---|---|---|---|
| n10, 0 % | 0.406 | 0.471 | 0.415 | **0.586** (0.596 piloto) | 0.451 | 0.410 | **0.649** (0.774 piloto) | **0.700** (0.692 piloto) | 1.000 |
| n10, 10 % | 0.407 | 0.459 | 0.403 | 0.579 (0.599) | 0.394 | 0.399 | 0.484 (0.554) | 0.511 (0.488) | 0.463 |
| n20, 0 % | 0.407 | 0.465 | 0.447 | **0.584** (0.595) | 0.451 | 0.432 | **0.663** (0.792) | **0.703** (0.695) | 1.000 |
| n20, 10 % | 0.407 | 0.472 | 0.400 | 0.571 (0.582) | 0.460 | 0.437 | 0.497 (0.775) | 0.549 (0.692) | 0.532 |

Lectura: el piloto sobreestimó E (0.77–0.79 → 0.65–0.66 en 32
pacientes), como ya advirtió TWO_STAGE.md para el two-stage; aun así,
E con 32 pacientes es el mejor GSI de la familia BINN sin ruido y
empata al ODE directo con ruido 10 %. D se mantiene (0.59–0.60 piloto
→ 0.57–0.59 en 32). A y B no mejoran a E1. C (solo corregir la física)
ya sube de 0.40 a 0.47 en piloto.

### 2.2 R² por parámetro (32 pacientes; C/A/B en piloto n=8)

Sin ruido, n10 (n20 entre paréntesis):

| Método | ρ | α | β | μ |
|---|---|---|---|---|
| BINN conjunta A (E1) | −0.07 (−0.06) | −0.03 (−0.03) | −2.57 (−2.52) | −0.00 (−0.01) |
| Física corr. C (n=8) | −0.18 (−0.22) | 0.12 (0.11) | 0.23 (0.20) | 0.00 (0.00) |
| IC joint A `t` (n=8) | −0.85 (−1.00) | −0.28 (−0.35) | −0.00 (0.35) | −0.07 (−0.11) |
| **IC joint D `t_norm`** | **0.07 (0.07)** | **0.33 (0.32)** | **0.63 (0.63)** | **0.24 (0.22)** |
| 2-stage sin IC | −0.71 (−0.58) | 0.02 (0.09) | 0.87 (0.91) | −1.93 (−1.73) |
| IC 2-stage B `t` (n=8) | −1.44 (−1.17) | −0.41 (−0.22) | 0.76 (0.76) | 0.09 (0.07) |
| **IC 2-stage E `t_norm`** | **0.29 (0.33)** | **0.58 (0.60)** | **0.96 (0.96)** | **0.20 (0.24)** |
| **E + μ fijado** | **0.45 (0.47)** | **0.68 (0.70)** | **0.96 (0.96)** | — (fijado) |
| ODE directo | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) |

Con ruido 10 % (32 pacientes): E β R² 0.91–0.94 (ODE: 0.92–0.95;
two-stage sin IC: 0.75–0.85); ρ/α/μ R² negativo en TODOS los métodos,
incluido el ODE directo (problema de identificabilidad con ruido, no
del método — coherente con E2). E + μ fijado con ruido 10 %: β 0.83–0.92.

### 2.3 MAE por parámetro (sin ruido, n10; 32 pacientes salvo C/A/B)

| Método | ρ | α | β | μ |
|---|---|---|---|---|
| BINN conjunta A | 0.096 | 0.189 | 0.073 | 0.047 |
| Física corr. C (n=8) | 0.098 | 0.119 | 0.025 | 0.063 |
| IC joint D `t_norm` | 0.094 | 0.152 | 0.021 | 0.041 |
| 2-stage sin IC | 0.132 | 0.174 | 0.014 | 0.080 |
| IC 2-stage E `t_norm` | **0.086** | **0.112** | **0.008** | **0.043** |
| E + μ fijado | 0.070 | 0.089 | 0.007 | 0.047 (fijado) |

E mejora el MAE en los 4 parámetros frente al two-stage sin IC
(ρ 0.132→0.086, α 0.174→0.112, β 0.014→0.008, μ 0.080→0.043).

### 2.4 Trayectoria: RMSE denso, por variable y ventana (32 pacientes D/E)

| Método | RMSE denso 0 % (n10/n20) | RMSE denso 10 % (n10/n20) |
|---|---|---|
| BINN conjunta A (E1) | 0.029 / 0.029 | 0.053 / 0.043 |
| Física corr. C (n=8) | 0.023 / 0.024 | 0.059 / 0.046 |
| IC joint A `t` (n=8) | **2.857 / 2.434** (diverge) | 3.836 / 3.856 |
| IC joint D `t_norm` | **0.017 / 0.018** | 0.045 / 0.036 |
| 2-stage sin IC (etapa 1) | 0.023 / 0.023 | 0.055 / 0.043 |
| IC 2-stage B `t` (n=8) | 0.041 / 0.041 | 0.061 / 0.051 |
| IC 2-stage E `t_norm` (etapa 1) | **0.017 / 0.017** | 0.046 / 0.037 |

Por variable y ventana (D/E, media 32 pacientes, ruido 0 % y 10 %
juntos): T 0.015/0.013 denso, peor en 0–10 (0.021/0.017) que en 20–30
(0.006/0.006); E 0.046/0.047, casi uniforme en ventanas; R 0.004/0.004,
la mejor. La IC mejora sobre todo T y R; E sigue siendo la variable
con más error denso (también lo era sin IC). Error IC t=0: 0.0000 en
todos los brazos IC (A/B/D/E); C: 0.070/0.059/0.057 (T/E/R).

### 2.5 La forma sí cambia (no solo el RMSE)

Correlación de Pearson entre RMSE denso de la red (etapa 1) y error
|θ| por paciente, two-stage, equi ruido 0 %, 32 pacientes:

| Parámetro | Sin IC | Con IC (E) |
|---|---|---|
| ρ | −0.54 | −0.09 |
| α | −0.57 | −0.38 |
| β | −0.33 | **+0.21** |
| μ | −0.35 | −0.05 |

Sin IC, la correlación era negativa: interpolar mejor no daba mejor θ
(el error era estructurado). Con IC, la anticorrelación casi desaparece
en ρ/μ y β se vuelve positiva: ahora menos error de interpolación sí
acompaña a menos error de θ, al menos en β. La IC no solo baja el RMSE
(0.023→0.017): cambia la forma del error.

μ en borde (ajuste libre, tolerancia 10⁻⁹): two-stage sin IC 57 %
(73/128, incluye early) vs. E 30 % (38/128) vs. B 47 % (15/32). La IC
reduce a la mitad el colapso de μ al borde, aunque μ sigue siendo el
parámetro peor identificado (R² 0.20–0.24 sin ruido).

## 3. Por qué pasa esto (lectura)

1. **La forma `t·net(t)` es rígida en optimización.** `dy/dt =
   net + t·net'`: el término `t·net'` con t hasta 30 amplifica el
   gradiente de la física ~30× respecto a la red estándar, y la
   pérdida de datos también escala con t (el gradiente respecto a
   net es ∝ t). Con lr 1e-3, la conjunta diverge (pérdida final
   mediana 94, máx 1802; un miembro con física inicial 2505). La
   variante `t_norm` representa las mismas funciones pero con
   `dy/dt = (net + t_norm·net')/30`: el factor de `net'` baja ~900×
   y la física inicial es 0.057. **La diferencia entre A y D es
   condicionamiento, no capacidad:** mismo espacio de funciones,
   distinto entrenamiento.
2. **La IC ancla la forma donde la red más se equivocaba.** Sin IC,
   la red erraba T(0) en +0.10 sistemáticamente (ROOT_CAUSE_FIX) y
   deformaba la subida temprana de T y R. Con IC exacta, la etapa 1
   ya no puede compensar un θ equivocado deformando el inicio: la
   deformación restante (sobre todo en E, ventana uniforme) es menor
   y menos compatible con θ espurios. Por eso el two-stage —que ya
   separaba red y θ— es el que más gana: su cuello de botella era
   exactamente la forma de la interpolación.
3. **La física rota explica parte del fracaso de β en E1.** Con la
   física corregida y sin IC (C), β pasa de R² −5.6 a +0.23 en la
   conjunta y el GSI de 0.40 a 0.47 (piloto n=8). El término roto
   penalizaba la solución verdadera (0.072 RMS), así que el
   optimizador huía de ella; β, el parámetro más sensible a R, era
   el más dañado. Esto NO rescata ρ/α en la conjunta (R² −0.18/0.12)
   ni cambia el veredicto de E1 (la BINN conjunta no recupera θ),
   pero sí obliga a revisar H2 de WHY_BINN_FAILS: el barrido de
   λ_phys se hizo con la física rota, y debe repetirse con la física
   correcta antes de afirmar que la física no fija θ.
4. **La conjunta con IC sigue sin recuperar ρ.** D tiene ρ R² 0.07
   con MAE 0.094 (igual que E1). El acoplamiento red–θ de la conjunta
   persiste aunque la IC esté fija: la red todavía compensa ρ con α/β
   en el resto de la trayectoria. La separación en dos etapas sigue
   siendo necesaria para ρ/α.

## 4. Criterio de éxito (pre-registrado) — CUMPLIDO

- E vs. two-stage sin IC, ruido 0 % equi: GSI +0.239 (n10) y +0.231
  (n20), muy por encima de +0.10; ρ R² −0.71→+0.29, α 0.02→+0.58;
  RMSE denso 0.023→0.017 (mejora, no empeora).
- D vs. física corregida C (piloto): GSI +0.125 (n10) y +0.119 (n20);
  vs. E1: +0.18 en 32 pacientes; RMSE denso 0.023→0.017.
- El brazo ganador (E) se extendió a 32 pacientes como estaba
  acordado; la mejora se mantiene (GSI 0.65–0.66 vs. 0.77–0.79 del
  piloto: sobreestimación del piloto confirmada, veredicto intacto).

## 5. Veredicto y recomendación para el resto de E2

**La IC por construcción (forma `t_norm`) es la primera intervención
que rescata ρ y α, no solo β.** Cambia el candidato para el
benchmarking y el relato del resultado negativo:

1. **Candidato principal para el benchmarking: two-stage con IC
   `t_norm` y μ fijado** (GSI 0.70 sin ruido; 0.51–0.55 con ruido
   10 %, empatando al ODE directo), con β como control obligatorio y
   diseño equi. El two-stage libre con IC (GSI 0.65–0.66) es el
   segundo candidato. La BINN conjunta queda fuera de θ también con
   IC (D: GSI 0.57–0.59, ρ R² 0.07).
2. **No usar la forma `y = Y0 + t·net(t)` con lr 1e-3**: diverge en la
   conjunta y empeora la interpolación en two-stage. Si alguien la
   quiere, que sea con lr menor o con la física reescalada — no
   probado aquí, no recomendado.
3. **Repetir el barrido de λ_phys con la física correcta** antes de
   cerrar WHY_BINN_FAILS.md H2: el barrido original usó la física
   rota. Es barato (mismo diseño que H2) y cambia la lectura de
   cuánto puede aportar la física.
4. **Corregir `BINN.physics_residual` en `train.py`/`binn_ensemble.py`**
   (residual por componente) y dejar constancia de que E1 se midió
   con el término roto: el resultado negativo de E1 se mantiene
   (C tampoco recupera ρ/α), pero los números de física de E1 no son
   los del residual ODE. No se aplicó el cambio en este piloto para
   no mezclarlo con la IC; queda como decisión pendiente.
5. **No invertir más en la forma `t` ni en penalizar la IC** (λ_ic ya
   se descartó en ROOT_CAUSE_FIX; la construcción `t_norm` la
   sustituye con mejor resultado y sin término de pérdida).
6. Con ruido 10 %, ρ/α/μ siguen sin identificarse en ningún método
   (incluido el ODE directo): ahí el techo es del problema, no del
   método. El artículo debe reportar E con ruido 0 % como rescate
   parcial y ruido 10 % como techo común.

## 6. Limitaciones

- Un solo seed de entrenamiento por configuración (ensembles de 5
  miembros varían la inicialización de la red), igual que E1/E2.
- A/B/C solo en piloto n=8: sus veredictos (A diverge, B peor que sin
  IC, C mejora solo β) son cualitativos y no dependen de n, pero sus
  números exactos no son comparables en n con D/E (32 pacientes).
- La comparación D vs. C en §2.1 usa el piloto n=8 de D; con 32
  pacientes D baja de 0.596 a 0.586 (estable).
- La correlación forma–θ (§2.5) es observada; su mecanismo (anclaje
  del inicio impide la deformación compensatoria) es una
  interpretación coherente con los números, no un experimento aparte.
- No se probó λ_phys ≠ 1 con la física correcta, ni lr menor para la
  forma `t`, ni IC por construcción con la red de UQ (variante C).
- No se corrió E3; no se usaron datos reales; `train.py` no se modificó.

## 7. Archivos

En `e2/ic_construction/`:

- `IC_CONSTRUCTION.md` — este informe.
- `ic_model.py` — `BINN_IC` (y=Y0+t·net, salida libre), `BINN_IC_TN`
  (y=Y0+t_norm·net), `BINN_FixedPhys` (BINN original con física
  corregida) y `physics_residual_correct` (por componente).
- `ic_driver.py` — driver de los 5 brazos (reutiliza
  `train.py::train_member`/`evaluate_ensemble` y `fit_ode.py`;
  `fit_dense` copiado de `twostage.py`).
- `analyze_ic.py` — agregación R²/NMAE/SMAPE/MAE/GSI, comparadores
  (E1, ODE directo, two-stage sin IC) y RMSE por variable/ventana.
- `ic_per_patient.csv` — θ por trabajo, método y parámetro.
- `ic_per_scenario.csv` — R²/RMSE/MAE/NMAE/SMAPE/GSI agregados.
- `ic_traj.csv` — RMSE denso, error IC y mínimos por trabajo.
- `ic_traj_windows.csv` — RMSE denso por variable y ventana.
- `ic_analysis.txt`, `ic_analysis_stdout.txt` — salida de agregación.
- `runs/<brazo>/<escenario>/<paciente>/` — 352 trabajos con
  `metrics.json`/`stage1.json`/`stage2.json`, `predictions.csv`,
  `theta_inferred.csv`/`theta_stage1.csv`.
- `run_pilot.log`, `run_extend.log`, `run_meta.json` — registros
  (piloto 157 nuevos + 3 smoke, 19.7 min; extensión 192, 24.8 min).

Referencias: `../E1_RESULTS.md` (`../../binn/results/e1/`),
`../E2_IDENTIFIABILITY.md`, `../failure/WHY_BINN_FAILS.md`,
`../twostage/TWO_STAGE.md`, `../../binn/ROOT_CAUSE_FIX.md`,
`../../binn/train.py`, `../../binn/models/binn_ensemble.py`,
`../ode_baseline/fit_ode.py`.
