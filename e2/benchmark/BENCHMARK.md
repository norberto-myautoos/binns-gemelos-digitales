# Benchmarking formal E2: two-stage-IC vs ODE directo

Fecha: 6–7 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Cierra E2 (benchmarking). Sigue a `../ic_construction/IC_CONSTRUCTION.md`,
`../physics_fix/PHYSICS_FIX_LAMBDA.md`, `../failure/WHY_BINN_FAILS.md`,
`../twostage/TWO_STAGE.md` y `../E2_IDENTIFIABILITY.md`. Sin datos reales.
No se corrió E3. No se tocó `train.py` ni sus defaults.

## 0. Resumen ejecutivo

**El two-stage con IC `t_norm` y μ fijado (B) empata al ODE directo (A) en
GSI en el régimen con ruido, que es donde el techo es del problema — y
los dos criterios de éxito pre-registrados SE CUMPLEN.**

- **Criterio 1 — CUMPLIDO:** B empata o supera a A en GSI en **8/8**
  escenarios con ruido ≥10 % (incluso en sentido estricto, sin
  tolerancia: 8/8 con ΔGSI > 0). Por ruido: 10 % → 4/4; 20 % → 4/4.
  A 5 % de ruido A aún gana 3/4; sin ruido A gana 4/4 (GSI 1.000).
  El cruce está entre 5 % y 10 % de ruido.
- **Criterio 2 — CUMPLIDO:** β R² ≥ 0.9 sin ruido en B en los 4 n:
  **0.954 (n5), 0.956 (n10), 0.956 (n15), 0.955 (n20)**.
- **Veredicto de E2: el two-stage-IC SÍ empata al ODE directo con ruido
  ≥10 %, y NO empata sin ruido.** Sin ruido A es perfecto (GSI 1.000)
  y B llega a 0.686–0.703; con ruido 10 % B supera a A en media
  (GSI 0.515 vs 0.449) y con ruido 20 % también (0.403 vs 0.327).
  En el conjunto de los 16 escenarios la diferencia media B−A es
  −0.046 (IC95 [−0.132, +0.040], Wilcoxon p = 0.82, Holm = 1.0):
  sin diferencia significativa global, porque A domina sin ruido y B
  domina con ruido. El empate es **por régimen**, no global.
- **μ fijado es mejor que μ libre en los 16/16 escenarios**
  (B−C en GSI: +0.064, IC95 [+0.047, +0.081], Wilcoxon p < 0.0001,
  Holm = 0.0002). El candidato es B, no C.
- **β es el único parámetro robusto al ruido en todos los métodos
  que funcionan** (B: R² 0.955 → 0.945 → 0.632 → 0.064 a ruido
  0/5/10/20 %; A: 1.000 → 0.960 → 0.677 → −0.080). ρ/α/μ colapsan
  con ruido ≥5 % **también en el ODE directo** (p. ej. ρ R² −5.02 a
  n5/ruido 5 %): ahí el techo es del problema, no del método.
- **La BINN conjunta queda fuera también con la física corregida (D):**
  GSI 0.468–0.485 en los 16 escenarios, plano (no lo mueven ni n_obs
  ni el ruido: ANOVA p = 0.098 para ruido; error absoluto p ≈ 1.0).
  β R² 0.15–0.24; ρ/α/μ ≈ 0. La E1 histórica (E, física rota) es
  plana en 0.403–0.408 con β R² −2.5.
- **n = 5 es catastrófico con ruido para todos:** a n5/ruido 20 %,
  ρ R² −8.6 (B) y −10.1 (A); α −7.1 (B) y −7.8 (A). Con 5 puntos y
  20 % de ruido ni mínimos cuadrados identifica θ.

## 1. Diseño y decisiones

### 1.1 Métodos (mismas condiciones: 32 pacientes, 16 escenarios, mismas semillas donde aplique)

| Método | Descripción |
|---|---|
| A) ODE directo | `least_squares` (trf, 4 inicios) sobre los puntos observados. Referencia. |
| B) Two-stage IC `t_norm`, μ fijado | **Candidato principal.** Etapa 1: BINN_IC_TN (λ=0, 500 épocas, 5 miembros). Etapa 2: ajuste ODE denso con μ = 0.105. |
| C) Two-stage IC `t_norm`, μ libre | Segundo candidato. Misma etapa 1 que B; etapa 2 con los 4 parámetros libres. |
| D) BINN conjunta, física corregida, λ=1 | BINN original con `physics_residual` por componente, θ libre, λ_phys = 1.0 (default confirmado en PHYSICS_FIX_LAMBDA.md §5). |
| E) BINN conjunta E1 original | **Comparador HISTÓRICO** (física rota), variante A de E1. Etiquetado como histórico en todas las tablas. No re-corrido. |

### 1.2 Factorial y decisiones registradas

- **Factorial COMPLETO del Maestro:** n_obs 5/10/15/20 × ruido 0/5/10/20 %
  (16 escenarios), 32 pacientes (P000–P031), diseño **equi** para las
  redes. `early` NO se corrió para redes (catastrófico, ya establecido);
  el ODE directo puede llevar `early` como comparador secundario solo
  si ya está medido en `e2/sampling/` — no se corrió de nuevo
  (no se usó en este informe: el factorial equi es el diseño del Maestro).
- **La etapa 1 es la misma para B y C:** un solo entrenamiento IC
  `t_norm` por (escenario, paciente); la etapa 2 calcula los dos
  ajustes (libre y μ fijado) en el mismo trabajo.
- **Criterios de éxito fijados ANTES de ver resultados** (ver §5):
  B empata o supera a A en GSI en al menos la mitad de los escenarios
  con ruido ≥10 %, y β R² ≥ 0.9 sin ruido en B. Si no se cumple, el
  veredicto es que no empata. "Empata" se evalúa en sentido estricto
  (ΔGSI ≥ 0) y con tolerancia ±0.01; ambos dan 8/8.
- **Estadística:** mismo patrón que `binn/aggregate_e1.py`
  (Shapiro-Wilk, Levene, ANOVA factorial, Kruskal-Wallis como
  sensibilidad, Tukey HSD) más comparaciones por pares entre métodos
  sobre el GSI por escenario (Wilcoxon de rangos con signo + t pareada,
  corrección de Holm sobre 6 comparaciones). Ver §4 y `benchmark_stats.json`.
- **Semillas y defaults:** los de E1/IC (5 miembros, base_seed 0,
  500 épocas, lr 1e-3, hidden 64, 100 colocaciones). `train.py` sin cambios.

### 1.3 Qué se reutilizó (no re-corrido) y qué se corrió nuevo

| Método | Reutilizado (fuente) | Nuevo (este trabajo) |
|---|---|---|
| A) ODE directo | Factorial completo: `e2/ode_baseline/ode_per_patient.csv` (2 048 filas) y `ode_per_scenario.csv` (16 esc.) | Nada |
| B/C) Two-stage IC | 4 esc. (n10/n20 × ruido 0/10 %): `e2/ic_construction/ic_per_patient.csv` (métodos `ic_twostage_tnorm_free[_mufix]`) y `ic_traj.csv` | 12 esc. (n05/n15 × 4 ruidos; n10/n20 × ruido 5/20 %) × 32 pac. = **384 trabajos** en `benchmark/runs/E/` |
| D) Conjunta λ=1 | 4 esc. (n10/n20 × ruido 0/10 %), λ=1.0, n=32: `e2/physics_fix/lambda_merged_per_patient.csv` | 12 esc. × 32 pac. = **384 trabajos** en `benchmark/runs/lam1.0/` |
| E) E1 histórico | Factorial completo, variante A: `binn/results/e1/e1_per_patient.csv` y `e1_per_scenario.csv` | Nada |

## 2. Ejecución

### 2.1 Piloto de verificación (antes del factorial completo)

`benchmark_driver.py --part pilot`: reproducción de un escenario ya
medido (equi_n10_noise00 / scenario_n10_noise00, P000–P001) + un
escenario nuevo (equi_n05_noise05, P000–P001), para B/C y D.
Verificación en `compare_pilot.py`:

| Comprobación | Resultado |
|---|---|
| B/C, fit libre y μ fijado, P000/P001 | max\|Δθ\| = **0.000e+00** (exacto) |
| B/C, RMSE denso etapa 1, P000/P001 | \|Δ\| = **0.000e+00** (exacto) |
| D, θ medio y RMSE denso, P000/P001 | max\|Δθ\| = **0.000e+00** (exacto) |
| Escenario nuevo n05/ruido 5 %, P000/P001 | Valores finitos y en bounds (B libre ρ 0.40/0.27, β 0.16/0.12; D θ ≈ (0.33, 0.44–0.48, 0.09–0.11, 0.10)) |

La reproducción es **bit-exacta**: mismo código, mismos seeds, torch a
1 hilo. El piloto confirmó que el driver reproduce lo ya medido antes
de lanzar el factorial completo. Los 2 trabajos de reproducción del
piloto en n10/ruido 0 % se **excluyeron de la agregación** para no
duplicar P000/P001 (eran idénticos a lo reutilizado); la cobertura
final es exactamente 5 métodos × 16 escenarios × 32 pacientes.

### 2.2 Factorial completo (trabajo nuevo)

Driver: `benchmark_driver.py` (`--part all`, 4 workers).
Reutiliza `ic_driver.run_job` (brazo E) para B/C — no se importó
`twostage.py` directamente, por el choque de `set_num_interop_threads`
ya documentado en IC_CONSTRUCTION.md §1.2 — y
`failure_experiments.train_ensemble` (mismo bucle que
`lambda_sweep.py`) para D, envuelto en `benchmark_jobs.run_joint_job`,
que añade el tiempo por trabajo. Sin cambios en `train.py` ni en
`binn_ensemble.py` (la física corregida ya estaba en el código).

- **B/C: 384 trabajos nuevos, 0 fallos.** Media 46.7 s/trabajo
  (mediana 48.7, mín 26.1, máx 76.2; suma 5.01 h). En
  ic_construction la media era 34.5 s: esta corrida fue más lenta por
  contención de CPU compartida (1.5 CPU), no por el código.
- **D: 384 trabajos nuevos, 0 fallos.** Media 25.4 s/trabajo
  (mín 14.3, máx 32.9; 2 433 s de pared en la reanudación),
  consistente con el barrido lambda histórico (~25.8 s/trabajo).
  La física corregida cuesta ~3× por paso (3 llamadas autograd) frente
  a la rota, pero el trabajo completo sigue siendo ~25 s porque el
  coste dominante es el entrenamiento de la red, no la física.
- **Incidencia — interrupción por SIGTERM:** la primera corrida
  completa se interrumpió por SIGTERM del entorno a los 61 min con
  288/382 trabajos IC terminados y 0 de D. No se perdió ningún trabajo:
  el driver es reanudable (omite trabajos con su archivo de salida ya
  existente) y la reanudación completó los 93 IC restantes y los 382
  de D con EXIT 0. Tiempo total de pared del trabajo nuevo: ~1 h 57 min
  (piloto ~2 min + 61 min + 54 min); suma de tiempos por trabajo:
  ≈ 7.7 h (B/C 5.01 h + D 2.70 h).
- **Costo de los métodos reutilizados (para comparar):** A) ODE directo:
  384 ajustes en 531.9 s de pared, 4 workers, **1.39 s/ajuste**
  (`e2/ode_baseline/fits/run_meta.json`; chunk 1: 128 ajustes en
  274.3 s). E) E1: ~2 h 40 min de pared total para 1 024 ensembles
  (variantes A+C), 0 fallos (`E1_RESULTS.md`). Es decir, B/C cuesta
  ~30× y D ~18× lo que cuesta el ODE directo por trabajo — el precio
  de la red.

## 3. Resultados

### 3.1 Tabla T2 del Maestro — GSI por escenario y método (n = 32)

GSI = promedio por parámetro de (R² recortado a [0,1] + (1−NMAE) +
(1−SMAPE/100))/3. Mayor es mejor; rango [0,1].

| n_obs | Ruido | E) E1 hist. | C) 2-stage IC libre | B) 2-stage IC μ fij. | D) Conjunta λ=1 | A) ODE directo |
|---|---|---|---|---|---|---|
| 5 | 0 % | 0.407 | 0.548 | 0.686 | 0.484 | 1.000 |
| 5 | 5 % | 0.407 | 0.452 | 0.543 | 0.485 | 0.494 |
| 5 | 10 % | 0.406 | 0.350 | 0.403 | 0.482 | 0.269 |
| 5 | 20 % | 0.403 | 0.205 | 0.306 | 0.478 | 0.194 |
| 10 | 0 % | 0.406 | 0.649 | 0.700 | 0.477 | 1.000 |
| 10 | 5 % | 0.406 | 0.526 | 0.634 | 0.478 | 0.710 |
| 10 | 10 % | 0.407 | 0.484 | 0.511 | 0.477 | 0.463 |
| 10 | 20 % | 0.408 | 0.381 | 0.413 | 0.476 | 0.359 |
| 15 | 0 % | 0.407 | 0.659 | 0.702 | 0.475 | 1.000 |
| 15 | 5 % | 0.407 | 0.516 | 0.549 | 0.474 | 0.569 |
| 15 | 10 % | 0.408 | 0.558 | 0.595 | 0.476 | 0.534 |
| 15 | 20 % | 0.408 | 0.366 | 0.441 | 0.468 | 0.369 |
| 20 | 0 % | 0.407 | 0.663 | 0.703 | 0.473 | 1.000 |
| 20 | 5 % | 0.407 | 0.521 | 0.597 | 0.476 | 0.642 |
| 20 | 10 % | 0.407 | 0.497 | 0.549 | 0.474 | 0.532 |
| 20 | 20 % | 0.407 | 0.384 | 0.452 | 0.475 | 0.386 |
| **Media 16 esc.** | | **0.407** | **0.485** | **0.549** | **0.477** | **0.595** |
| Media ruido 0 % | | 0.407 | 0.630 | 0.698 | 0.477 | 1.000 |
| Media ruido 5 % | | 0.407 | 0.504 | 0.581 | 0.478 | 0.604 |
| Media ruido 10 % | | 0.407 | 0.472 | 0.515 | 0.477 | 0.449 |
| Media ruido 20 % | | 0.406 | 0.334 | 0.403 | 0.474 | 0.327 |
| Media n5 | | 0.406 | 0.389 | 0.484 | 0.482 | 0.489 |
| Media n10–20 | | 0.407 | 0.517 | 0.571 | 0.475 | 0.630 |

Lectura: B ≥ A en GSI en 9/16 escenarios (ruido 0 %: 0/4; 5 %: 1/4;
10 %: 4/4; 20 %: 4/4). C ≥ A en 5/16. D ≥ A en 6/16 (los 6 con ruido
≥10 %, donde A se hunde por debajo del suelo plano de D — no porque D
sea bueno, sino porque D es plano). E no supera a nadie en ningún escenario.

**Advertencia sobre el GSI con ruido alto:** con R² muy negativos, el
término R² recortado vale 0 y el GSI queda dominado por (1−NMAE) y
(1−SMAPE/100), es decir, por la magnitud del error, no por la varianza
explicada. A ruido 20 %/n5, B (GSI 0.306) y A (0.194) tienen ambos
ρ/α/μ R² entre −7 y −11: el GSI dice que B se equivoca *menos*, no
que B *recupere* θ. Hay que leer el GSI con la tabla R² (§3.2) al lado.
Es el mismo artefacto ya señalado para λ=100 en PHYSICS_FIX_LAMBDA.md §2.3.

### 3.2 R² por parámetro

Media de los 4 n por nivel de ruido (n = 32 por celda; tabla completa
por escenario en `benchmark_per_scenario.csv` y `benchmark_analysis.txt`).

**Sin ruido (media n5–n20):**

| Método | ρ | α | β | μ |
|---|---|---|---|---|
| E) E1 hist. | −0.074 | −0.028 | −2.538 | −0.003 |
| C) 2-stage IC libre | 0.234 | 0.546 | 0.952 | −0.014 |
| B) 2-stage IC μ fij. | 0.445 | 0.677 | 0.955 | — (fijado) |
| D) Conjunta λ=1 | 0.006 | 0.118 | 0.217 | 0.009 |
| A) ODE directo | 1.000 | 1.000 | 1.000 | 1.000 |

B sin ruido: ρ R² 0.397 (n5) / 0.454 (n10) / 0.464 (n15) / 0.466 (n20);
α 0.634 / 0.681 / 0.694 / 0.699; β 0.954 / 0.956 / 0.956 / 0.955.
C sin ruido: ρ −0.001 / 0.294 / 0.317 / 0.326; α 0.420 / 0.576 / 0.590 /
0.595; β 0.927 / 0.960 / 0.961 / 0.962; μ −0.719 / 0.196 / 0.228 / 0.239.
μ libre colapsa a n5 (R² −0.72) y solo llega a 0.24 a n20: fijar μ
es lo que rescata ρ/α en B (ρ +0.21 y α +0.13 de media frente a C).

**β R² por nivel de ruido (media de los 4 n):**

| Método | 0 % | 5 % | 10 % | 20 % |
|---|---|---|---|---|
| E) E1 hist. | −2.538 | −2.548 | −2.514 | −2.480 |
| C) 2-stage IC libre | 0.952 | 0.914 | 0.853 | 0.147 |
| B) 2-stage IC μ fij. | 0.955 | 0.945 | 0.632 | 0.064 |
| D) Conjunta λ=1 | 0.217 | 0.224 | 0.209 | 0.177 |
| A) ODE directo | 1.000 | 0.960 | 0.677 | −0.080 |

β es el único parámetro que sobrevive al ruido, y lo hace en A, B y C
hasta 10 %. A ruido 20 % el promedio lo hunde n5 (B β R² −1.86 a n5,
pero 0.54/0.77/0.80 a n10/n15/n20; A −2.74 a n5, 0.70/0.88/0.84
a n10/n15/n20). **ρ/α/μ con ruido ≥5 %: R² negativo en todos los
métodos, incluido el ODE directo** (p. ej. a ruido 5 %/n5: A ρ −5.02,
α −3.67, μ −1.12; B ρ −2.51, α −1.68). No es un fallo de la red:
con 5–20 puntos ruidosos, ni mínimos cuadrados identifica ρ/α/μ.
Mediana de R² en los 16 escenarios: B β 0.923, ρ −1.043, α −0.489;
A β 0.955, ρ −0.855, α −0.853; D β 0.207, ρ 0.010, α 0.117.

**MAE medio (16 escenarios) por parámetro:** B ρ 0.140, α 0.197,
β 0.013, μ 0.047 (= |0.105 − μ verdadero| medio, el coste de fijar μ);
C ρ 0.132, α 0.200, β 0.012, μ 0.083; D ρ 0.102, α 0.178, β 0.033,
μ 0.047; A ρ 0.121, α 0.199, β 0.010, μ 0.066; E ρ 0.096, α 0.189,
β 0.073, μ 0.047. NMAE/SMAPE por escenario y parámetro, en
`benchmark_per_scenario.csv` (SMAPE medio: B β 14.8 %, A β 10.8 %,
D β 42.1 %, E β 66.3 %).

### 3.3 Tabla T3 del Maestro — RI por parámetro

RI = promedio_n(R²_{p,n,20%} / R²_{p,n,0%}), recortado a [0,1] (fórmula
implementada en `binn_ensemble.ri_from_r2`: se promedian los cocientes
crudos y se recorta el promedio, no cada cociente).

| Método | ρ | α | β | μ |
|---|---|---|---|---|
| A) ODE directo | 0.000 | 0.000 | 0.000 | 0.000 |
| B) 2-stage IC μ fij. | 0.000 | 0.000 | 0.066 | n.d. (fijado) |
| C) 2-stage IC libre | 0.000 | 0.000 | 0.135 | 0.000 |
| D) Conjunta λ=1 | 1.000* | 0.967* | 0.818 | 0.215* |
| E) E1 hist. | n.d. | n.d. | n.d. | n.d. |

n.d. = no definido: R² a 0 % ≤ 0 en algún n (E en todo; B-μ porque μ
está fijado y su R² ≈ −0.004 es solo la dispersión de μ verdadero
alrededor de 0.105).

**El RI hay que leerlo con los R² al lado, o engaña en los dos
sentidos:**
- A tiene RI = 0.000 en todo porque R² a 20 % es muy negativo
  (ρ −5.2…−10.1): el cociente es negativo y el promedio recortado da 0.
- B β RI = 0.066 **no** significa que β se degrade un 93 %: es el
  promedio de los cocientes por n, y n5 aporta −1.95 (β R² −1.86/0.95).
  Sin n5, los cocientes son 0.56 (n10), 0.81 (n15) y 0.84 (n20):
  media 0.74. El RI del Maestro promedia sin ponderar y un solo n
  catastrófico (n5) domina el índice. Se reporta el RI como está
  definido, con esta descomposición.
- *D tiene RI ≈ 1 en ρ/α/μ porque su R² es ≈ 0.00–0.12 **en los dos
  ruidos**: el cociente de dos números casi cero da ~1. Es un RI
  vacuo — D no es robusto, es que no recupera nada en ningún ruido.
  Su β RI = 0.818 sí es interpretable (R² 0.20–0.24 en ambos ruidos).

### 3.4 Trayectoria: RMSE denso

| Método | RMSE denso medio (16 esc.) | Mín–máx |
|---|---|---|
| A) ODE directo (trayectoria ajustada) | 0.0276 | 0.0000–0.0791 |
| B/C) Two-stage IC, etapa 1 (red) | 0.0474 | 0.0165–0.1319 |
| B) Two-stage IC, trayectoria del θ ajustado | 0.0296 | — |
| C) Two-stage IC, trayectoria del θ ajustado | 0.0297 | — |
| D) Conjunta λ=1 (red) | 0.0525 | 0.0221–0.1328 |
| E) E1 hist. (red) | 0.0520 | 0.0256–0.1230 |

La comparación honesta de trayectoria es **θ ajustado contra θ
ajustado**: la trayectoria del θ de B/C (RMSE 0.0296/0.0297) empata
prácticamente con la del ODE directo (0.0276). El RMSE denso de la
red de la etapa 1 (0.0474) no es comparable: la red interpola los
puntos observados **con su ruido** (a ruido 20 %/n5 llega a 0.132),
mientras el ODE ajusta una trayectoria suave. Por ruido, la
trayectoria ajustada de B: 0.0094 (0 %), 0.0191 (5 %), 0.0330 (10 %),
0.0568 (20 %); la del ODE: ~0.0000 (0 %), 0.012–0.029 (5 %),
0.022–0.052 (10 %), 0.045–0.079 (20 %). Sin ruido, la red IC
interpola casi como el ODE (RMSE denso etapa 1: 0.016–0.019).

## 4. Estadística

`benchmark_stats.json` (mismo patrón que E1: Shapiro, Levene, ANOVA
aditiva por escenario, ANOVA factorial por paciente, Kruskal-Wallis,
Tukey; más Wilcoxon pareado + Holm entre métodos).

### 4.1 Supuestos: no hay normalidad ni homocedasticidad (como en E1)

- **Shapiro-Wilk:** errores absolutos por parámetro, no normales
  (W 0.72–0.77, p < 1e-50, n = 2 048 por parámetro). GSI por escenario
  tampoco normal (W 0.81–0.93, p < 0.002). La ANOVA se interpreta con
  cautela; Kruskal-Wallis es la sensibilidad.
- **Levene:** varianza del error absoluto heteroscedástica por ruido
  en A (W = 86.1, p < 0.001), B (48.2, p < 0.001) y C (52.0,
  p < 0.001), y por n_obs en A (p < 0.001), B (p = 0.011) y C
  (p < 0.001). En D y E, Levene p ≈ 1.0 en ambos factores: su error
  **no depende del escenario** — θ casi no se mueve hagan lo que hagan
  los datos (D) o está congelado en el atractor (E).

### 4.2 ANOVA aditiva por escenario (GSI; 1 obs/celda, la interacción es el residual)

| Método | F n_obs (p) | F ruido (p) |
|---|---|---|
| A) ODE directo | 5.08 (0.025) | 85.68 (<0.001) |
| B) 2-stage IC μ fij. | 4.02 (0.045) | 32.61 (<0.001) |
| C) 2-stage IC libre | 18.17 (<0.001) | 64.51 (<0.001) |
| D) Conjunta λ=1 | 17.22 (<0.001) | 2.84 (0.098) |
| E) E1 hist. | 1.59 (0.258) | 0.08 (0.969) |

El ruido es el factor dominante del GSI en A, B y C. En D, el GSI lo
mueve n_obs (p < 0.001) pero no el ruido (p = 0.098): D es plano en
ruido porque su θ no responde al ruido. En E no lo mueve nada.
Sobre R² por parámetro (ANOVA escenario): el ruido mueve ρ/α R² en
A/B/C (p ≈ 0.000) pero **no** mueve β R² (A p = 0.292, B p = 0.199,
C p = 0.302) — β es robusto al ruido en los métodos que funcionan.

### 4.3 ANOVA factorial por paciente (error absoluto; con interacción)

En A, B y C el **ruido domina** (η² 0.05–0.26; p < 1e-5 en los 4
parámetros), n_obs aporta poco (η² 0.01–0.05) y la **interacción
n_obs × ruido es no significativa** en casi todo (salvo β en A:
p = 0.003, η² = 0.041). En D y E, **nada** mueve el error absoluto
(todos los p ≈ 1.0, η² ≈ 0.000): el error de θ es independiente del
diseño porque θ no se aprende. Kruskal-Wallis confirma el patrón:
ruido significativo en A/B/C (H 24–324, p < 1e-5); n_obs no
significativo salvo C-ρ (p = 0.015) y C-μ (p = 0.008); D/E: nada
significativo en ningún factor ni parámetro.

### 4.4 Comparaciones por pares entre métodos (GSI, 16 escenarios)

Wilcoxon de rangos con signo (pareado por escenario) + t pareada;
corrección de Holm sobre las 6 comparaciones. Δ = método B − método A
de cada par (positivo = el segundo es mejor).

| Par | ΔGSI media | IC95 | Wilcoxon p | Holm p | B ≥ A |
|---|---|---|---|---|---|
| A vs B | −0.046 | [−0.132, +0.040] | 0.821 | 1.000 | 9/16 |
| A vs C | −0.110 | [−0.200, −0.020] | 0.039 | 0.193 | 5/16 |
| A vs D | −0.118 | [−0.264, +0.028] | 0.231 | 0.694 | 6/16 |
| B vs C | −0.064* | [−0.081, −0.047] | <0.0001 | **0.0002** | 0/16† |
| B vs D | −0.072 | [−0.137, −0.007] | 0.039 | 0.193 | 5/16 |
| C vs D | −0.008 | [−0.075, +0.059] | 0.744 | 1.000 | 6/16 |

\* En el par B vs C, Δ = C − B = −0.064: **B supera a C en 0.064 de
GSI**. † "B ≥ A" en esa fila significa C ≥ B: 0/16, es decir, B > C
en los 16/16 escenarios. **La única diferencia significativa tras
Holm es B > C.** A vs B no es significativa en global (el efecto
cambia de signo con el ruido: A gana sin ruido, B gana con ruido —
ver §5), y A vs C / B vs D pierden la significación tras corregir
por comparaciones múltiples (p sin corregir 0.039 en ambos).

**Tukey HSD** sobre el error absoluto por paciente (pooled, 5 métodos):
una sola diferencia significativa — C vs D (D menor en 0.0165,
p-adj = 0.0034). B vs A: Δ = −0.0007, p-adj ≈ 1.0. El error absoluto
pooled mezcla parámetros y escenarios y no separa B de A; el GSI por
escenario (§4.4) y el R² (§3.2) son las comparaciones informativas.

## 5. Criterios de éxito (pre-registrados) — LOS DOS SE CUMPLEN

1. **B empata o supera a A en GSI en al menos la mitad de los
   escenarios con ruido ≥10 %: CUMPLIDO, 8/8.** En sentido estricto
   (ΔGSI > 0): 8/8; con tolerancia ±0.01: 8/8. Por ruido: 10 % → 4/4
   (ΔGSI +0.134, +0.048, +0.061, +0.017); 20 % → 4/4 (+0.112, +0.054,
   +0.072, +0.066). La mitad exigida era 4/8.
2. **β R² ≥ 0.9 sin ruido en B: CUMPLIDO.** 0.954 (n5), 0.956 (n10),
   0.956 (n15), 0.955 (n20); mínimo 0.954.

**Veredicto del criterio:** el two-stage-IC con μ fijado **empata** al
ODE directo — en el régimen con ruido. Sin ruido no empata (A 1.000
vs B 0.698 de media) y a 5 % tampoco (A 0.604 vs B 0.581). El veredicto
es condicional al régimen, y así debe escribirse en el artículo.

## 6. Lectura

1. **El empate es por régimen, no global.** Sin ruido el ODE directo
   es exacto por construcción (ajusta el modelo verdadero a datos
   limpios: GSI 1.000, R² 1.000) y ninguna red puede empatarlo; la
   red introduce error de interpolación (RMSE denso etapa 1 0.016–0.019
   sin ruido) que se traslada a θ (ρ R² 0.45, α 0.68 en B). Con ruido,
   el ODE directo paga el mismo ruido punto a punto (sus R² se
   vuelven muy negativos), mientras la red —que interpola con 61
   puntos densos y suaviza— degrada más despacio. El cruce está entre
   5 % y 10 % de ruido. Es el resultado que el diseño del Maestro
   estaba buscando: el valor de la BINN aparece donde los datos son
   malos, no donde son perfectos.
2. **β es el control que funciona en todas partes.** Es el único
   parámetro con R² > 0.5 a ruido 10 % en A/B/C, y el único que la
   conjunta D recupera algo (0.15–0.24). Coherente con todo E2:
   β es el parámetro más sensible a R, la variable mejor interpolada
   (RMSE denso R 0.004 en IC_CONSTRUCTION.md), y el que rescató la
   física corregida. El artículo debe usar β como control positivo
   obligatorio.
3. **ρ/α/μ con ruido son un problema de identificabilidad, no de
   método.** A ruido ≥5 %, ρ/α/μ R² < 0 en A, B y C por igual
   (y en D/E, que ya eran ≈0). La ANOVA lo confirma: el ruido explica
   13–26 % de la varianza del error en ρ/α/μ en A/B/C, y la
   interacción n_obs × ruido no existe: más puntos no compensan el
   ruido. Con n = 5 y ruido 20 % ni el ODE identifica nada
   (ρ R² −10.1). La implicación para E3 es directa: los
   contrafactuales con θ inferido de datos ruidosos solo son
   creíbles a través de β (y de μ fijado por literatura, no inferido).
4. **Fijar μ es lo que hace viable a B.** B > C en 16/16 escenarios
   (única diferencia significativa tras Holm). μ libre colapsa (R²
   −0.72 a n5, 0.24 a n20 en C) y arrastra ρ/α; con μ fijado en 0.105,
   ρ sube de 0.23 a 0.45 y α de 0.55 a 0.68 sin ruido. El coste es
   conocido y acotado: MAE de μ = 0.047, la dispersión de μ verdadero
   alrededor de 0.105. Para el artículo: B es el método; C es el
   control que justifica fijar μ.
5. **La conjunta está cerrada como vía para θ.** D es plana en GSI
   (0.468–0.485) y su error no depende de ningún factor del diseño;
   ni la física corregida ni λ la rescatan (PHYSICS_FIX_LAMBDA.md).
   La conjunta sirve para interpolar (RMSE denso 0.022 sin ruido),
   no para inferir θ. E (E1) es el piso histórico: 0.403–0.408.
6. **n_obs importa poco una vez que hay ruido; importa sin ruido.**
   Sin ruido, B sube de GSI 0.686 (n5) a 0.700–0.703 (n10–20): el
   salto es n5 → n10, luego se satura. Con ruido, la ANOVA por
   paciente da η² de n_obs ≤ 0.05. Para un estudio clínico, la
   conclusión práctica es: mejor 10 puntos limpios que 20 ruidosos.

## 7. Veredicto final de E2

**E2 queda cerrado.** El two-stage con IC `t_norm` y μ fijado (B)
**empata al ODE directo en GSI con ruido ≥10 % (8/8 escenarios) y
recupera β con R² ≥ 0.95 sin ruido**; no empata sin ruido (A 1.000
vs B 0.698) ni a 5 % (A 0.604 vs B 0.581). La BINN conjunta no
recupera θ ni con la física corregida (D: GSI 0.47–0.48, β R² 0.22).
ρ/α/μ solo se recuperan sin ruido (B: ρ 0.45, α 0.68) y colapsan con
ruido en todos los métodos incluido el ODE: el techo con ruido es del
problema de identificabilidad, no del método.

**Qué queda para el artículo:**
- T1 (recuperación paramétrica): filas sin ruido de §3.2 + MAE/NMAE/
  SMAPE de `benchmark_per_scenario.csv`.
- T2 (desempeño por escenario): tabla §3.1 (16 × 5 métodos).
- T3 (robustez): tabla §3.3 **con las advertencias del RI** (el RI de
  D es vacuo; el RI de β en B está arrastrado por n5; reportar los
  cocientes por n junto al RI).
- Relato: el valor de la BINN aparece con datos malos (ruido ≥10 %),
  no con datos perfectos; β como control positivo; μ fijado como
  decisión justificada (B > C 16/16, p Holm 0.0002); la conjunta
  como resultado negativo (D/E).
- No re-correr nada de E2: el factorial está completo y verificado
  (cobertura 5 × 16 × 32, 0 fallos en el trabajo nuevo, reproducción
  bit-exacta del piloto).
- **E3 queda pendiente** (no corrido aquí): contrafactuales con
  u(t) variando; con lo medido aquí, solo β (y μ fijado) son
  defendibles como θ inferido de datos ruidosos.

## 8. Limitaciones

- Un solo seed de entrenamiento por configuración (ensembles de 5
  miembros varían la inicialización de la red), igual que E1/E2.
  Las diferencias pequeñas de GSI (p. ej. B vs D, p Holm 0.19) podrían
  moverse con otro seed; la diferencia B > C (16/16) y el cruce
  ruido 5 % → 10 % son patrones en 16 escenarios, no un solo número.
- El GSI recorta R² a [0,1]: con R² muy negativos no distingue
  "malo" de "catastrófico" (ver §3.1). Las comparaciones con ruido
  alto deben leerse con el R² y el MAE al lado.
- El RI del Maestro promedia cocientes sin ponderar: un solo n
  catastrófico (n5) domina el índice (ver §3.3). Se reporta como
  está definido, con la descomposición por n.
- La correlación del GSI de A en ruido 0 % es 1.000 por construcción
  (datos limpios + modelo verdadero): el "empate sin ruido" era
  imposible a priori para cualquier método con red. El criterio 1 se
  formuló por eso solo sobre ruido ≥10 %.
- No se probó `early` para redes (decisión de diseño, no olvido),
  ni λ ≠ 1 para D en el factorial (λ = 1 es el default confirmado;
  el barrido λ ya mostró diferencias ≤0.012 entre 0.1–10).
- No se corrió E3; no se usaron datos reales; `train.py` sin cambios.

## 9. Archivos

En `e2/benchmark/`:

- `BENCHMARK.md` — este informe.
- `benchmark_driver.py` — driver del trabajo nuevo (partes `pilot`,
  `ic`, `joint`, `all`; reanudable).
- `benchmark_jobs.py` — envoltura de `train_ensemble` para D
  (añade `elapsed_s`).
- `compare_pilot.py` — verificación de reproducción del piloto.
- `analyze_benchmark.py` — agregación unificada + estadística.
- `benchmark_per_patient.csv` — θ por trabajo: 5 métodos × 16 esc. ×
  32 pac. × 4 par. (10 240 filas).
- `benchmark_per_scenario.csv` — R²/RMSE/MAE/NMAE/SMAPE/GSI por
  (método, escenario, parámetro) + GSI por escenario.
- `benchmark_traj.csv` — RMSE denso por trabajo (etapa 1 y θ ajustado).
- `benchmark_traj_scenario.csv` — RMSE denso medio por (método, escenario).
- `benchmark_ri.csv` — RI por (método, parámetro) con los R² por n.
- `benchmark_stats.json`, `benchmark_analysis.txt` — estadística
  completa y tablas de salida.
- `runs/E/equi_<esc>/<pac>/` — 386 trabajos B/C (`stage1.json`,
  `stage2.json`, `theta_stage1.csv`, `predictions.csv`); 384 nuevos +
  2 de reproducción del piloto.
- `runs/lam1.0/<esc>/<pac>/` — 386 trabajos D (`metrics.json`,
  `theta_inferred.csv`, `predictions.csv`); 384 nuevos + 2 de
  reproducción del piloto.
- `run_full.log`, `run_ic_full_meta.json`, `run_joint_full_meta.json`,
  `run_ic_pilot_meta.json`, `run_joint_pilot_meta.json` — registros
  (IC nuevo: 384 trabajos, 0 fallos; D nuevo: 384 trabajos, 0 fallos;
  piloto: 8 trabajos, reproducción exacta).

Fuentes reutilizadas (no re-corridas): `../ode_baseline/
ode_per_patient.csv`, `../ode_baseline/ode_per_scenario.csv`,
`../ic_construction/ic_per_patient.csv`, `../ic_construction/
ic_traj.csv`, `../physics_fix/lambda_merged_per_patient.csv`,
`../../binn/results/e1/e1_per_patient.csv`,
`../../binn/results/e1/e1_per_scenario.csv`.

Referencias: `docs/
documento-maestro-binns-gemelos-digitales-v1.0.md`,
`../../E1_RESULTS.md`, `../E2_IDENTIFIABILITY.md`,
`../twostage/TWO_STAGE.md`, `../ic_construction/IC_CONSTRUCTION.md`,
`../physics_fix/PHYSICS_FIX_LAMBDA.md`,
`../physics_fix/h3_repeat/H3_REPEAT.md`,
`../failure/WHY_BINN_FAILS.md`, `../../binn/train.py`,
`../../binn/models/binn_ensemble.py`,
`../ode_baseline/fit_ode.py`.
