# BASELINE ODE DIRECTO — E2, bloque 2

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs (Maestro v1.0)
**Fecha de ejecución:** 5–6 de diciembre de 2026
**Estado:** Malla completa ejecutada y verificada. Los números de este
informe son resultados reales medidos. Nada aquí es un resultado inventado.

---

## 1. Resumen ejecutivo y veredicto

**Pregunta:** ¿el fallo de E1 es del problema (el ODE directo tampoco
identifica theta) o de la BINN (el ODE directo sí identifica y la BINN no)?

**Respuesta: es mixto, y depende del ruido y del parámetro. No hay un
veredicto único.**

| Régimen | Veredicto |
|---|---|
| **Ruido 0 %** (los 4 n_obs, incluso n=5) | **Fallo de la BINN.** El ODE recupera theta exactamente: R² = 1.000 en rho, alpha, beta y mu, RMSE de theta ~1e-8. La BINN, con los mismos datos sin ruido, tiene R² ≤ 0 en los 4 parámetros (mejor caso mu −0.005). El problema es identificable; la arquitectura/entrenamiento de la BINN no lo identifica. |
| **Ruido 5 %** | **Mixto.** Beta: el ODE lo recupera (R² 0.92–0.99) y la BINN no (R² ≈ −2.5) → fallo de la BINN. Rho/alpha: el ODE solo los recupera con n=10 (R² 0.59/0.68) y falla en el resto → problema. Mu: el ODE falla en 3 de 4 n (R² < 0) → problema. |
| **Ruido 10–20 %** | **Fallo del problema (con una excepción).** El ODE directo tampoco identifica rho, alpha ni mu: R² de −0.3 a −12.8, thetas en los bounds, valles planos de SSE. La BINN tampoco, pero su R² "menos malo" (−0.03 a −0.09) no es recuperación: es contracción hacia la media. **Excepción: beta.** El ODE sigue recuperándolo (R² ≥ 0.70 en 13/16 escenarios; solo falla con n=5 y ruido ≥ 10 %) mientras la BINN lo sobreestima sistemáticamente (R² ≈ −2.5). Para beta, el fallo es de la BINN en toda la malla. |

**En una frase:** sin ruido, todo el fallo es de la BINN; con ruido,
rho, alpha y mu dejan de ser identificables por mínimos cuadrados
directos (fallo del problema), mientras que beta sigue siendo
identificable por el ODE y la BINN lo pierde en todos los escenarios
(fallo de la BINN).

**Números clave (media de los 16 escenarios, R²):**

| Parámetro | ODE | BINN-A (E1) |
|-----------|-----|-------------|
| ρ | −2.31 | −0.07 |
| α | −1.92 | −0.03 |
| β | **+0.64** | −2.52 |
| μ | −3.22 | −0.01 |

La media del ODE está dominada por el colapso con ruido alto; sin ruido
el ODE es 1.000 en todo y con ruido 5 % beta es 0.92–0.99. Leer la media
junto con la tabla por escenario (§4), no sola. El R² negativo grande
del ODE con ruido no significa "peor método que la BINN": significa que
el mínimo de mínimos cuadrados está lejos de la verdad (theta en los
bounds), mientras la BINN se queda cerca de la media y por eso su R²
se acerca a 0 sin recuperar nada. Ver §5.3.

**GSI (Maestro v1.0):** ODE 0.194–1.000, media 0.595 — responde
fuertemente al ruido (1.000 a ruido 0 %, 0.19–0.39 a ruido 20 %);
BINN-A 0.403–0.408, plano en toda la malla. **RI:** 0.0 en los 4
parámetros para el ODE (R² a 20 % ≤ 0 en promedio frente a R² a 0 %
≈ 1.0; la fórmula del Maestro recorta a [0, 1]). Matiz: beta conserva
R² 0.70–0.88 a ruido 20 % con n ≥ 10; su RI = 0.0 se debe al colapso
en n05_ruido20 (R² −2.74), que arrastra el promedio a negativo.

---

## 2. Método ejecutado

**Ajuste directo, sin red neuronal, sin pérdida física extra.**
Por paciente y escenario, `fit_ode.py`:

- **Sistema ODE** idéntico a `dataset/generate_synthetic.py` (Maestro
  v1.0): dT/dt = rho·T·(1−T/K) − alpha·E·T/(1+gamma·R);
  dE/dt = sigma + c·T·E/(h+T) − delta·E − mu·E·T;
  dR/dt = beta·T − kdeg·R (u(t)=0). Fijos: K=1.0, gamma=1.0, sigma=0.1,
  c=0.5, h=0.5, delta=0.1, kdeg=0.1, T0=0.1, E0=0.2, R0=0.0, t en
  [0, 30]. Solo se ajusta theta = {rho, alpha, beta, mu}.
- **Integración:** `solve_ivp` RK45, rtol=1e-7, atol=1e-9, en los
  tiempos observados.
- **Objetivo:** SSE crudo sin ponderar contra las observaciones:
  suma de (pred − obs)² sobre las 3 variables y todos los tiempos
  observados. `scipy.optimize.least_squares`, método 'trf',
  xtol=ftol=gtol=1e-10, max_nfev=300 por inicio.
- **Bounds:** rho [0.01, 1.0], alpha [0.01, 2.0], beta [0.001, 0.5],
  mu [0.001, 0.5] — más amplios que los rangos verdaderos
  (rho [0.1, 0.5], alpha [0.1, 1.0], beta [0.01, 0.2], mu [0.01, 0.2]),
  como exige la tarea. Ningún inicio usa el theta verdadero.
- **Multi-start determinista, 4 inicios por ajuste** (mínimo exigido: 3):
  mid (0.30, 0.55, 0.105, 0.105), low (0.15, 0.20, 0.030, 0.030),
  high (0.45, 0.90, 0.180, 0.180), bcenter (0.505, 1.005, 0.2505,
  0.2505). Se conserva el ajuste con menor SSE final.
- **Datos:** solo `t` y `*_obs` para ajustar. Las columnas `*_clean`
  solo se usan para evaluar la trayectoria (igual que en E1).

**Malla ejecutada (más que el mínimo exigido):** los 16 escenarios
(n_obs 5/10/15/20 × ruido 0/5/10/20 %) × 32 pacientes = **512 ajustes,
512/512 éxitos, 0 fallos**. El mínimo pedido (P000–P015 en 4 escenarios
clave) está incluido en la malla completa.

**Ejecución real:** bloque clave (n10/n20 × ruido 00/10, 128 ajustes)
274.3 s; resto (384 ajustes) 531.9 s; total exitoso **806 s (~13.4 min)**,
4 workers. Una primera corrida completa se perdió por un reinicio del
entorno a los ~12 min sin haber guardado nada (el script escribía los
resultados solo al final); se corrigió a escritura incremental por
ajuste con reanudación (`--force` para rehacer) y se reejecutó en dos
bloques. Tiempo perdido por el incidente: ~12 min de cómputo, sin
efecto sobre los resultados (la corrida perdida no guardó ningún
archivo). Versiones: Python 3.12.3, scipy 1.18.1, numpy 2.5.5,
pandas 3.1.2, venv `binns-v1/.venv`.

**Agregación:** `aggregate_ode.py` → `ode_per_scenario.csv`,
`ode_per_patient.csv`, `ode_comparison.csv`, `ode_stats.json`.

---

## 3. Fórmulas (idénticas al protocolo E1 §6)

Por parámetro y escenario, sobre los 32 pacientes (y = verdadero,
ŷ = estimado):

- **R²** = 1 − Σ(y−ŷ)² / Σ(y−ȳ)².
- **RMSE** = √(media((y−ŷ)²)). **MAE** = media(|y−ŷ|).
- **NMAE** = MAE / (máx(y) − mín(y)) en ground_truth.
- **SMAPE (%)** = media de 200·|y−ŷ| / (|y|+|ŷ|); término 0 si el
  denominador es 0.
- **GSI** (Maestro v1.0): score_p = (R²_p recortado a [0,1] +
  (1−NMAE_p) + (1−SMAPE_p/100)) / 3; GSI = promedio_p(score_p).
- **RI** (Maestro v1.0): promedio sobre n de
  (R²_{p,n,20%} / R²_{p,n,0%}), recortado a [0,1]; si R² a 0 % ≤ 0
  en un n, ese n se excluye.
- **RMSE de trayectoria vs limpia:** rmse aplanado sobre T/E/R en los
  puntos observados (definición idéntica a E1, `binn/train.py:150`) y
  RMSE denso en malla de 61 puntos vs `trajectories_clean.csv`.
- **Correlación** Pearson entre theta verdadero y estimado (diagnóstico,
  no métrica primaria del protocolo).

Las cifras BINN-A de las tablas de comparación se copian de
`binn/results/e1/e1_per_scenario.csv` y `e1_per_patient.csv`; no se
recalculan ni se inventan.

---

## 4. Resultados del ODE

### 4.1 Tabla T1-ODE — R² por parámetro y escenario

| Escenario | ρ | α | β | μ | GSI ODE | GSI BINN-A |
|-----------|----|----|----|----|---------|------------|
| n05_ruido00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 |
| n05_ruido05 | −5.024 | −3.671 | 0.921 | −1.123 | 0.494 | 0.407 |
| n05_ruido10 | −3.638 | −5.361 | −0.119 | −12.776 | 0.269 | 0.406 |
| n05_ruido20 | −10.102 | −7.828 | −2.738 | −11.345 | 0.194 | 0.403 |
| n10_ruido00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.406 |
| n10_ruido05 | 0.594 | 0.684 | 0.969 | −1.078 | 0.710 | 0.406 |
| n10_ruido10 | −2.408 | −2.404 | 0.919 | −2.446 | 0.463 | 0.407 |
| n10_ruido20 | −7.243 | −6.013 | 0.699 | −7.556 | 0.359 | 0.408 |
| n15_ruido00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 |
| n15_ruido05 | −0.426 | −0.615 | 0.964 | −0.598 | 0.569 | 0.407 |
| n15_ruido10 | −0.302 | −0.236 | 0.956 | −4.584 | 0.534 | 0.408 |
| n15_ruido20 | −5.591 | −3.875 | 0.875 | −6.454 | 0.369 | 0.408 |
| n20_ruido00 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.407 |
| n20_ruido05 | −0.357 | −0.824 | 0.985 | 0.330 | 0.642 | 0.407 |
| n20_ruido10 | −1.284 | −0.883 | 0.954 | −4.135 | 0.532 | 0.407 |
| n20_ruido20 | −5.188 | −3.726 | 0.843 | −3.742 | 0.386 | 0.407 |

Lecturas de la tabla:

- **Ruido 0 %: recuperación exacta en los 4 escenarios.** R² = 1.000
  (valores sin redondear: 0.9999999–1.0000000) en los 4 parámetros y
  con n=5, n=10, n=15 y n=20. RMSE de theta a ruido 0 %: rho 3.5e-08,
  alpha 5.2e-08, beta 5.0e-09, mu 3.8e-08 (n05; valores similares en
  los demás n). Con datos sin ruido, 5 observaciones × 3 variables =
  15 números determinan exactamente los 4 parámetros: el sistema es
  estructuralmente identificable y el ajuste directo lo demuestra.
- **Beta resiste el ruido.** R² de beta: 0.92–0.99 a ruido 5 %,
  0.92–0.96 a ruido 10 % (salvo n05_ruido10, −0.12), 0.70–0.88 a
  ruido 20 % con n ≥ 15 (n10_ruido20 queda en 0.699; n05_ruido20,
  −2.74). En total, R² ≥ 0.70 en 13/16 escenarios. NMAE de beta a
  ruido 10 %: 0.046–0.060; SMAPE 9–11 %. Es el único parámetro que
  el ODE recupera con ruido en casi toda la malla.
- **Rho y alpha colapsan a partir de ruido 10 %.** A ruido 5 % solo
  se recuperan con n=10 (R² 0.59/0.68); a ruido 10 % ya son
  negativos en los 4 n (−0.24 a −2.41); a ruido 20 %, −3.7 a −10.1.
  Correlación verdadero–estimado (media 16 escenarios): rho 0.61,
  alpha 0.73 — hay señal parcial, pero sesgada y con varianza
  enorme, así que el R² de identidad es muy negativo.
- **Mu es el peor parámetro para el ODE.** R² medio −3.22; solo un
  escenario positivo (n20_ruido05, +0.33). SMAPE medio 74.2 %.
  Mu cae al bound inferior (0.001) en 114/512 ajustes (22 %).

### 4.2 Tabla T2-ODE — GSI por escenario

GSI ODE: 1.000 a ruido 0 % en los 4 n; 0.49–0.71 a ruido 5 %;
0.27–0.53 a ruido 10 %; 0.19–0.39 a ruido 20 %. Media 0.595,
mínimo 0.194 (n05_ruido20), máximo 1.000. A diferencia de la BINN
(GSI 0.403–0.408, plano), el GSI del ODE **sí responde al factorial**:
cae monótonamente con el ruido y crece con n_obs a ruido fijo. Eso
es lo que se esperaría de un estimador honesto: el GSI plano de la
BINN era síntoma de que su theta no respondía a los datos.

### 4.3 Tabla T3-ODE — RI por parámetro

| Parámetro | RI ODE |
|-----------|--------|
| ρ | 0.0 |
| α | 0.0 |
| β | 0.0 |
| μ | 0.0 |

RI = 0.0 en los 4 parámetros por la definición del Maestro
(promedio de R² a 20 % / R² a 0 % ≈ 1.0, recortado a [0, 1]): los
cocientes a 20 % son negativos en casi todos los n, así que el
promedio es ≤ 0 y se recorta a 0. Igual que en E1, RI no discrimina
cuando la recuperación a 0 % es perfecta y a 20 % es nula; el
número correcto es 0.0, no un sustituto. Matiz (no RI): beta
conserva R² 0.70–0.88 a ruido 20 % con n ≥ 10; su RI se hunde por
el n05_ruido20 (−2.74).

### 4.4 Ajuste de trayectorias (disociación, igual que en E1)

RMSE de trayectoria vs limpia (puntos observados), media por escenario:

| Ruido | ODE | BINN-A |
|-------|-----|--------|
| 0 % | 0.000003 | 0.029 |
| 5 % | 0.011–0.027 | 0.034–0.045 |
| 10 % | 0.022–0.049 | 0.044–0.075 |
| 20 % | 0.044–0.074 | 0.076–0.136 |

Media de los 16 escenarios: ODE 0.027 (denso 0.028) vs BINN-A 0.056
(denso 0.052). El ODE ajusta las trayectorias mejor que la BINN en
todos los escenarios, como es esperable (minimiza directamente el
SSE de las observaciones), y aun así no recupera theta con ruido:
**la disociación ajuste ≠ inferencia se confirma también para el
estimador directo.** Un RMSE de trayectoria de 0.03 a ruido 10 %
convive con R² de rho de −2.4.

### 4.5 Diagnósticos: bounds y multi-start

- **Theta en bounds (512 ajustes):** mu en el bound inferior
  (0.001) 114 veces y en el superior 12; rho en bounds 48 veces
  (27 inferior, 21 superior); alpha en el superior 18 veces; beta
  casi nunca (1 vez). Por escenario: a ruido 0 %, 0 ajustes en
  bounds; a ruido 20 %, mu en bound en 13–16 de 32 pacientes por
  escenario. El mínimo de mínimos cuadrados empuja mu a cero y rho
  a los extremos: el estimador "quiere" apagar el agotamiento
  inmune y compensar con proliferación/citotoxicidad extremas.
- **Multi-start:** los 4 inicios coinciden (mismo theta, dispersión
  < 1e-6) en 298/512 ajustes y discrepan en 214/512. El desacuerdo
  es 0/32 a ruido 0 % en los 4 n y crece con el ruido (18–28/32 a
  ruido 20 %). Crucial: la brecha SSE relativa mediana entre inicios
  es ~1e-12: **thetas distintos con SSE prácticamente idéntico**.
  No son mínimos locales de distinta calidad; es un valle plano del
  SSE: varias combinaciones de theta ajustan los datos igual de bien
  (dentro de la precisión numérica) y el optimizador se detiene en
  puntos distintos del valle según el inicio. Es evidencia directa
  de no-identificabilidad práctica con ruido, no de un fallo del
  optimizador. A ruido 0 % los 4 inicios convergen al mismo theta
  exacto en los 128 ajustes.

---

## 5. Comparación directa ODE vs BINN-A

### 5.1 Escenarios clave (los 4 exigidos por la tarea)

**n10, ruido 0 %** — traj RMSE: ODE 0.000003 vs BINN 0.0299

| Param | ODE R² | BINN R² | ODE NMAE | BINN NMAE | ODE SMAPE | BINN SMAPE |
|-------|--------|---------|----------|-----------|-----------|------------|
| ρ | 1.000 | −0.074 | 0.000 | 0.258 | 0.0 | 31.5 |
| α | 1.000 | −0.031 | 0.000 | 0.254 | 0.0 | 39.1 |
| β | 1.000 | −2.567 | 0.000 | 0.464 | 0.0 | 66.6 |
| μ | 1.000 | −0.003 | 0.000 | 0.268 | 0.0 | 51.1 |

**n20, ruido 0 %** — traj RMSE: ODE 0.000002 vs BINN 0.0287

| Param | ODE R² | BINN R² | ODE NMAE | BINN NMAE | ODE SMAPE | BINN SMAPE |
|-------|--------|---------|----------|-----------|-----------|------------|
| ρ | 1.000 | −0.059 | 0.000 | 0.257 | 0.0 | 31.4 |
| α | 1.000 | −0.027 | 0.000 | 0.253 | 0.0 | 39.0 |
| β | 1.000 | −2.523 | 0.000 | 0.461 | 0.0 | 66.3 |
| μ | 1.000 | −0.005 | 0.000 | 0.268 | 0.0 | 51.2 |

**n10, ruido 10 %** — traj RMSE: ODE 0.0300 vs BINN 0.0548

| Param | ODE R² | BINN R² | ODE NMAE | BINN NMAE | ODE SMAPE | BINN SMAPE |
|-------|--------|---------|----------|-----------|-----------|------------|
| ρ | −2.408 | −0.093 | 0.422 | 0.259 | 56.5 | 31.6 |
| α | −2.404 | −0.028 | 0.360 | 0.255 | 40.6 | 39.4 |
| β | 0.919 | −2.515 | 0.060 | 0.460 | 11.0 | 66.3 |
| μ | −2.446 | 0.004 | 0.434 | 0.267 | 100.2 | 51.0 |

**n20, ruido 10 %** — traj RMSE: ODE 0.0219 vs BINN 0.0438

| Param | ODE R² | BINN R² | ODE NMAE | BINN NMAE | ODE SMAPE | BINN SMAPE |
|-------|--------|---------|----------|-----------|-----------|------------|
| ρ | −1.284 | −0.055 | 0.273 | 0.256 | 30.4 | 31.3 |
| α | −0.883 | −0.029 | 0.222 | 0.253 | 22.8 | 39.0 |
| β | 0.954 | −2.504 | 0.046 | 0.459 | 9.1 | 66.2 |
| μ | −4.135 | −0.008 | 0.506 | 0.269 | 90.5 | 51.2 |

Correlación verdadero–estimado en n20_ruido10: ODE rho 0.53, alpha
0.75, beta 0.98, mu 0.12; BINN rho 0.37, alpha 0.73, beta −0.02,
mu −0.02. En n10_ruido10: ODE beta 0.96 vs BINN 0.06.

### 5.2 Medias de los 16 escenarios

| Param | R² ODE | R² BINN | NMAE ODE | NMAE BINN | SMAPE ODE | SMAPE BINN | RMSE ODE | RMSE BINN |
|-------|--------|---------|----------|-----------|-----------|------------|----------|-----------|
| ρ | −2.31 | −0.07 | 0.325 | 0.258 | 36.5 | 31.5 | 0.171 | 0.121 |
| α | −1.92 | −0.03 | 0.268 | 0.254 | 28.2 | 39.2 | 0.307 | 0.225 |
| β | 0.64 | −2.52 | 0.062 | 0.460 | 10.8 | 66.3 | 0.016 | 0.085 |
| μ | −3.22 | −0.01 | 0.374 | 0.268 | 74.2 | 51.2 | 0.090 | 0.054 |

### 5.3 Cómo leer que el R² del ODE sea "peor" que el de la BINN con ruido

A ruido 10–20 %, el R² de rho/alpha/mu del ODE (−1 a −12) es mucho
más negativo que el de la BINN (−0.03 a −0.09). Eso **no** significa
que la BINN recupere mejor. R² = 0 es predecir la media; R² muy
negativo es predecir lejos de la verdad con varianza grande. La BINN
predice theta casi constante cerca de la media (E1: std inferida
0.003–0.032 frente a std verdadera 0.046–0.225), así que su error es
el de predecir la media y su R² ≈ 0. El ODE, en cambio, encuentra el
mínimo de SSE, que con ruido está lejos de la verdad (thetas en los
bounds, p. ej. rho = 1.0, mu = 0.001), con errores mucho mayores que
la varianza verdadera. El ODE es el estimador honesto del problema
de mínimos cuadrados: su fracaso demuestra que **el mínimo de SSE no
está en el theta verdadero cuando hay ruido** — el problema, no el
método. La BINN "falla menos" en R² solo porque no se mueve de la
media; tampoco recupera nada (su correlación con la verdad en beta es
0.05, en mu −0.01). Ninguno de los dos identifica rho/alpha/mu con
ruido ≥ 10 %.

---

## 6. Veredicto parámetro por parámetro

- **ρ (proliferación): mixto.** Identificable sin ruido (ODE R² =
  1.000; BINN −0.06 → fallo de la BINN). Con ruido 5 % solo se
  recupera con n=10 (R² 0.59); con ruido ≥ 10 % ningún método lo
  recupera (ODE −0.3 a −10.1, BINN ≈ −0.05) → fallo del problema.
- **α (citotoxicidad): mixto, igual que rho.** Sin ruido, ODE 1.000
  vs BINN −0.03 → fallo de la BINN. Con ruido ≥ 10 %, ambos fallan
  (ODE −0.24 a −7.8) → fallo del problema. Es el parámetro con más
  señal parcial en ambos métodos (corr ODE media 0.73, BINN 0.74 en
  n20_ruido00), pero contraída/sesgada, sin recuperación de identidad.
- **β (resistencia): fallo de la BINN en toda la malla.** El ODE lo
  recupera con R² 0.92–1.00 a ruido 0–5 %, 0.92–0.96 a ruido 10 %
  con n ≥ 10 (salvo n05_ruido10, −0.12) y 0.70–0.88 a ruido 20 %
  con n ≥ 15 (0.699 con n10, −2.74 con n05); media +0.64,
  NMAE medio 0.062, SMAPE 10.8 %. La BINN lo sobreestima
  sistemáticamente (0.161 inferido vs 0.090 verdadero en n20_ruido00;
  R² ≈ −2.5 en los 16 escenarios). **Esto invierte H4 de E1:** beta
  no es el menos identificable; para el estimador directo es el MÁS
  identificable. Su información está en la trayectoria de R, que
  acumula beta·T y es poco ambigua.
- **μ (agotamiento): fallo del problema con ruido; fallo de la BINN
  sin ruido.** Sin ruido el ODE lo recupera exactamente (R² = 1.000)
  y la BINN no (−0.005, predicción casi constante 0.104 ± 0.003).
  Con ruido, el ODE es el peor parámetro (R² medio −3.22, 114/512
  ajustes en el bound inferior 0.001): mu actúa solo vía −mu·E·T en
  dE/dt, un término pequeño frente al ruido de E (que llega a ~4.7),
  así que el SSE apenas lo ve y el mínimo lo apaga a cero. La BINN
  tampoco lo recupera (R² ≈ 0 por contracción a la media).

**Consecuencia para E1:** el resultado negativo de E1 no puede
atribuirse solo a la BINN ni solo al problema. La parte atribuible a
la BINN es real y grande: con datos sin ruido, un ajuste directo
recupera todo y la BINN nada, y en beta la BINN pierde en todos los
escenarios un parámetro que el ODE recupera con ruido. La parte
atribuible al problema también es real: con ruido ≥ 10 %, rho, alpha
y mu no los recupera ni el estimador directo de máxima verosimilitud
(SSE) — hay valles planos y mínimos en los bounds — así que ningún
método basado en estos datos (BINN, ODE o NN) puede recuperarlos sin
cambiar el diseño de muestreo, el prior o la ponderación. E2 debe
reportar ambas cosas, no elegir una.

---

## 7. Limitaciones

- **SSE sin ponderar.** El objetivo es la suma cruda en unidades
  físicas; E domina la escala (máx ~4.7 frente a T ~0.5 y R ~0.3).
  Eso penaliza sobre todo a mu (que actúa sobre E) y a rho/alpha
  (que actúan sobre T). Un SSE ponderado por variable o por escala
  podría recuperar mejor rho/alpha/mu con ruido; no se probó aquí
  porque la tarea fija SSE contra las observaciones, y cambiar la
  ponderación es otro experimento (propuesta para E2, bloque
  siguiente). El veredicto "fallo del problema" vale para el SSE
  crudo; con otra ponderación podría matizarse.
- **Bounds amplios, no informativos.** Los bounds [0.01, 1.0] /
  [0.01, 2.0] / [0.001, 0.5] / [0.001, 0.5] permiten thetas muy lejos
  del rango verdadero; el mínimo cae en ellos con ruido. Un prior o
  bounds iguales al rango verdadero mejorarían los números, pero
  serían hacer trampa con información que el experimento no debe usar.
- **Datos 100 % sintéticos, un solo sistema ODE y un solo rango de
  parámetros.** Nada de esto dice nada sobre pacientes reales.
- **Sin extrapolación temporal:** evaluación dentro de [0, 30].
- **Tolerancias de integración** (rtol 1e-7) menores que las del
  dataset (1e-8); el error de integración (~1e-6 en trayectoria a
  ruido 0 %) es despreciable frente a las métricas, y a ruido 0 % la
  recuperación es exacta a 1e-8, lo que valida la precisión.
- **RI = 0.0** en los 4 parámetros es el valor correcto según la
  fórmula del Maestro, pero no discrimina (ver §4.3).

---

## 8. Recomendación para el resto de E2 y para el artículo

1. **No presentar E1 como "la BINN falla" a secas.** La frase
   correcta: "sin ruido, el ajuste ODE directo recupera theta
   exactamente (R² = 1.000) y la BINN no (R² ≤ 0); con ruido ≥ 10 %,
   ni el ODE directo identifica rho/alpha/mu, salvo beta (R² 0.70–
   0.99), que la BINN pierde en toda la malla".
2. **Profile likelihood por parámetro** (bloque 1 de E2) debe
   confirmar el valle plano visto aquí (inicios distintos, mismo SSE)
   con curvas formales, sobre todo para mu y rho.
3. **Variar el diseño de muestreo** (bloque 3): tiempos concentrados
   en la fase temprana (rho, alpha) y en la fase de resistencia
   (beta), y más puntos donde E·T es grande (mu). El factorial de E1
   muestra que más puntos equiespaciados no ayudan; el ODE muestra
   que con ruido el problema es la información, no el número de
   puntos.
4. **Probar SSE ponderado por variable** como variante documentada
   del baseline: si rho/alpha/mu se recuperan con ponderación, el
   "fallo del problema" es en parte un artefacto de escala.
5. **Beta como control positivo:** cualquier método que se proponga
   en E2 debe recuperar beta al menos como el ODE (R² ≥ 0.9 a ruido
   10 % con n ≥ 10); si no lo hace, el método está por debajo del baseline.

---

## 9. Archivos

- Informe: `e2/ode_baseline/ODE_BASELINE_REPORT.md`
  (este archivo)
- Código: `e2/ode_baseline/fit_ode.py`,
  `e2/ode_baseline/aggregate_ode.py`,
  `e2/ode_baseline/README.md`
- Resultados: `e2/ode_baseline/ode_per_patient.csv`
  (2 048 filas), `ode_per_scenario.csv` (16 filas),
  `ode_comparison.csv` (64 filas), `ode_stats.json`
- Ajustes crudos: `e2/ode_baseline/fits/<escenario>/
  <paciente>/fit.json` (512), `fits/fits_summary.csv`,
  `fits/run_meta.json`, `fit_chunk1.log`, `fit_chunk2.log`
- Referencias (solo lectura): `docs/documento-maestro-
  binns-gemelos-digitales-v1.0.md`, `E1_RESULTS.md`,
  `protocolo-e1.md`,
  `dataset/README.md`,
  `dataset/generate_synthetic.py`,
  `binn/results/e1/e1_per_scenario.csv`,
  `binn/results/e1/e1_per_patient.csv`
