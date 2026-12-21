# Calibración conformal para la BINN — piloto antes de E1

Fecha: 5 de diciembre de 2026. Maestro v1.0, sin cambios de diseño.
No es un resultado de E1: es un piloto con n=1 paciente por diseño
temporal y n=3 pacientes en el diseño por pacientes, 500 épocas,
5 miembros por ensemble. Sin datos reales.

## 1. Pregunta

El ensemble colapsa (UQ_FIX.md): en P000 el PICP del intervalo del
95 % (media ± 1.96·std) es 0.03 (A) y 0.65 (C). ¿La calibración
conformal split cierra el PICP hacia 0.95 sin que el MPIW se dispare
a un intervalo inútil? ¿Funciona mejor sobre A o sobre C? ¿Se
mantiene la recuperación de rho de A?

## 2. Método

### 2.1 Protocolo anti-fuga

- Los 10 puntos de observación del escenario son de ENTRENAMIENTO
  del ensemble y nunca entran en calibración ni en test.
- Calibración y test se construyen sobre la trayectoria LIMPIA densa
  (`trajectories_clean.csv`, 301 puntos, t en [0, 30] paso 0.1),
  evaluada en la malla de `predictions.csv` (61 puntos, paso 0.5),
  excluyendo los tiempos de entrenamiento (en la malla coinciden
  0, 10, 20 y 30). La y verdadera es la trayectoria limpia, no la
  observación ruidosa: la calibración mide error de trayectoria, no
  ruido de medida.
- (a) **Temporal, un paciente (P000):** calibración t ≤ 15 (n_cal=29),
  test t > 15 (n_test=28). Se reutilizan los ensembles ya entrenados
  de UQ_FIX (A y C, n10_noise00 y n10_noise10). Sin reentrenar.
- (b) **Por pacientes:** cada paciente tiene SU PROPIO ensemble
  (entrenado con sus 10 observaciones; 12 entrenamientos nuevos de
  ~35 s: A y C × P001, P002, P003 × 2 escenarios). El cuantil se
  agrupa (pool) con los scores de calibración de P001+P002
  (n_cal=58) y se aplica al paciente de test P003 (n_test=28).
  No es transferencia de un modelo entre pacientes: es transferencia
  del CUANTIL entre pacientes. Sensibilidad: calibración temporal
  propia de P001, P002 y P003.

Advertencia: el split temporal viola la intercambiabilidad que
exige el conformal clásico (calibración temprana, test tardío; la
distribución del error cambia con t). Los resultados se reportan
como piloto, no como garantía de cobertura.

### 2.2 Scores y cuantil

Score primario, normalizado, por variable v ∈ {T, E, R}:

    s_i = |y_i − media_i| / max(std_i, 0.001)

El piso 0.001 evita dividir por ~0 (los std del ensemble llegan a
~0.0004). Score secundario, absoluto (sensibilidad, solo P000):

    s_i = |y_i − media_i|

Cuantil conformal al 95 % (alpha = 0.05), por variable, con
corrección de muestra finita:

    level = ceil((n_cal + 1) · 0.95) / n_cal
    q = cuantil(level) de {s_i}, método 'higher' (conservador)

Con n_cal = 29, level = ceil(31·0.95)/29 = 30/29 → 1.0, es decir
**q = max(s_cal)**. Con n_cal = 58 (pool), level = 58/60 = 0.9667.

Intervalo calibrado (normalizado): `media ± q · max(std, 0.001)`.
Intervalo calibrado (absoluto): `media ± q_abs`.

La media no se toca: el RMSE es idéntico antes y después de
calibrar (verificado en todas las corridas). La ECE se calcula con
sigma efectivo = q·max(std, piso)/1.96 (normalizado) o q_abs/1.96
(absoluto), para que el nivel 95 % calibrado corresponda a z=1.96.

### 2.3 Código y reproducibilidad

- `binn/calibration/conformal.py` (librería + CLI) y
  `binn/calibration/run_conformal.py` (driver de los dos diseños).
- Comandos: `python calibration/conformal.py --predictions ... --patient
  P000 --scenario scenario_n10_noise00.csv --out-dir ...` y
  `python calibration/run_conformal.py` (~7 min, 12 entrenamientos).
- Resultados: `binn/results/conformal/` — `summary.csv`,
  `summary.json`, un `conformal_metrics.json` por corrida y los
  ensembles entrenados para (b) en `results/conformal/train/`.

## 3. Resultados medidos

PICP medio = promedio de PICP(T, E, R). MPIW medio = promedio de
MPIW(T, E, R). Test: 28 puntos densos limpios, t > 15.

### 3.1 Diseño (a) — temporal, P000, score normalizado

| Variante | Escenario | q (T, E, R) | PICP base → cal | MPIW base → cal | ECE base → cal | RMSE | err rho |
|----------|-----------|-------------|-----------------|-----------------|----------------|------|---------|
| A | n10_noise00 | 35.4, 25.5, 25.6 | 0.10 → **1.00** | 0.009 → 0.126 | 0.47 → 0.09 | 0.020 | +0.009 |
| A | n10_noise10 | 31.4, 36.7, 31.6 | 0.12 → **1.00** | 0.015 → 0.254 | 0.47 → 0.19 | 0.036 | +0.017 |
| C | n10_noise00 | 2.0, 2.4, 5.1 | 0.52 → 0.81 | 0.105 → 0.142 | 0.29 → 0.20 | 0.038 | −0.086 |
| C | n10_noise10 | 2.9, 2.3, 6.0 | 0.76 → 0.99 | 0.244 → 0.310 | 0.10 → 0.10 | 0.032 | −0.083 |

PICP calibrado por variable, diseño (a): A cubre 1.00 en las tres
variables en ambos escenarios. C ruido 0 %: T 0.68, E 0.75, R 1.00;
C ruido 10 %: T 1.00, E 1.00, R 0.96. En C, E es la variable con el
MPIW calibrado más ancho (0.29 en ruido 0 %, 0.73 en ruido 10 %).

### 3.2 Diseño (a) — score absoluto como sensibilidad (P000)

| Variante | Escenario | q_abs (T, E, R) | PICP cal | MPIW cal |
|----------|-----------|-----------------|----------|----------|
| A | n10_noise00 | 0.102, 0.050, 0.081 | 1.00 | 0.155 |
| A | n10_noise10 | 0.130, 0.086, 0.078 | 0.89 | 0.195 |
| C | n10_noise00 | 0.096, 0.061, 0.078 | 0.89 | 0.156 |
| C | n10_noise10 | 0.123, 0.116, 0.086 | 0.99 | 0.216 |

El score absoluto está más cerca de 0.95 que el normalizado en 3 de
4 casos y con MPIW comparable o menor (A ruido 10 %: 0.89 con 0.195
frente a 1.00 con 0.254). Razón: el std del ensemble no sigue al
error real, así que dividir por él hace que q lo fije un solo punto
atípico; el error absoluto usa directamente la escala del error.

### 3.3 Diseño (b) — pool P001+P002 → test P003, score normalizado

| Variante | Escenario | q (T, E, R) | PICP base → cal | MPIW base → cal | ECE base → cal | RMSE | err rho (P003) |
|----------|-----------|-------------|-----------------|-----------------|----------------|------|----------------|
| A | n10_noise00 | 68.2, 24.2, 25.2 | 0.06 → 0.99 | 0.010 → 0.191 | 0.48 → 0.15 | 0.022 | +0.056 |
| A | n10_noise10 | 40.2, 82.8, 53.0 | 0.06 → 0.98 | 0.008 → 0.264 | 0.49 → 0.06 | 0.046 | +0.045 |
| C | n10_noise00 | 3.0, 3.1, 5.5 | 0.68 → **0.94** | 0.159 → 0.266 | 0.21 → 0.04 | 0.053 | −0.049 |
| C | n10_noise10 | 3.6, 3.8, 5.6 | 0.68 → 1.00 | 0.299 → 0.585 | 0.19 → 0.06 | 0.074 | −0.057 |

PICP calibrado por variable, pool: C ruido 0 %: T 1.00, E 0.82,
R 1.00; C ruido 10 %: 1.00 en las tres, pero con MPIW(E) = 1.49
(un intervalo de E de ancho 1.49 sobre una variable que va de ~0 a
4.7). A pool: T y R en 1.00, E en 0.93–0.96.

### 3.4 Sensibilidad — calibración temporal propia, P001–P003

- A: PICP calibrado 0.93–1.00 en los 6 casos (2 escenarios × 3
  pacientes), MPIW ×10–60 respecto al baseline.
- C: PICP calibrado 0.67–1.00. Los peores: P002 ruido 0 % (0.67,
  T apenas 0.07) y P002 ruido 10 % (0.67, T 0.00). Es decir, con
  calibración propia y n_cal=29, C a veces sigue sin cubrir en T.
- q normalizado de A llega a 235 (E, P003 ruido 10 %): un solo
  punto de calibración con std diminuto y error grande fija q para
  toda la variable. Es el síntoma de que el score normalizado es
  inestable cuando el ensemble colapsa.

### 3.5 Recuperación de rho: P000 era un caso afortunado

Errores de rho (media del ensemble − verdadero), 500 épocas:

| Paciente | rho verdadero | A ruido 0 % / 10 % | C ruido 0 % / 10 % |
|----------|---------------|--------------------|--------------------|
| P000 | 0.410 | +0.009 / +0.017 | −0.086 / −0.083 |
| P001 | 0.276 | +0.101 / +0.091 | +0.016 / +0.006 |
| P002 | 0.443 | −0.043 / −0.043 | −0.131 / −0.137 |
| P003 | 0.379 | +0.056 / +0.045 | −0.049 / −0.057 |

La calibración conformal no toca theta, así que no cambia estos
errores. Pero el piloto muestra que "A recupera rho" era una
afirmación de P000, no general: en P001–P003, A erra rho entre
0.04 y 0.10, y C entre 0.01 y 0.14 según el paciente. Ninguna
variante recupera rho de forma fiable en los 4 pacientes.

## 4. Lectura: por qué no cierra en 0.95

1. **n_cal es demasiado pequeño.** Con n_cal=29, la corrección de
   muestra finita obliga a q = max(s_cal): el intervalo lo fija el
   peor punto de calibración. Eso sobrecubre (A: 0.98–1.00) y a la
   vez es frágil: en C temporal, un solo paciente (P002) deja el
   PICP en 0.67 porque su error en T en test supera al máximo de
   su calibración.
2. **El error es sesgo sistemático, no ruido aleatorio.** La red
   no ajusta bien la condición inicial (en P000/A, T(0) predicho
   0.22 frente a 0.10 real; R(0) 0.09 frente a 0.0) y el sesgo
   cambia con t. El conformal ensancha un intervalo alrededor de
   una media sesgada: cubre, pero a costa de MPIW ×14–33 en A.
   Calibrar no corrige el sesgo; solo lo esconde con ancho.
3. **El std del ensemble no mide el error.** En A, std ≈ 0.002
   mientras el error es ~0.02–0.05, así que el score normalizado
   es 20–235 y q es inestable. El score absoluto se comporta
   mejor en P000 (PICP 0.89–0.99, MPIW menor o igual).
4. **El split temporal rompe la intercambiabilidad.**
   Calibración en t ≤ 15 y test en t > 15: si el error crece o
   cambia de forma con t, la cobertura en test no tiene por qué
   ser 0.95 aunque la calibración sea correcta en su ventana.
5. **MPIW: el precio.** A+conformal: MPIW medio 0.07–0.52
   (×10–60). C+conformal pool: 0.27 en ruido 0 % (aceptable) y
   0.59 en ruido 10 % (E con ancho 1.49, poco útil).

## 5. Veredicto

**La calibración conformal no cierra el PICP en 0.95 de forma
limpia. Lo convierte en sobrecobertura en A (0.98–1.00) y en
cobertura irregular en C temporal (0.67–1.00). El mejor compromiso
medido es C + conformal agrupado (pool): PICP 0.94 en ruido 0 % y
1.00 en ruido 10 %, con MPIW 0.27 y 0.59.**

- No hay cambio de default: A sigue siendo el default para
  recuperación de parámetros (UQ_FIX), y el conformal es una capa
  de reporte encima, no un arreglo del ensemble.
- Si E1 debe reportar PICP, la opción medida menos mala es
  **C + conformal agrupado por pacientes, score normalizado**,
  reportando PICP/MPIW por variable (T y R bien, E débil en ruido
  10 %) y sin mezclar con A. Pero ni esa opción es "PICP = 0.95":
  es 0.94–1.00 con intervalos anchos en E.
- El score absoluto merece probarse como primario en E1: en P000
  dio PICP 0.89–0.99 con MPIW menor o igual que el normalizado.
  No se probó en el diseño (b); es un pendiente, no un resultado.

## 6. Recomendación concreta para E1

1. **No correr E1 completo con A+conformal como UQ principal:**
   PICP ≈ 1.00 con MPIW ×20 es un intervalo que admite que el
   modelo no sabe dónde está la trayectoria. Escondería el sesgo.
2. **Antes de E1, atacar la causa raíz (sesgo), no solo el ancho:**
   (a) imponer o penalizar la condición inicial T(0), E(0), R(0)
   en la pérdida; (b) escalado por variable en la pérdida de datos
   (E domina hoy); (c) más épocas / mayor lr de theta para C, a ver
   si cierra su sesgo de rho sin perder cobertura. Son experimentos
   pendientes, sin resultados todavía.
3. **Aumentar n_cal si se usa conformal en E1:** con n20
   (20 observaciones) o agrupando 8 pacientes de calibración
   (n_cal ≈ 230), q deja de ser el máximo y la cobertura se
   estabiliza. Con n_cal=29 no se puede prometer 0.95.
4. **Si se corre E1 ahora:** E1 principal con A para R²/NMAE/
   SMAPE y GSI/RI; segunda pasada con C + conformal agrupado
   (pool por pacientes) solo para PICP/MPIW/ECE, etiquetada como
   tal, y reportar también el score absoluto como sensibilidad.
   No promediar A y C, no interpretar un PICP de 1.00 como
   "incertidumbre bien calibrada": es sobrecobertura.
5. **No usar D** (UQ_FIX) y no usar conformal temporal propio con
   n_cal=29 como única calibración: es el diseño que más falla
   (PICP 0.67 en P002/C).
