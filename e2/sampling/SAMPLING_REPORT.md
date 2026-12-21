# INFORME — Bloque 3 de E2: diseño de muestreo

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs (Maestro v1.0)
**Fecha de ejecución:** 5–6 de diciembre de 2026
**Alcance:** solo `e2/sampling/`. No se cambió el diseño
del Maestro v1.0, no se usaron datos reales, no se corrió E3.
**Pregunta:** ¿variar *dónde* van los puntos de observación (no solo
cuántos) cambia la recuperación de theta respecto a equiespaciado?

---

## 1. Método

### 1.1 Diseños (n=10 puntos por paciente, mismos en ruido 0% y 10%)

Mallas exactas (ver `designs_manifest.json`):

| Diseño | Tiempos | Justificación |
|---|---|---|
| `equi` (control) | 0, 3.33, 6.67, 10, 13.33, 16.67, 20, 23.33, 26.67, 30 | `np.linspace(0,30,10)`, réplica exacta del escenario n10 de E1 |
| `early` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 15 | 9/10 puntos en [0,8]: ahí T crece desde 0.1 y R sube |
| `peak` | 10, 11.11, 12.22, 13.33, 14.44, 15.56, 16.67, 17.78, 18.89, 20 | Ventana común [10,20] del pico de E |
| `mixed` | 0, 1, 2, 4, 6, 12, 14, 16, 18, 30 | 5 tempranos + 4 en ventana del pico de E + ancla en t=30 |

**Ventanas medidas en las trayectorias limpias densas (32 pacientes):**
pico de E en mediana t=17.3 (IQR 15.2–26.9; 8/32 pacientes siguen
subiendo en t=30); R llega al 50% de su máximo en t=3.4 (mediana) y
al 90% en t=7.0. Es decir, **la fase de crecimiento de R es temprana
(t≈2–8), no tardía**: en la ventana 10–20 R ya está cerca de su meseta
y beta se ve sobre todo vía el nivel de R (≈ beta·T/kdeg), no vía su
crecimiento. T nunca pasa de 0.51 (mediana del máximo 0.14): el rango
dinámico de T es pequeño.

**Ruido:** misma convención que `dataset/generate_synthetic.py`
(gaussiano, desv = ruido × máximo de la trayectoria limpia de esa
variable en ese paciente, recorte a ≥ 0). Semillas por diseño:
`default_rng(43100 + índice_de_diseño)`, pacientes en orden P000..P031.
Ruido 0% no usa RNG.

**Verificación del control:** `equi` ruido 0% es byte-idéntico al
escenario `scenario_n10_noise00.csv` de E1 (diferencia máxima 0.0 en
t, T/E/R observados y limpios, 320 filas).

### 1.2 Baseline ODE directo (`fit_sampling.py`)

Ajuste por mínimos cuadrados de theta=(rho, alpha, beta, mu) con
`solve_ivp` (RK45, rtol=1e-8, atol=1e-10) + `scipy.optimize.least_squares`
(método trf, x_scale=jac, max_nfev=400). Residuos crudos (sin escalar)
de T/E/R en los tiempos observados — misma convención que la pérdida
de datos de la BINN en E1. Bounds del bloque ODE de E2: rho [0.01, 1.0],
alpha [0.01, 2.0], beta [0.001, 0.5], mu [0.001, 0.5].
**Multi-start de 5 inicios** (3 fijos: centro (0.3, 0.5, 0.1, 0.1),
bajo (0.15, 0.2, 0.03, 0.03), alto (0.45, 0.9, 0.18, 0.18); 2
log-uniformes aleatorios con semilla fija 20261205). Se queda el inicio
de menor coste. El multi-start importó: el inicio ganador se reparte
entre los 5 (61/42/47/50/56 de 256 ajustes); ningún inicio domina.

Métricas por diseño × ruido × parámetro (mismas definiciones que E1,
`binn/models/binn_ensemble.py`): R², RMSE, MAE, NMAE (MAE / rango del
verdadero), SMAPE. GSI por diseño × ruido con la definición exacta del
Maestro v1.0 (R² recortado a [0,1]). RMSE de trayectoria: theta
inferido evaluado en la malla densa de 301 puntos vs. limpia.

### 1.3 Piloto BINN (`run_binn_pilot.py`, opcional)

Reutiliza `binn/train.py` sin modificarlo (variante A: theta centrado,
sin bootstrap, lambda_phys=1.0, 500 épocas, 5 miembros, hidden=64,
n_colloc=100). Diseño ganador del ODE (`early`) vs. control (`equi`),
P000–P003, n=10, ruido 0%. Con n=4 no se calcula R²; se comparan
errores absolutos por paciente y RMSE de trayectoria. Los escenarios
piloto viven en `binn_pilot_data/` (enlaces simbólicos a
`ground_truth.csv` y `trajectories_clean.csv`).

---

## 2. Resultados del baseline ODE directo (n=32 pacientes)

256 ajustes, **0 fallidos**, 905.6 s con 3 workers.

### 2.1 Ruido 0%: el diseño no importa — theta se recupera exactamente

| Diseño | R² rho | R² alpha | R² beta | R² mu | GSI | RMSE tray. densa |
|---|---|---|---|---|---|---|
| equi | 1.000 | 1.000 | 1.000 | 1.000 | 0.9999 | 3.4e-06 |
| early | 1.000 | 1.000 | 1.000 | 1.000 | 1.0000 | 1.8e-15 |
| peak | 1.000 | 1.000 | 1.000 | 1.000 | 1.0000 | 3.1e-06 |
| mixed | 1.000 | 1.000 | 1.000 | 1.000 | 1.0000 | 2.1e-15 |

Sin ruido, **cualquier diseño con 10 puntos identifica theta
exactamente** con el ODE directo. Esto es lo opuesto a la BINN en E1
(R² ≤ 0 en n10 ruido 0%): el sistema ODE *sí* es identificable con
estos datos; el fallo de E1 es de la BINN (arquitectura/entrenamiento),
no del problema. Ver §4.

### 2.2 Ruido 10%: el diseño sí cambia la recuperación — `early` gana, `peak` pierde

**R² por diseño y parámetro (ruido 10%, n=32):**

| Diseño | rho | alpha | beta | mu | GSI |
|---|---|---|---|---|---|
| **early** | **-0.53** | **-0.85** | **0.958** | -3.88 | **0.514** |
| mixed | -1.67 | -2.36 | 0.909 | **-2.66** | 0.466 |
| equi | -2.63 | -2.80 | 0.926 | -3.60 | 0.462 |
| peak | -6.59 | -2.38 | 0.773 | -5.12 | 0.361 |

**NMAE (ruido 10%):** rho: early 0.290 < mixed 0.379 < equi 0.411 <
peak 0.660. alpha: early 0.281 < equi 0.345 < mixed 0.356 < peak 0.410.
beta: early 0.041 < mixed 0.057 ≈ equi 0.058 < peak 0.107. mu: mixed
0.449 < early 0.464 < equi 0.520 < peak 0.603.

**SMAPE (ruido 10%):** beta: early 7.6% < mixed 9.0% < equi 10.8% <
peak 19.4%. rho: early 30.7% < equi 44.0% < mixed 55.3% < peak 76.8%.

**RMSE de trayectoria densa (ruido 10%):** equi 0.033 < mixed 0.043 <
peak 0.050 < early 0.057. **Disociación:** `early` tiene el mejor theta
pero el peor ajuste de trayectoria densa; `equi` ajusta mejor la
trayectoria y recupera peor theta. El ajuste de trayectorias no predice
la recuperación de theta (mismo patrón que E1, aquí en sentido inverso).

### 2.3 Lectura por parámetro (ruido 10%)

- **beta es el único parámetro que se mantiene identificable con ruido**
  (R² 0.77–0.96 en los 4 diseños). `early` lo ayuda más (R² 0.958,
  NMAE 0.041, SMAPE 7.6%): concentrar puntos donde R crece (t≈2–8) sí
  informa beta. `peak` lo daña más (R² 0.773): en 10–20 R ya está en
  meseta y su nivel depende también de T.
- **rho y alpha mejoran con `early`, pero no se rescatan** (R² sigue
  < 0). `early` reduce mucho el daño: rho R² -0.53 frente a -2.63
  (`equi`) y -6.59 (`peak`); alpha -0.85 frente a -2.80 (`equi`).
  La fase temprana (T creciendo, E subiendo) es donde rho/alpha actúan.
- **mu no se rescata con ningún diseño** (R² -2.66 a -5.12; SMAPE
  98–117%). mu actúa vía -mu·E·T en dE/dt, un término pequeño frente
  al ruido absoluto de E (desv del ruido = 10% del máximo de E, que
  llega a ~4.7). `mixed` es el menos malo para mu (R² -2.66).
- **`peak` es el peor diseño global** (GSI 0.361): perder la fase
  temprana (t<10) cuesta más de lo que gana concentrarse en el pico
  de E. rho colapsa (R² -6.59, NMAE 0.660).

---

## 3. Piloto BINN: `early` vs. `equi` (P000–P003, ruido 0%, variante A)

8 ensembles, 0 fallos, 74 s con 3 workers. Error absoluto medio
por parámetro (n=4; no se reporta R² con n=4):

| Diseño | |rho| | |alpha| | |beta| | |mu| | RMSE tray. obs. | RMSE tray. densa |
|---|---|---|---|---|---|---|
| equi | 0.053 | 0.056 | 0.065 | 0.065 | 0.036 | **0.031** |
| early | 0.067 | 0.075 | 0.060 | 0.066 | 0.028 | 0.086 |

- **`early` no ayuda a la BINN a recuperar theta**: errores iguales o
  peores que `equi` en rho/alpha/mu; beta apenas mejora (0.060 vs. 0.065).
- **Los sesgos de E1 se repiten idénticos en ambos diseños**: beta
  sobreestimado de forma sistemática (media inferida 0.168–0.173 frente
  a 0.107 verdadero) y mu casi constante (~0.105 en los 8 ensembles,
  verdadero medio 0.083). El diseño de muestreo no toca esos sesgos.
- **`early` empeora mucho la trayectoria densa de la BINN** (RMSE 0.086
  vs. 0.031): sin observaciones después de t=15, la red extrapola mal
  fuera de la ventana muestreada. El ODE directo no sufre esto (su
  estructura constriñe toda la trayectoria; RMSE denso ~0 a ruido 0%).
- Contraste directo, mismos 4 pacientes, ruido 0%: el ODE directo tiene
  error absoluto medio 0.0000–0.00002 en los 4 parámetros con los 4
  diseños; la BINN, 0.05–0.08. **La brecha es de método, no de datos.**

---

## 4. Veredicto

1. **¿Variar dónde van los puntos cambia R²/NMAE? Sí, con ruido, y
   poco sin ruido.** Sin ruido el ODE directo recupera theta
   exactamente con cualquier diseño (R² = 1.000, GSI ≈ 1.0): ahí el
   diseño es irrelevante. Con ruido 10%, el diseño mueve el GSI de
   0.361 (`peak`) a 0.514 (`early`), y el R² de rho de -6.59 a -0.53.
2. **¿Qué diseño ayuda a qué parámetro?** `early` ayuda a rho, alpha
   y beta (mejor R²/NMAE/SMAPE de los 4 diseños en los tres); `mixed`
   es el menos malo para mu; `peak` no ayuda a ninguno y es el peor
   global. La recomendación de E1 ("variar dónde van los puntos")
   se confirma en dirección, pero no en magnitud.
3. **Ningún diseño rescata rho/alpha/mu con ruido 10%.** Solo beta se
   mantiene (R² ≥ 0.77). El factor dominante es el ruido, no la
   colocación: a 10% de ruido, ni el mejor diseño lleva rho/alpha/mu
   a R² ≥ 0 con el ODE directo.
4. **El hallazgo mayor no es de muestreo sino de método.** Con los
   mismos datos (n10, ruido 0%), el ODE directo recupera theta
   exactamente y la BINN no (E1: R² ≤ 0; piloto: errores 0.05–0.08,
   beta sobreestimado, mu constante). E2 debe explicar por qué la
   BINN falla donde mínimos cuadrados tiene éxito — paisaje de
   optimización de theta, peso de la pérdida física, inicialización —
   antes de atribuir el fracaso a los datos. El diseño de muestreo
   (`early`) es una mejora secundaria, no la respuesta.
5. **Para E2 / el artículo:** usar `early` (o `mixed` si mu importa)
   como diseño de muestreo en los benchmarks con ruido, y reportar el
   baseline ODE directo como techo: a ruido 0% el techo es R² = 1.0
   en los 4 parámetros; a ruido 10%, el techo es beta ≈ 0.96 y
   rho/alpha/mu < 0. Cualquier método que quede por debajo de ese
   techo a ruido 0% tiene un problema de método, no de datos.

---

## 5. Limitaciones

- Solo n=10 y ruidos 0%/10% (el factorial completo 4×4 era de E1; aquí
  la pregunta era el diseño, no n ni ruido).
- Pérdida del ODE directo con residuos crudos: E domina la escala
  (E hasta ~4.7; T ~0.5; R ~0.3). Un ajuste con residuos escalados
  por variable podría cambiar los números a ruido 10%; no se probó.
- El piloto BINN es n=4 pacientes y un solo nivel de ruido (0%);
  no permite R² ni generalizar a ruido 10%.
- Los diseños `peak`/`early` usan ventanas comunes para todos los
  pacientes; un diseño adaptativo por paciente (centrado en su propio
  pico de E) no se probó.
- Datos 100% sintéticos, un solo sistema ODE. Nada de esto dice nada
  sobre pacientes reales.

---

## 6. Incidentes de ejecución

- **Reinicio del entorno (~10 min dentro de la primera corrida de
  ajustes):** la corrida inicial de `fit_sampling.py` murió sin dejar
  salidas (la salida estaba bufferizada y no había archivo de
  resultados). Se añadió soporte de reanudación a `fit_sampling.py`
  (salta ajustes ya presentes en `sampling_fits.csv`) y salida sin
  buffer (`python -u`); la segunda corrida completó 256/256 ajustes.
- **Piloto BINN, primer intento:** los 3 workers tardaron >15 min sin
  terminar el primer lote: faltaban los límites de hilos BLAS
  (`OMP_NUM_THREADS=1` etc., que sí usa `binn/run_e1.py`). Se mató,
  se corrigió `run_binn_pilot.py` y el segundo intento terminó en
  74 s. Un segundo reinicio del entorno mató el relanzamiento a los
  9 ms (antes de empezar); el tercer lanzamiento completó todo.
- Corridas fallidas de ajuste ODE: 0 de 256. Corridas BINN fallidas:
  0 de 8 (los dos intentos abortados no llegaron a escribir resultados
  y no cuentan como corridas).

## 7. Archivos

- Código y datos: `e2/sampling/` (`make_designs.py`,
  `fit_sampling.py`, `run_binn_pilot.py`, `designs.csv`,
  `designs_manifest.json`, `sampling_fits.csv`, `sampling_results.csv`,
  `sampling_run.json`, `binn_pilot_summary.csv`, `binn_pilot/`,
  `binn_pilot_data/`, `README.md`, este informe)
- Referencias: `E1_RESULTS.md`,
  `dataset/data/` (trayectorias limpias y verdad),
  `docs/documento-maestro-binns-gemelos-digitales-v1.0.md`
