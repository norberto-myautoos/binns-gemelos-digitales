# RESULTADOS DEL EXPERIMENTO E1 — Inferencia Paramétrica con BINNs en Datos Escasos

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs (Maestro v1.0)
**Fecha de ejecución:** 5–6 de diciembre de 2026
**Estado:** E1 completo y verificado. Los números de este informe son
resultados reales medidos; las tablas T1–T3 están llenas con ellos.
Nada aquí es un resultado inventado ni un piloto.

---

## 1. Método ejecutado

**Variante A (principal, parámetros):** default actual — theta centrado,
sin bootstrap, lambda_phys=1.0, sin lambda_ic, sin escalado, 500 épocas,
5 miembros por ensemble, Adam lr=1e-3, hidden=64, n_colloc=100.

**Variante C (segunda pasada, solo incertidumbre):** theta inicial
muestreado + bootstrap (`--theta-init-mode sampled --bootstrap`),
500 épocas, 5 miembros. Solo se usa para PICP/MPIW/ECE. No se mezclan
A y C y no se promedian sus theta.

**Malla:** 16 escenarios (n_obs 5/10/15/20 × ruido 0/5/10/20 %) ×
32 pacientes × 2 variantes = **1 024 ensembles** (5 120 entrenamientos
de red). Driver `binn/run_e1.py` (3 workers, reanudable).

**Ejecución real:** primera corrida 5 dic 22:02 – 23:40 (98 min),
interrumpida por SIGTERM del entorno con 696/1 024 terminadas
(A completa 512/512, C 184/512), 0 fallidas. Segunda corrida
23:40 – 00:43 (62 min) completó las 328 restantes de C, EXIT 0.
Tiempo total de cómputo: ~2 h 40 min. **Corridas fallidas: 0.
Corridas reintentadas: 0** (la segunda corrida solo saltó lo ya hecho).
Verificación final: 1 024/1 024 `metrics.json` presentes.

**Agregación:** `binn/aggregate_e1.py` → `results/e1/e1_per_scenario.csv`,
`results/e1/e1_per_patient.csv`, `results/e1/e1_stats.json`.
R²/RMSE/NMAE/SMAPE por parámetro sobre los 32 pacientes por escenario;
GSI y RI con las definiciones exactas del Maestro v1.0.

**Versiones:** Python 3.12.3, torch 2.15.0+cpu, scipy 1.18.1,
scikit-learn 1.9.1, statsmodels 0.15.0 (instalado solo para el
análisis estadístico), pandas/numpy del venv `binn-v1/.venv`.

---

## 2. Resultado principal en una frase

**La BINN ajusta bien las trayectorias pero no recupera los parámetros:
el theta inferido apenas varía entre pacientes, R² ≤ 0 en los 4
parámetros y en los 16 escenarios, y GSI es prácticamente plano
(0.403–0.408) en toda la malla factorial.** Es un fallo de
identificabilidad, no de ajuste: el modelo encuentra soluciones
compensatorias que reproducen T(t), E(t), R(t) con un theta equivocado.

---

## 3. Tabla T1 — Recuperación paramétrica (variante A)

### T1a. Mejor escenario según el protocolo: n20, ruido 0 %

| Parámetro | R² | RMSE | MAE | NMAE | SMAPE (%) |
|-----------|----|------|-----|------|-----------|
| ρ | -0.059 | 0.120 | 0.096 | 0.257 | 31.4 |
| α | -0.027 | 0.224 | 0.188 | 0.253 | 39.0 |
| β | -2.523 | 0.085 | 0.073 | 0.461 | 66.3 |
| μ | -0.005 | 0.054 | 0.047 | 0.268 | 51.2 |

### T1b. Escenario más difícil: n5, ruido 20 %

| Parámetro | R² | RMSE | MAE | NMAE | SMAPE (%) |
|-----------|----|------|-----|------|-----------|
| ρ | -0.084 | 0.122 | 0.096 | 0.258 | 31.6 |
| α | -0.062 | 0.228 | 0.192 | 0.259 | 40.0 |
| β | -2.694 | 0.087 | 0.074 | 0.471 | 67.5 |
| μ | -0.031 | 0.055 | 0.048 | 0.271 | 51.6 |

### T1c. Resumen: media de los 16 escenarios (variante A)

| Parámetro | R² media [mín, máx] | RMSE medio | NMAE medio | SMAPE medio (%) |
|-----------|---------------------|------------|------------|-----------------|
| ρ | -0.073 [-0.115, -0.014] | 0.121 | 0.258 | 31.5 |
| α | -0.032 [-0.062, -0.018] | 0.225 | 0.254 | 39.2 |
| β | -2.520 [-2.694, -2.299] | 0.085 | 0.460 | 66.3 |
| μ | -0.006 [-0.031, 0.013] | 0.054 | 0.268 | 51.2 |

Las 16 tablas T1 por escenario están en `results/e1/e1_per_scenario.csv`
(columnas `{param}_r2/rmse/mae/nmae/smape`).

### Qué significa cada parámetro (n20, ruido 0 %, variante A)

| Parámetro | Verdadero (media ± std) | Inferido (media ± std) | Corr. | MAE |
|-----------|------------------------|------------------------|-------|-----|
| ρ | 0.331 ± 0.119 | 0.381 ± 0.032 | 0.37 | 0.096 |
| α | 0.527 ± 0.225 | 0.425 ± 0.031 | 0.74 | 0.188 |
| β | 0.090 ± 0.046 | 0.161 ± 0.012 | 0.05 | 0.073 |
| μ | 0.102 ± 0.055 | 0.104 ± 0.003 | -0.01 | 0.047 |

El theta inferido apenas varía entre pacientes (std 0.003–0.032 frente
a std verdadera 0.046–0.225): la red converge casi al mismo theta para
todos. **β se sobreestima de forma sistemática** (0.161 inferido
frente a 0.090 verdadero) y **μ es prácticamente constante**
(0.104 ± 0.003). **α es el único parámetro con señal real**
(corr 0.74), pero sesgada y contraída hacia la media (0.425 inferido
frente a 0.527 verdadero), por eso su R² de identidad es negativo
aunque su correlación sea alta: correlación no es recuperación.

---

## 4. Tabla T2 — Desempeño por escenario (GSI, variante A)

| Observaciones | Ruido | GSI |
|---------------|-------|-----|
| 5 | 0% | 0.407 |
| 5 | 5% | 0.407 |
| 5 | 10% | 0.406 |
| 5 | 20% | 0.403 |
| 10 | 0% | 0.406 |
| 10 | 5% | 0.406 |
| 10 | 10% | 0.407 |
| 10 | 20% | 0.408 |
| 15 | 0% | 0.407 |
| 15 | 5% | 0.407 |
| 15 | 10% | 0.408 |
| 15 | 20% | 0.408 |
| 20 | 0% | 0.407 |
| 20 | 5% | 0.407 |
| 20 | 10% | 0.407 |
| 20 | 20% | 0.407 |

GSI mínimo 0.403, máximo 0.408: **no hay efecto del factorial sobre
la recuperación de parámetros.** La malla 4×4 no mueve el GSI porque
el theta inferido no responde a los datos (ver §7).

---

## 5. Tabla T3 — Robustez (RI, variante A)

| Parámetro | RI |
|-----------|----|
| ρ | no definido |
| α | no definido |
| β | no definido |
| μ | no definido |

**RI no es calculable para ningún parámetro.** Por definición del
Maestro, RI = promedio sobre n de (R² a 20 % / R² a 0 %); si R² a 0 %
es ≤ 0, ese n se excluye. En E1, R² a 0 % es ≤ 0 en los 4 valores de
n para los 4 parámetros, así que no queda ningún cociente definido.
No es un error de cálculo: es el resultado. La recuperación no supera
a predecir la media ni siquiera sin ruido, así que no hay degradación
que medir.

---

## 6. Incertidumbre (variante C, segunda pasada; A como referencia)

PICP/MPIW densos (malla de 61 puntos vs. trayectoria limpia), media
de T/E/R sobre los 32 pacientes por escenario. PICP nominal: 0.95.

| Escenario | PICP denso C | MPIW denso C | ECE denso C | PICP denso A |
|-----------|--------------|--------------|-------------|--------------|
| n05_noise00 | 0.525 | 0.074 | 0.307 | 0.138 |
| n05_noise20 | 0.420 | 0.161 | 0.323 | 0.083 |
| n10_noise00 | 0.552 | 0.069 | 0.287 | 0.116 |
| n10_noise10 | 0.576 | 0.150 | 0.255 | 0.078 |
| n20_noise00 | 0.511 | 0.053 | 0.317 | 0.112 |
| n20_noise20 | 0.582 | 0.176 | 0.253 | 0.079 |

Rango en los 16 escenarios: PICP denso C 0.42–0.58, MPIW denso C
0.053–0.193, ECE denso C 0.25–0.35; PICP denso A 0.07–0.14.
PICP en los puntos observados (C): 0.40–0.59.

Por variable, escenario n20_ruido00 (C, denso): T PICP 0.367 /
MPIW 0.058; E PICP 0.739 / MPIW 0.061; R PICP 0.426 / MPIW 0.041
(A en el mismo escenario: T 0.044, E 0.205, R 0.087).
**T es la variable peor cubierta y E la mejor**, en los 16 escenarios.

Lectura: C mejora mucho la cobertura respecto a A (0.51 frente a
0.11 en n20_noise00), pero sigue lejos de 0.95, y el MPIW crece
con el ruido (0.053 a ruido 0 % → 0.176–0.193 a ruido 20 %).
El ECE denso de C (0.25–0.35) confirma mala calibración.
El PICP no debe interpretarse como 0.95 en ningún escenario.

### Ajuste de trayectorias (disociación clave)

RMSE de trayectoria vs. limpia en los puntos observados (A):
ruido 0 % → 0.029; ruido 20 % → 0.099 de media (0.136 en n05_noise20).
Denso (A): 0.026 a ruido 0 % → 0.123 en n05_noise20.
Por n_obs (A): n05 → 0.071; n20 → 0.046 de media.
La variante C ajusta algo peor la trayectoria (RMSE 0.034 a ruido 0 %,
0.142 en n05_noise20).

**El ajuste de trayectorias sí responde al ruido y a n_obs, y es bueno
a ruido bajo. La recuperación de theta, no.** Esa disociación es el
hallazgo central de E1: buen ajuste ≠ buena inferencia.

---

## 7. Análisis estadístico (protocolo §7)

Unidad: escenario (n=16) para GSI/R²; paciente (n=512 por variante)
para el error absoluto de recuperación.

1. **Shapiro-Wilk (normalidad):** errores de recuperación no normales
   en los 4 parámetros (A; W 0.94–0.96, p ≈ 1e-11 a 1e-13) y GSI
   no normal (W 0.83, p = 0.007). La ANOVA se interpreta con cautela;
   Kruskal-Wallis se usa como sensibilidad.
2. **Levene (homogeneidad):** varianza del error absoluto idéntica
   entre niveles de ruido (W = 0.002, p = 0.9999) y entre niveles de
   n_obs (W = 0.012, p = 0.9982). Las varianzas no cambian porque los
   errores están dominados por el sesgo sistemático, no por los datos.
3. **ANOVA factorial, nivel paciente (error absoluto, con interacción):**
   para los 4 parámetros, F ≈ 0.00–0.02 y p ≈ 0.99–1.00 en n_obs,
   ruido e interacción n_obs × ruido (eta² ≈ 0.0000–0.0002).
   **Ningún factor mueve el error de recuperación.**
   Kruskal-Wallis confirma: H ≈ 0.02–0.05, p ≈ 0.997–0.999.
   Tukey HSD: ninguna comparación por pares significativa
   (todas p-adj ≈ 1.0, diferencias de medias ≈ 0.001–0.002).
4. **ANOVA factorial, nivel escenario (aditiva; 1 obs/celda, la
   interacción no es estimable por separado y es el residual):**
   GSI sin efectos (n_obs F = 1.59, p = 0.258; ruido F = 0.08,
   p = 0.969). R² de ρ con efecto de n_obs (F = 6.71, p = 0.011,
   eta² = 0.68) y R² de α con efecto de ruido (F = 5.27, p = 0.023,
   eta² = 0.59), pero **todos los valores de R² son negativos**:
   son desplazamientos dentro del fracaso, no recuperación.
   R² de β y μ: sin efectos (p = 0.50/0.76 y 0.14/0.60).
5. **Correlaciones de Pearson (n=16 escenarios):** R² de ρ vs. n_obs
   r = 0.72 (p = 0.002; Spearman r = 0.80, p < 0.001) — de nuevo,
   dentro de valores negativos. R² de α vs. ruido r = -0.63
   (p = 0.009), pero Spearman no significativo (r = -0.34, p = 0.20):
   efecto frágil, no robusto. GSI vs. n_obs r = 0.47 (p = 0.065),
   vs. ruido r = -0.03 (p = 0.91). PICP vs. MPIW (C) r = 0.21
   (p = 0.44): sin relación.

---

## 8. Veredicto sobre las hipótesis

- **H1 (recuperación, R² > 0): RECHAZADA.** Ningún parámetro supera
  R² = 0 en ningún escenario. El mejor valor medido es μ en
  n10_noise20, R² = +0.013; todo lo demás es ≤ -0.014.
- **H2 (degradación monótona con menos datos / más ruido): RECHAZADA
  en su forma planteada.** No hay degradación que medir porque la
  recuperación es nula en toda la malla; la ANOVA de paciente da
  F ≈ 0 en todos los efectos. Lo que sí se degrada con el ruido es
  el ajuste de trayectorias (RMSE 0.029 → 0.099), no la inferencia.
- **H3 (PICP cercano a 0.95): RECHAZADA.** C llega a 0.42–0.58
  (denso) y A a 0.07–0.14. Ni la variante diversificada cubre.
- **H4 (β y μ menos identificables): PARCIALMENTE CONFIRMADA, pero
  incompleta.** β es el peor (R² ≈ -2.5, sobreestimación sistemática)
  y μ no se identifica (predicción casi constante). Pero ρ y α
  tampoco se recuperan (R² ≤ 0), así que el ranking real es
  β < μ ≈ ρ < α, todos en fracaso, con α como única señal parcial
  (corr 0.74).

---

## 9. Veredicto sobre los criterios de éxito propuestos (§9 del protocolo)

| Criterio | Umbral propuesto | Medido | ¿Se cumple? |
|----------|------------------|--------|-------------|
| Recuperación en el mejor escenario (n20, ruido 0 %) | R² ≥ 0.80 en ≥ 3 de 4 parámetros | Mejor R²: μ -0.005; ninguno ≥ 0 | **No** |
| Recuperación en el escenario más difícil (n5, ruido 20 %) | R² ≥ 0.0 en ≥ 2 de 4 parámetros | 0 de 4 parámetros ≥ 0 | **No** |
| Cobertura del intervalo del 95 % (n20_ruido00, por variable) | PICP 0.80–0.99 | C denso: T 0.367, E 0.739, R 0.426 | **No** |
| Degradación con ruido | RI ≥ 0.50 en ≥ 3 de 4 parámetros | RI no definido (R² a 0 % ≤ 0) | **No** |
| GSI | GSI ≥ 0.70 en ≥ la mitad de los escenarios | GSI máx. 0.408, 0 de 16 escenarios | **No** |

**Los 5 criterios propuestos no se cumplen.** Los umbrales no se
mueven a posteriori: el resultado es válido como resultado negativo.

---

## 10. Lectura: por qué pasa esto

1. **Theta está débilmente identificado con estos datos.** Con 5–20
   observaciones de T/E/R, hay soluciones (theta, trayectoria)
   compensatorias que ajustan igual de bien los datos. La red
   encuentra una de ellas — casi la misma para todos los pacientes —
   y el theta verdadero queda sin identificar. Esto ya se veía en los
   pilotos: a 2 000 épocas la trayectoria mejoraba y theta empeoraba;
   a 1 000 épocas en C, rho invertía el signo en 3 de 4 pacientes.
2. **El piloto P000 era un caso afortunado.** En P000, A recuperaba
   rho con error +0.009. En los 32 pacientes, el error medio de rho
   es 0.096 y su R² es -0.07. Generalizar desde n=1 paciente
   sobreestimó la recuperación.
3. **La pérdida física no basta para identificar theta.** El residuo
   ODE regulariza la forma de la trayectoria, pero no fija theta:
   distintos theta generan trayectorias casi idénticas dentro del
   rango observado (sobre todo β y μ, que actúan indirectamente
   a través de R y de E·T).
4. **El ensemble no mide la incertidumbre real.** A colapsa
   (PICP denso 0.07–0.14). C diversifica por inicialización y
   bootstrap, pero su dispersión es en gran parte dispersión
   inicial congelada, no incertidumbre aprendida (ver UQ_FIX.md),
   y aun así solo llega a PICP 0.42–0.58.
5. **El sesgo de la condición inicial era síntoma, no causa**
   (ver ROOT_CAUSE_FIX.md): penalizarla arreglaba T(0) y rompía
   el ajuste global; el problema es estructural.

---

## 11. Limitaciones

- Datos 100 % sintéticos, un solo sistema ODE y un solo rango de
  parámetros verdaderos. Nada de esto dice nada sobre pacientes reales.
- La malla factorial no incluye extrapolación temporal (E1 evalúa
  dentro de [0, 30]).
- El análisis ANOVA de escenario es aditivo por diseño (1 obs/celda);
  la interacción n_obs × ruido solo se estimó a nivel paciente.
- Los errores de recuperación no son normales (Shapiro-Wilk p < 1e-10);
  los resultados de ANOVA se apoyan en Kruskal-Wallis, que coincide.
- PICP se evalúa contra la trayectoria limpia, no contra observaciones
  ruidosas independientes; es la métrica del protocolo, no una
  cobertura sobre datos nuevos.
- RI no es calculable en este experimento; no se sustituyó por otra
  definición.

---

## 12. Recomendación para E2 (benchmarking) y para el primer artículo

**Para E2, no basta con comparar BINN vs. ODE vs. NN.** Antes de
afirmar ventaja de la BINN hay que responder si *algún* método
identifica theta con estos datos:

1. **Análisis de identificabilidad estructural** del sistema ODE
   (perfil de verosimilitud / profile likelihood por parámetro, con
   los datos sintéticos): si el perfil es plano, ningún ajuste —
   BINN, ODE o NN — puede recuperar theta, y E2 debe reportarlo.
2. **Baseline de ajuste ODE directo** (mínimos cuadrados sobre theta,
   sin red): si el ODE directo tampoco recupera theta, el fallo es
   del problema, no de la BINN; si lo recupera, el fallo es de la
   arquitectura/entrenamiento.
3. **Variar el diseño de muestreo**, no solo n_obs: tiempos
   concentrados en la fase temprana (donde ρ y α actúan) y en la
   fase de resistencia (donde β actúa), en vez de equiespaciados.
   El factorial de E1 muestra que más puntos equiespaciados no
   ayudan; hay que probar *dónde* van los puntos.
4. **No correr E2 con PICP como métrica principal** hasta tener un
   estimador de incertidumbre que cubra; mantener C solo como
   segunda pasada y reportar PICP/MPIW/ECE como están, sin
   calibrarlos a posteriori para que den 0.95.

**Para el primer artículo, el resultado de E1 es publicable como
resultado negativo con diagnóstico:** la tesis no es "la BINN
recupera theta", sino "con datos escasos equiespaciados, la BINN
ajusta trayectorias (RMSE 0.029 a ruido 0 %) pero no identifica
theta (R² ≤ 0 en 16/16 escenarios; β sobreestimado de forma
sistemática; μ constante), y la incertidumbre del ensemble no cubre
(PICP denso 0.51 en el mejor escenario con C)". Ese es un hallazgo
honesto y útil: delimita dónde la BINN sí sirve (ajuste y
simulación de trayectorias) y dónde no (inferencia de mecanismos
latentes con estos datos). No afirmar recuperación de parámetros,
no afirmar cobertura del 95 %, no prometer uso clínico.

---

## 13. Archivos

- Informe: `E1_RESULTS.md` (este archivo)
- Agregación: `binn/results/e1/e1_per_scenario.csv`,
  `binn/results/e1/e1_per_patient.csv`,
  `binn/results/e1/e1_stats.json`
- Código: `binn/run_e1.py`,
  `binn/aggregate_e1.py`
- Resultados crudos: `binn/results/e1/A/<escenario>/<paciente>/`
  y `binn/results/e1/C/<escenario>/<paciente>/`
  (cada uno con `theta_inferred.csv`, `predictions.csv`, `metrics.json`)
- Protocolo: `protocolo-e1.md`

---

## 14. Errata (6 dic 2026) — la pérdida física de E1 estaba rota

**Los números de este informe no se han cambiado.** Pero debe constar:
la pérdida física con la que se entrenó E1 usaba un residual roto.
`BINN.physics_residual` calculaba `autograd.grad(y, t_norm,
ones_like(y))`, que devuelve la suma de las tres derivadas, no la
derivada por componente; en la solución verdadera el residual roto
vale 0.072 RMS frente a 1.2e-4 el correcto, así que la física de E1
penalizaba activamente la solución verdadera. El bug se corrigió en
`binn/models/binn_ensemble.py` y el barrido de λ se repitió con la
física correcta en `e2/physics_fix/PHYSICS_FIX_LAMBDA.md`
(448 ensembles, 0 fallos): con λ=1 y física correcta, β R² pasa de
−2.57 a +0.22 en 32 pacientes, pero ρ R² sigue en 0.01 y α en 0.12.

**El veredicto negativo de E1 se mantiene:** la BINN conjunta sigue
sin recuperar θ. Lo que cambia es el diagnóstico de β (el peor
parámetro de E1 era en parte un artefacto del residual roto) y la
lectura de H2 en `WHY_BINN_FAILS.md` (ver su §9). Los valores de
`loss_phys` reportados en E1 no son comparables con el residual ODE
correcto. No se re-corrió E1 completo.
