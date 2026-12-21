# E2 — IDENTIFICABILIDAD PRIMERO

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs (Maestro v1.0, congelado)
**Fecha:** 5–6 de diciembre de 2026
**Estado:** Bloque de identificabilidad de E2 completado y verificado. No es el benchmarking completo BINN vs ODE vs NN: es el paso previo que E1 recomendaba, y su veredicto cambia cómo debe hacerse el resto de E2.
**Sin datos reales.** Todo sintético, mismo ODE y mismos parámetros fijos que E1.

---

## 1. Pregunta

E1 demostró que la BINN ajusta trayectorias (RMSE 0.029 a ruido 0% a 0.099 a 20%) pero no recupera theta (R² ≤ 0 en los 4 parámetros y 16 escenarios, GSI 0.403–0.408). ¿Es eso un fallo del problema — ningún método identifica theta con estos datos — o un fallo de la BINN — el ODE directo sí lo identifica y la BINN no?

## 2. Método: tres bloques independientes

| Bloque | Carpeta | Qué hizo |
|--------|---------|----------|
| 1. Profile likelihood | `e2/profile/` | Profile likelihood por parámetro, correlaciones/compensaciones, sensibilidad local |
| 2. Baseline ODE directo | `e2/ode_baseline/` | Ajuste ODE por mínimos cuadrados, malla completa 16 escenarios × 32 pacientes |
| 3. Diseño de muestreo | `e2/sampling/` | 4 diseños de muestreo con n=10, baseline ODE + piloto BINN |

Sistema ODE (u(t)=0): dT/dt = ρ·T·(1−T/K) − α·E·T/(1+γ·R); dE/dt = σ + c·T·E/(h+T) − δ·E − μ·E·T; dR/dt = β·T − kdeg·R − kdrug·u(t)·R. Fijos: K=1.0, γ=1.0, σ=0.1, c=0.5, h=0.5, δ=0.1, kdeg=0.1, kdrug=0.5, T0=0.1, E0=0.2, R0=0.0, t en [0,30]. Theta verdadero: rho [0.1,0.5], alpha [0.1,1.0], beta [0.01,0.2], mu [0.01,0.2], 32 pacientes, semilla 42.

---

## 3. Bloque 1 — Profile likelihood (P000–P007)

Informe completo: [PROFILE_REPORT.md](sandbox://e2/profile/PROFILE_REPORT.md)

- 1,568 ajustes, 11 puntos de malla por perfil, reoptimización de los otros 3 parámetros con `least_squares` multi-start ×3, escenarios n10/n20 × ruido 0%/10%. 0 ajustes fallidos.
- Ajuste libre ODE con los mismos datos: **exacto a ruido 0% (MAE 0.0000 en los 4 parámetros, 32/32 ajustes)** y MAE ≤0.033 a ruido 10% en P000–P007.

| Parámetro | Perfiles (de 32) | IC95 mediano (% del rango) | Rango SSE perfil (mediana) |
|-----------|------------------|---------------------------|---------------------------|
| alpha | 32 mínimo único estrecho | 7–16% | 2.8–6.5 (el más identificable) |
| rho | 30 estrecho, 1 ancho, 1 valle | 24–37% | 0.7–1.6 |
| beta | 28 estrecho, 4 ancho | 7–15% | 3.1–6.9 (solo vía R) |
| mu | **6 estrecho, 5 plano, 21 valle** | **63–86%** | **0.06–0.14 (~50× menor)** |

Compensaciones dentro del perfil: fijar rho alto → alpha óptimo sube (r=+0.74); fijar beta alto → mu óptimo baja hasta el borde 0.01 (r=−0.78) y rho baja (−0.61). En E1, los theta inferidos por la BINN viven en una cresta 1D: rho–alpha r=−0.999, rho–beta +0.95, alpha–beta −0.95.

Sensibilidad (media |S|, P000–P007): ventana **10–20 la más informativa** (R: rho 1.11, alpha 1.11, beta 0.93); 0–10 informa rho/alpha vía T (0.90/0.66); 20–30 casi no informa T (0.07/0.16). **Beta solo se ve vía R** (T 0.03, E 0.03, R 0.67). **Mu no informa nada en ninguna variable ni ventana** (máx. |S| ~0.12 vs. 1.2–1.3 de rho/alpha, ~10× menor).

---

## 4. Bloque 2 — Baseline ODE directo (malla completa)

Informe completo: [ODE_BASELINE_REPORT.md](sandbox://e2/ode_baseline/ODE_BASELINE_REPORT.md)

- 16 escenarios × 32 pacientes = **512 ajustes, 512/512 éxitos, 0 fallos**, solve_ivp RK45 + `least_squares`, 4 inicios deterministas por ajuste. ~13.4 min con 4 workers.
- Métricas idénticas al protocolo E1 §6.

### R² ODE vs BINN-A, media de 16 escenarios

| Parámetro | ODE | BINN-A |
|-----------|-----|--------|
| ρ | −2.31 | −0.07 |
| α | −1.92 | −0.03 |
| β | **+0.64** | −2.52 |
| μ | −3.22 | −0.01 |

La media engaña; por régimen:

| Régimen | ODE | BINN-A |
|---------|-----|--------|
| Ruido 0% (4 n_obs) | **R² = 1.000 en los 4 parámetros** (RMSE theta ~1e-8), incluso n=5 | R² ≤ 0 |
| Ruido 5% | rho/alpha parciales (n10: rho 0.59, alpha 0.68), beta 0.92–0.99, mu −1.08 a +0.33 | R² ≤ 0 |
| Ruido 10–20% | beta R² ≥ 0.70 en 13/16 escenarios (0.92–0.96 a ruido 10% con n≥10); rho/alpha/mu colapsan (R² −0.3 a −12.8) | R² ≤ 0 |

GSI ODE 0.194–1.000 (media 0.595, responde al ruido) vs BINN-A plano 0.403–0.408. RI = 0.0 en los 4 parámetros (fórmula del Maestro). RMSE trayectoria medio: ODE 0.027 vs BINN-A 0.056. Diagnóstico: mu en bound inferior en 114/512 ajustes; 214/512 ajustes con inicios que discrepan en theta pero con brecha SSE relativa mediana ~1e-12 (valle plano, no mínimos locales de distinta calidad).

**Veredicto del bloque (mixto, parámetro por parámetro):**
- Ruido 0%: fallo de la BINN — el problema es identificable y el ODE lo demuestra.
- Ruido ≥10%, rho/alpha/mu: fallo del problema — ni el estimador directo los identifica.
- Beta: fallo de la BINN en toda la malla — el ODE lo recupera con ruido y la BINN lo sobreestima sistemáticamente. Esto invierte H4 de E1 (beta es el *más* identificable para el ODE, no el menos).

Caveat: el SSE crudo está dominado por E, lo que penaliza sobre todo a mu; el veredicto "fallo del problema" vale para SSE crudo. Queda pendiente probar SSE ponderado por variable.

---

## 5. Bloque 3 — Diseño de muestreo

Informe completo: [SAMPLING_REPORT.md](sandbox://e2/sampling/SAMPLING_REPORT.md)

- 4 diseños con n=10, 32 pacientes, ruido 0% y 10%: `equi` (linspace 0–30, verificado byte-idéntico al escenario n10 de E1), `early` (0,1,2,3,4,5,6,7,8,15), `peak` (linspace 10–20), `mixed` (0,1,2,4,6,12,14,16,18,30). 256 ajustes ODE, 0 fallidos.
- Hallazgo previo: el pico de E tiene mediana t=17.3, pero R ya llega al 90% de su máximo en t=7.0 (mediana) — la fase de resistencia es temprana, no tardía.

### Ruido 0%: cualquier diseño recupera theta exactamente (R² = 1.000 en los 4 parámetros y los 4 diseños)

### Ruido 10%, R² por diseño

| Parámetro | early | mixed | equi | peak |
|-----------|-------|-------|------|------|
| ρ | **−0.53** | −1.67 | −2.63 | −6.59 |
| α | **−0.85** | −2.36 | −2.80 | −2.38 |
| β | **0.958** | 0.909 | 0.926 | 0.773 |
| μ | −3.88 | **−2.66** | −3.60 | −5.12 |
| **GSI** | **0.514** | 0.466 | 0.462 | 0.361 |

`early` es el mejor diseño y `peak` el peor, pero **ningún diseño rescata rho/alpha/mu** (R² < 0 en todos); solo beta se mantiene identificable. NMAE rho a ruido 10%: early 0.290 < mixed 0.379 < equi 0.411 < peak 0.660. SMAPE beta: early 7.6% < mixed 9.0% < equi 10.8% < peak 19.4%.

Disociación: a ruido 10%, `early` tiene el mejor theta pero el peor RMSE de trayectoria densa (0.057 vs. 0.033 de `equi`). El ajuste de trayectoria no predice la recuperación de theta.

Piloto BINN (opcional, hecho): `early` vs `equi`, P000–P003, ruido 0%, variante A, 500 épocas, 8 ensembles, 0 fallos. `early` **no** ayuda a la BINN: error abs. medio rho 0.067 vs. 0.053 (`equi`), alpha 0.075 vs. 0.056, beta 0.060 vs. 0.065, mu 0.066 vs. 0.065. Se repiten los sesgos de E1 (beta inferido ~0.17 vs. 0.107 verdadero; mu ~0.105 constante). Además `early` empeora el RMSE denso de la BINN (0.086 vs. 0.031) por falta de datos después de t=15.

---

## 6. Síntesis: ¿fallo del problema o de la BINN?

**Ambos, y depende del régimen de ruido y del parámetro. No hay un veredicto único.**

| Parámetro | Ruido 0% | Ruido 5% | Ruido 10–20% |
|-----------|----------|----------|--------------|
| ρ | Fallo BINN (ODE R²=1.000) | Mixto (ODE parcial, BINN nulo) | Fallo del problema (ODE también colapsa) |
| α | Fallo BINN | Mixto | Fallo del problema |
| β | Fallo BINN | Fallo BINN (ODE 0.92–0.99) | Fallo BINN (ODE ≥0.70 en 13/16) |
| μ | Fallo BINN | Fallo del problema (ODE −1.08 a +0.33) | Fallo del problema (valle plano, bound) |

Tres hechos quedan establecidos por los tres bloques a la vez:

1. **Sin ruido, el problema es identificable y la BINN falla.** ODE directo R²=1.000 con n=5 y con cualquier diseño de muestreo; BINN R² ≤ 0 con los mismos datos. E1 no era un problema de datos: era del estimador BINN (paisaje de theta, peso de la pérdida física, inicialización — por explicar en el resto de E2).
2. **Con ruido ≥10%, rho/alpha/mu dejan de ser identificables incluso para mínimos cuadrados.** Los perfiles de mu son planos o con valle en 26/32 casos; su sensibilidad es ~10× menor; el ODE los lleva al bound en 114/512 ajustes. El R² "menos malo" de la BINN ahí es contracción a la media, no recuperación.
3. **Beta es el control positivo.** Es el parámetro más identificable para el ODE (R² ≥0.70 con ruido, solo vía R) y el peor para la BINN (sobreestimación sistemática). Cualquier método de E2 debe igualar al ODE en beta (R² ≥ 0.9 a ruido 10% con n≥10) o no es una mejora.

El muestreo ayuda en el margen, no en lo estructural: `early` mejora GSI de 0.462 a 0.514 a ruido 10% para el ODE y no ayuda a la BINN en el piloto. La ventana 10–20 es la más informativa según sensibilidad, pero concentrar puntos en 10–20 (`peak`) es el peor diseño — porque R ya está cerca de su máximo en t≈7 y porque sin puntos tempranos se pierde rho/alpha.

## 7. Discrepancia documentada (no ocultada)

El bloque 1 reporta MAE ≤0.033 a ruido 10% en sus ajustes libres sobre P000–P007, lo que suena mucho mejor que el R² negativo del bloque 2 sobre 32 pacientes. La diferencia es real y tiene explicación: R² es sensible a errores cuadráticos y a pacientes atípicos (mu en bound, errores grandes en pocos pacientes), y la muestra de 8 pacientes del bloque 1 no es representativa de los 32. No se reconcilia promediando: **el resto de E2 debe reportar MAE/NMAE y error absoluto mediano junto a R²**, y ampliar el profile a los 32 pacientes antes de afirmar cobertura de IC95 (en el bloque 1, la cobertura a ruido 10% ya era baja en alpha 0.50 y beta 0.63 con n=8 por celda).

## 8. Recomendación concreta para el resto de E2

1. **No hacer el benchmarking BINN vs ODE vs NN tal cual.** Con los datos actuales, el ranking estaría dominado por el régimen de ruido y por beta, no por el método. Primero hay que explicar por qué la BINN falla donde mínimos cuadrados tiene éxito: paisaje de theta, peso de la pérdida física (lambda_phys), inicialización de theta, y por qué el ensemble colapsa a una cresta 1D (rho–alpha r=−0.999 en E1).
2. **Beta como control positivo obligatorio** en cualquier comparación: si un método no iguala al ODE en beta a ruido 10% (R² ≥ 0.9, n≥10), no es competitivo.
3. **Mu: decidir explícitamente qué hacer con él.** Opciones: fijarlo con prior, reparameterizar el modelo para que mu sea identificable, o declararlo no identificable con estos datos y sacarlo de las métricas primarias. No seguir reportándolo como si fuera recuperable.
4. **Muestreo: usar `early` como diseño secundario, no como la respuesta.** GSI 0.514 vs 0.462 a ruido 10% para el ODE; sin efecto en la BINN en piloto. El diseño adaptativo por paciente y el factorial completo de ruido quedan pendientes.
5. **Métricas: reportar MAE/NMAE y mediana junto a R²**, y no usar PICP como métrica principal hasta tener un estimador que cubra (E1: PICP denso C 0.42–0.58).
6. **Pendientes sin probar:** SSE ponderado por variable en el ODE directo; profile likelihood ampliado a 32 pacientes; imponer IC por construcción y(t)=Y0+t·net(t); diseño adaptativo por paciente; factorial completo de ruido en muestreo.

## 9. Archivos

- Este informe: `E2_IDENTIFIABILITY.md`
- Bloque 1: `e2/profile/` — PROFILE_REPORT.md, profile_likelihood.csv (1,408 filas), profile_summary.csv (128 perfiles), correlations.csv, sensitivity.csv
- Bloque 2: `e2/ode_baseline/` — ODE_BASELINE_REPORT.md, ode_per_patient.csv (2,048 filas), ode_per_scenario.csv (16 filas), ode_comparison.csv (64 filas), fit_ode.py, aggregate_ode.py, fits/ (512 fit.json)
- Bloque 3: `e2/sampling/` — SAMPLING_REPORT.md, designs.csv (2,560 filas), sampling_fits.csv (256 ajustes), sampling_results.csv, binn_pilot_summary.csv
- Antecedentes: `E1_RESULTS.md`, `binn/UQ_FIX.md`, `CONFORMAL_CALIBRATION.md`, `ROOT_CAUSE_FIX.md`
