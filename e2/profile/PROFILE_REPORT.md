# INFORME — E2 bloque 1: Identificabilidad (profile likelihood)

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs (Maestro v1.0, congelado)
**Fecha de ejecución:** 5–6 de diciembre de 2026
**Alcance:** solo `e2/profile/`. Pacientes **P000–P007 (8)**,
escenarios **n10 y n20 × ruido 0 % y 10 %** (4 escenarios). No se amplió a los
32 pacientes (ver §7, pendientes). Datos 100 % sintéticos, u(t)=0, E3 no tocado.

---

## 1. Método

### 1.1 Sistema y datos

```
dT/dt = rho*T*(1-T/K) - alpha*E*T/(1+gamma*R)
dE/dt = sigma + c*T*E/(h+T) - delta*E - mu*E*T
dR/dt = beta*T - kdeg*R
```

Fijos: K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1,
T0=0.1, E0=0.2, R0=0.0, t en [0,30]. Theta verdadero por paciente en
`dataset/data/ground_truth.csv` (semilla 42). Observaciones: `*_obs` de
`dataset/data/scenario_n{10,20}_noise{00,10}.csv` (tiempos equiespaciados).

### 1.2 Profile likelihood

Para cada paciente, escenario y parámetro p (rho, alpha, beta, mu):

- Malla de **11 puntos** equiespaciados sobre el rango plausible
  (rho [0.1,0.5], alpha [0.1,1.0], beta [0.01,0.2], mu [0.01,0.2]).
- En cada punto se fija p y se reoptimizan los otros 3 por mínimos
  cuadrados (`scipy least_squares`, método trf, bounds = rangos,
  **multi-start con 3 inicios**: valores verdaderos, centro del rango,
  verdadero perturbado +20 % recortado; se queda el mejor SSE).
- Integración con `solve_ivp`, método **LSODA**, rtol=1e-7, atol=1e-9.
  Verificado contra RK45 en P000/n20_noise00: diferencia máxima de SSE
  entre integradores **1.1e-06**, theta MLE idéntico.
- **SSE normalizado**: suma sobre tiempos y variables de
  `((obs - pred)/escala_var)^2`, con `escala_var` = máximo de la
  trayectoria limpia de esa variable en ese paciente. Sin normalizar,
  la variable de mayor escala dominaría el ajuste.
- Además, **ajuste libre** (los 4 parámetros, mismos 3 inicios):
  theta MLE y SSE_min_libre — es el baseline ODE directo y la
  referencia del perfil (el MLE libre es ≤ cualquier punto del perfil).

**Intervalo de confianza profile-likelihood al 95 %** (1 gl, chi²=3.84):

```
-2·logLik = SSE_norm / sigma²,   sigma = noise_frac (en unidades de escala)
IC95: SSE_norm <= SSE_min_libre + 3.84 · sigma²
```

Con ruido 0 % la verosimilitud es degenerada (sigma=0, SSE_min~0), así
que se usa como umbral de referencia **sigma_ref = 0.10** (nivel de ruido
10 %), etiquetado `ci_method = "ref_sigma10"` en el CSV. El IC se
interpola linealmente sobre el perfil; si el perfil no cruza el umbral
dentro de la malla, el extremo queda censurado (`ci_censored_* = True`).

**Clasificación** (regla fijada antes de ver resultados, en el código):

- **plano**: (máx−mín del perfil) < umbral → ningún valor queda excluido.
- **valle_compensatorio**: ≥2 cuencas dentro del umbral, o meseta de ≥3
  puntos consecutivos dentro del umbral cubriendo ≥50 % del rango,
  y ancho del IC ≥50 % del rango.
- **minimo_unico_estrecho**: un solo mínimo y ancho del IC <50 % del rango.
- **minimo_unico_ancho**: un solo mínimo y ancho del IC ≥50 % del rango.

### 1.3 Correlaciones (E1)

Reutiliza `binn/results/e1/e1_per_patient.csv`, variante A, 32 pacientes,
escenarios n20_noise00 y n10_noise00. Pearson (y Spearman como robustez)
entre theta inferidos, entre errores (inferido−verdadero), inferido vs.
verdadero y error vs. verdadero. No se reentrenó nada.

### 1.4 Sensibilidad local

Diferencias centrales de la trayectoria limpia (malla densa, 301 puntos)
respecto a cada parámetro, paso h = 1 % del valor verdadero.
Sensibilidad normalizada (elasticidad aproximada):

```
S_{var,p}(t) = (d y_var / d theta_p) · (theta_p / escala_var)
```

Promediada en valor absoluto por variable (T, E, R) y ventana
(0–10, 10–20, 20–30, 0–30) sobre P000–P007.

### 1.5 Cómputo

1 568 ajustes de mínimos cuadrados (32 unidades paciente×escenario,
4 workers en paralelo). Tiempo total de CPU sumado **2 205.8 s (~37 min)**;
tiempo en pared **~15 min** (dos lanzamientos: el primero se interrumpió
a las 7/32 unidades por un reinicio del entorno y se reanudó saltando lo
ya hecho; 0 ajustes fallidos). Venv `binns-v1/.venv`: Python 3.12.3,
scipy 1.18.1, numpy 2.5.5, pandas 3.1.2.

---

## 2. Resultado principal en una frase

**El problema es identificable para rho, alpha y beta, pero no para mu —
y aun así la BINN de E1 falló en los cuatro: el fallo es del estimador
BINN (optimización/arquitectura), no de identificabilidad estructural
del problema.** Con ruido 0 %, el ajuste ODE directo recupera theta
**exacto** (MAE 0.0000 en los 4 parámetros); con ruido 10 %, lo recupera
con MAE ≤ 0.033, muy por debajo del error de la BINN en E1 incluso sin
ruido (MAE rho 0.096, alpha 0.188, beta 0.073, mu 0.047 en n20_noise00).

---

## 3. Profile likelihood

### 3.1 Clasificación (128 perfiles: 8 pacientes × 4 escenarios × 4 parámetros)

| Parámetro | Mínimo único estrecho | Mínimo único ancho | Plano | Valle compensatorio |
|-----------|----------------------|-------------------|-------|---------------------|
| rho | 30 | 1 | 0 | 1 |
| alpha | **32** | 0 | 0 | 0 |
| beta | 28 | 4 | 0 | 0 |
| mu | 6 | 0 | **5** | **21** |

Alpha tiene mínimo único estrecho en los 32/32 perfiles. Mu es plano o
valle en **26/32**. Rho y beta, estrechos en 30/32 y 28/32.

### 3.2 Ancho del IC95 (fracción del rango plausible; mediana [mín, máx])

| Parámetro | n10 ruido 0 % | n10 ruido 10 % | n20 ruido 0 % | n20 ruido 10 % |
|-----------|--------------|---------------|--------------|----------------|
| rho | 0.37 [0.24, 0.54] | 0.33 [0.28, 0.52] | 0.25 [0.19, 0.44] | 0.24 [0.13, 0.45] |
| alpha | 0.15 [0.05, 0.40] | 0.16 [0.04, 0.37] | 0.10 [0.02, 0.30] | 0.07 [0.01, 0.31] |
| beta | 0.15 [0.03, 1.00] | 0.13 [0.03, 1.00] | 0.10 [0.01, 1.00] | 0.07 [0.01, 1.00] |
| mu | **0.86 [0.35, 1.00]** | **0.70 [0.47, 1.00]** | **0.68 [0.25, 0.77]** | **0.63 [0.17, 1.00]** |

Ancho absoluto mediano del IC95 (n20, ruido 0 %): rho 0.099, alpha 0.093,
beta 0.018, mu **0.129** (sobre un rango de solo 0.19). El IC95 mediano
de mu en n20_noise00 es [0.032, 0.177]: cubre casi todo el rango de
valores verdaderos de la cohorte (mu en P000–P007: 0.027–0.194).

Extremos censurados (el perfil no cruza el umbral dentro de la malla):
mu 16/32 por abajo y 20/32 por arriba; rho 3/32 y 12/32; beta 4/32 y 4/32;
alpha 0/32. El IC de mu toca el borde del rango en la mayoría de los casos.

### 3.3 Empinamiento del perfil (rango máx−mín de SSE_norm, mediana)

| Parámetro | n10 ruido 0 % | n10 ruido 10 % | n20 ruido 0 % | n20 ruido 10 % |
|-----------|--------------|---------------|--------------|----------------|
| rho | 0.73 | 0.73 | 1.53 | 1.62 |
| alpha | 2.84 | 2.99 | 5.95 | 6.53 |
| beta | 3.27 | 3.08 | 6.86 | 6.23 |
| mu | **0.06** | **0.10** | **0.12** | **0.14** |

Umbral de referencia: 0.0384. El perfil de mu apenas se mueve: su rango
mediano de SSE es **~50× menor que el de alpha/beta**. El perfil de mu es
casi plano en toda la malla; el de alpha y beta es empinado y con mínimo
claro. Más puntos (n20 vs. n10) empinan rho/alpha/beta ~2×, pero a mu
apenas lo mueven (0.06→0.12).

### 3.4 Cobertura del IC95 (verdadero dentro del IC; n=8 por celda)

| Parámetro | n10 0 % | n10 10 % | n20 0 % | n20 10 % |
|-----------|---------|----------|---------|----------|
| rho | 1.00 | 1.00 | 1.00 | 0.88 |
| alpha | 1.00 | 1.00 | 1.00 | 0.50 |
| beta | 1.00 | 1.00 | 0.88 | 0.63 |
| mu | 1.00 | 1.00 | 1.00 | 0.88 |

A ruido 0 % la cobertura es perfecta (el verdadero es el mínimo del
perfil: ΔSSE verdadero−mínimo tiene mediana 1e-05 en los 4 parámetros).
A ruido 10 % baja, sobre todo en alpha (0.50) y beta (0.63) en n20 —
con n=8 por celda, 0.50 son 4/8 casos; es señal de alerta, no una
estimación precisa de cobertura.

### 3.5 Ajuste libre ODE directo (baseline; 32 ajustes)

MAE del theta MLE vs. verdadero:

| Escenario | rho | alpha | beta | mu |
|-----------|-----|-------|------|----|
| n10 ruido 0 % | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| n20 ruido 0 % | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| n10 ruido 10 % | 0.0254 | 0.0362 | 0.0046 | 0.0162 |
| n20 ruido 10 % | 0.0234 | 0.0297 | 0.0053 | 0.0307 |

A ruido 10 % (16 ajustes): MAE global rho 0.024 (máx 0.071, P001),
alpha 0.033 (máx 0.127, P007), beta 0.005 (máx 0.016, P000),
mu 0.023 (máx 0.075, P002). En términos relativos al rango: rho 6 %,
alpha 4 %, beta 3 %, mu **12 %**. SSE_min libre mediano: ~2e-09 a ruido
0 % (ajuste exacto) y 0.25 (n10) / 0.49 (n20) a ruido 10 %.

**Lectura:** sin ruido, el MLE global *es* el theta verdadero en los
32/32 ajustes. El sistema es estructuralmente identificable con 10–20
observaciones equiespaciadas de T/E/R para rho, alpha y beta; mu es
identificable en el MLE pero con curvatura tan baja que cualquier ruido
lo desplaza mucho (MAE relativo 12 % a ruido 10 %).

---

## 4. Compensaciones

### 4.1 Dentro del perfil: qué hace el resto de theta cuando se fija un parámetro

Correlación (pooled, 352 puntos por parámetro fijado) entre el valor
fijado en la malla y el valor reoptimizado de cada otro parámetro:

| Parámetro fijado | rho_opt | alpha_opt | beta_opt | mu_opt |
|---|---|---|---|---|
| rho | — | **+0.74** | −0.28 | +0.49 |
| alpha | **+0.85** | — | +0.44 | +0.72 |
| beta | −0.61 | +0.01 | — | **−0.78** |
| mu | +0.16 | +0.14 | −0.10 | — |

Ejemplo concreto (P000, n20_noise00, rho fijado): rho 0.10 → alpha_opt
0.140, beta_opt 0.190, mu_opt 0.010; rho 0.50 → alpha_opt 0.480,
beta_opt 0.123, mu_opt 0.119. **Subir rho se compensa subiendo alpha**
(más proliferación se equilibra con más citotoxicidad) y bajando beta.
Ejemplo beta fijado (mismo paciente): beta 0.01 → mu_opt 0.132,
rho_opt 0.419; beta 0.20 → mu_opt 0.010 (borde inferior), rho_opt 0.307.
**Subir beta se compensa bajando mu hasta el borde** y bajando rho.

Fijar mu, en cambio, casi no mueve a los demás (|r| ≤ 0.16): mu no
compensa nada porque casi no afecta a la trayectoria (ver §5).

### 4.2 Correlaciones de los theta inferidos por la BINN en E1 (variante A, n=32)

**Theta inferido vs. theta inferido:**

| Par | n20 ruido 0 % (r, p) | n10 ruido 0 % (r, p) |
|---|---|---|
| rho–alpha | **−0.999, 5e-40** | **−0.999, 2e-39** |
| rho–beta | +0.953, 5e-17 | +0.957, 1e-17 |
| alpha–beta | −0.950, 1e-16 | −0.951, 7e-17 |
| rho–mu | −0.514, 0.003 | −0.578, 5e-04 |
| alpha–mu | +0.508, 0.003 | +0.575, 6e-04 |
| beta–mu | −0.313, 0.08 | −0.394, 0.03 |

**Errores (inferido−verdadero) entre sí:** solo rho–alpha es
significativa: r = **+0.595, p = 0.0003** en ambos escenarios; el resto
|r| ≤ 0.23, p ≥ 0.20. Es decir, cuando la BINN sobreestima rho también
suele sobreestimar alpha (en error), aunque sus valores inferidos estén
casi perfectamente anticorrelacionados.

**Inferido vs. verdadero (diagonal):** rho r = 0.37, alpha r = 0.74,
beta r = 0.05, mu r = −0.01 (n20_noise00) — coincide con E1_RESULTS.md.
Cruzados: rho inferido correlaciona −0.73 con alpha verdadero y beta
inferido −0.68 con alpha verdadero: el theta inferido responde más al
alpha verdadero que a su propio parámetro.

**Error vs. verdadero:** r ≈ −0.96 a −0.99 para cada parámetro con su
propio valor verdadero (p < 1e-18). Esto es el artefacto de contracción:
como el inferido es casi constante, error ≈ constante − verdadero.
No es compensación entre parámetros; es la firma de que la BINN no
usa los datos para mover theta.

**Lectura:** los theta de la BINN viven prácticamente en una **cresta
1D**: rho, alpha y beta inferidos se mueven juntos a lo largo de una
sola dirección (rho↑, alpha↓, beta↑). Esa es exactamente la dirección
compensatoria del sistema: subir rho y bajar alpha mantienen T(t)
casi igual (ver §4.1: dentro de un paciente, rho y alpha se mueven
juntos para compensarse; entre pacientes, la BINN recorre esa cresta
en sentido contrario según el alpha verdadero). La red encontró la
cresta y se quedó en ella. El ODE directo, con el mismo SSE, no lo
hace: su MLE es el verdadero.

---

## 5. Sensibilidad: qué variable y qué ventana informa cada parámetro

Media de |S| (elasticidad normalizada) sobre P000–P007; entre paréntesis
el máximo medio de |S|.

### 5.1 Ventana completa 0–30

| Parámetro | T | E | R |
|-----------|-----|-----|-----|
| rho | 0.47 (1.34) | 0.40 (0.71) | 0.73 (1.26) |
| alpha | 0.49 (1.20) | 0.45 (0.82) | 0.73 (1.22) |
| beta | 0.03 (0.08) | 0.03 (0.07) | **0.67 (1.06)** |
| mu | 0.05 (0.12) | 0.03 (0.08) | 0.07 (0.12) |

### 5.2 Por ventana

| Parámetro | Ventana | T | E | R |
|-----------|---------|-----|-----|-----|
| rho | 0–10 | **0.90** | 0.14 | 0.52 |
| rho | 10–20 | 0.44 | 0.61 | **1.11** |
| rho | 20–30 | 0.07 | 0.44 | 0.59 |
| alpha | 0–10 | **0.66** | 0.10 | 0.33 |
| alpha | 10–20 | 0.66 | 0.66 | **1.11** |
| alpha | 20–30 | 0.16 | 0.61 | 0.76 |
| beta | 0–10 | 0.03 | 0.00 | 0.57 |
| beta | 10–20 | 0.05 | 0.05 | **0.93** |
| beta | 20–30 | 0.01 | 0.05 | 0.51 |
| mu | 0–10 | 0.04 | 0.03 | 0.01 |
| mu | 10–20 | 0.09 | 0.06 | 0.10 |
| mu | 20–30 | 0.03 | 0.02 | 0.09 |

Signo medio de S (0–30): rho + en T/E/R; alpha − en T/E/R (más
citotoxicidad baja todo); beta + en R (y casi nada en T/E); mu − en E,
+ en T/R (débil).

**Lectura:**

- **R no es una variable secundaria: es la que más informa.** La
  sensibilidad media de R a rho (0.73) y alpha (0.73) supera a la de T
  (0.47/0.49) y E (0.40/0.45), porque R acumula la historia de T
  (dR/dt = beta·T − kdeg·R). Sin observaciones de R, beta sería
  inidentificable: beta solo mueve R (T 0.03, E 0.03) y su máximo de |S|
  en T/E es 0.08. **Beta se identifica exclusivamente a través de R.**
- **La ventana 10–20 es la más informativa para rho, alpha y beta**
  (R: 1.11, 1.11 y 0.93). La ventana 0–10 informa rho y alpha a través
  de T (0.90 y 0.66). La ventana 20–30 casi no informa T (rho 0.07,
  alpha 0.16) porque T ya colapsó a ~0 al final; ahí solo quedan E y R.
- **Mu no informa nada en ninguna variable ni ventana.** Su media de
  |S| máxima es 0.10 (ventana 10–20, R) y su máximo medio 0.12, frente
  a máximos de 1.2–1.3 para rho/alpha y 1.06 para beta en R. Es decir,
  **un cambio del 100 % en mu mueve la trayectoria ~10× menos que un
  cambio del 100 % en rho o alpha.** Mu actúa solo vía −mu·E·T en dE/dt
  y su efecto queda ahogado por el resto de términos de E. Con ruido
  del 10 % de la escala, la señal de mu queda por debajo del ruido.
- Consecuencia para el diseño de muestreo: concentrar puntos en 0–20
  (sobre todo 10–20) ayuda a rho/alpha/beta; para mu no hay ventana
  que lo salve con este diseño — haría falta medir E con mucho menos
  ruido, observar más temprano con E·T grande, o fijar mu con un prior.

---

## 6. Veredicto

| Parámetro | ¿Estructuralmente identificable con estos datos? | ¿Por qué? |
|-----------|--------------------------------------------------|-----------|
| **rho** | **Sí**, con precisión moderada | Perfil empinado (rango SSE 0.7–1.6), mínimo único estrecho en 30/32, IC95 mediano 24–37 % del rango. ODE directo: MAE 0.024 a ruido 10 %. Su compensación es con alpha (+0.74 dentro del perfil). |
| **alpha** | **Sí, el más identificable** | Perfil más empinado junto con beta (rango SSE 2.8–6.5), mínimo único estrecho en 32/32, IC95 mediano 7–16 % del rango, sin censura. ODE directo: MAE 0.033 a ruido 10 %. |
| **beta** | **Sí, solo vía R** | Perfil empinado (rango SSE 3.1–6.9), estrecho en 28/32, IC95 mediano 7–15 % del rango. Sensibilidad en T/E ≈ 0.03: sin R no hay beta. Compensa con mu (−0.78) y rho (−0.61). ODE directo: MAE 0.005 a ruido 10 % (el mejor). |
| **mu** | **No, en la práctica** | Perfil plano (5/32) o valle (21/32), rango SSE mediano 0.06–0.14 (~50× menor que alpha/beta), IC95 mediano cubre 63–86 % del rango, extremos censurados en la mayoría. Sensibilidad ~10× menor que rho/alpha en todas las variables y ventanas. ODE directo lo recupera a ruido 0 %, pero a ruido 10 % su MAE relativo es 12 %, el peor. |

**Tres conclusiones para E2:**

1. **El fallo de E1 no es de identificabilidad.** El ODE directo con
   los mismos datos y el mismo SSE recupera theta (MAE 0.0000 a ruido
   0 %; ≤0.033 a ruido 10 %), mientras la BINN no lo recupera ni sin
   ruido. E2 debe comparar BINN vs. ODE directo y atribuir la
   diferencia a la arquitectura/entrenamiento (optimización de theta
   dentro de la red, inicialización centrada, pérdida física), no al
   problema. Si la BINN no iguala al ODE directo, el problema es la
   BINN.
2. **Mu es el cuello de botella real.** Ningún método basado solo en
   estos datos lo va a recuperar con precisión: su perfil es plano y
   su señal está por debajo del ruido del 10 %. Opciones honestas:
   fijarlo con un prior / valor de literatura, medir E con menos ruido,
   o reportar mu como no identificable y excluirlo de las métricas de
   éxito (o bajar su umbral). No prometer su recuperación.
3. **El diseño de muestreo importa más que n_obs.** La ventana 10–20
   concentra la información de rho/alpha/beta y R es el canal de beta.
   Más puntos equiespaciados (E1: n5→n20 no movió el GSI) no ayudan;
   puntos concentrados en 0–20, con R bien medida, sí deberían. Es la
   hipótesis a probar en el siguiente bloque de E2.

---

## 7. Limitaciones y pendientes

- **Solo 8 pacientes (P000–P007), no 32.** La malla completa de 8
  pacientes costó 2 206 s de CPU (~15 min en pared con 4 workers);
  ampliar a 32 pacientes costaría ~4× (~1 h en pared). Los 8 cubren
  bien el rango de theta (rho 0.14–0.49, alpha 0.22–0.70, beta
  0.016–0.131, mu 0.027–0.194), pero la cobertura del IC95 (n=8 por
  celda) es orientativa, no una estimación precisa.
- **Malla de 11 puntos**: el mínimo del perfil se interpola entre
  puntos; el IC95 usa el MLE libre como referencia, no el mínimo de
  la malla, para no sesgarlo cuando la malla no contiene el verdadero.
- **Multi-start de 3 inicios**: no hay garantía formal de óptimo
  global, pero el ajuste libre llegó al verdadero exacto en 32/32
  casos a ruido 0 %, lo que valida empíricamente la optimización.
- **Ruido 0 % usa sigma_ref = 0.10** para el IC (ver §1.2): esos IC
  son de referencia, no verosimilitud exacta.
- **Sensibilidad local** (derivadas en el verdadero, paso 1 %): no
  mide identificabilidad global; el profile likelihood es el que
  responde eso.
- **No se corrió E3 ni se cambió el Maestro v1.0.** No se usaron datos
  reales. Pendiente (fuera de este bloque): baseline ODE directo
  completo en los 32 pacientes y 16 escenarios, y diseño de muestreo
  concentrado en 0–20.

---

## 8. Archivos

- Informe: `e2/profile/PROFILE_REPORT.md` (este archivo)
- Código: `profile_likelihood.py`, `sensitivity.py`, `correlations.py`,
  `run_all.sh` (+ `README.md`)
- Resultados: `profile_likelihood.csv` (1 408 filas),
  `profile_summary.csv` (128 filas), `free_fit.csv` (32 filas),
  `correlations.csv` (112 filas), `sensitivity.csv` (384 filas),
  `sensitivity_summary.csv`, `e1_theta_descriptives_*.csv`,
  `profile_run_meta.json`
- Evidencia por unidad: `parts/<paciente>_<escenario>/` y `logs/`
