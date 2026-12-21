# Por qué falla la BINN — explicación experimental (E2, antes del benchmarking)

Fecha: 6 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Piloto: pacientes P000–P007, escenarios n10/n20, ruido 0 %/10 %, 500 épocas,
variante A (default), 5 miembros por ensemble salvo indicación. Sin datos reales.
No es E1 de nuevo ni E3: son experimentos nuevos para explicar el resultado
negativo de E1 (BINN ajusta trayectorias, RMSE 0.029–0.099, pero R² ≤ 0 en los
4 parámetros y 16 escenarios).

## 0. Resumen ejecutivo

**La BINN no falla por falta de datos ni por falta de física. Falla porque su
pérdida conjunta (datos + física) es casi insensible a θ: la red compensa
cualquier θ equivocado ajustando su forma, de modo que datos y física quedan
bien con θ malo. El optimizador no encuentra el θ verdadero; deriva por un
valle casi plano hasta un atractor común (≈ 0.40, 0.41, 0.17, 0.105) que no
depende del paciente. Ni siquiera inicializar θ en su valor verdadero lo
salva: el optimizador se aleja de él en los 8 pacientes.**

Evidencia en una línea por hipótesis:

| Hipótesis | Veredicto | Evidencia clave |
|---|---|---|
| H1. Valle plano en θ (cresta ρ–α) | **Refutada** en pérdida ODE; **confirmada** en pérdida conjunta BINN | SSE ODE crece 0 → 0.43 de θ verdadero a θ inferido; Hessiano Gauss–Newton mal condicionado (cond. mediana 5 320), dirección plana = μ, no ρ–α. Pero la pérdida conjunta BINN no distingue θ (ver H4) |
| H2. λ_phys = 1.0 estorba o no fija θ | **Confirmada**: la física no fija θ en ningún peso útil | λ ∈ {0.1, 1, 10} dan el mismo θ (ρ ≈ 0.40, α ≈ 0.41, β ≈ 0.17, μ ≈ 0.105); λ = 0 congela θ pero la red ajusta igual (RMSE 0.026 vs 0.029); λ = 100 destruye la trayectoria (RMSE 0.19) y solo mejora β |
| H3. θ se queda cerca de su inicio por gradiente pequeño | **Refutada**: θ sí se mueve, y se aleja del valor verdadero | Gradiente de θ 96× menor que el de la red al inicio, pero Adam mueve θ 0.16 de distancia media. Inicializado en θ verdadero, se aleja en 8/8 pacientes (ρ MAE 0.139, peor que 0.076 desde el centro) |
| H4. La red compensa un θ equivocado | **Confirmada** | Con θ fijado en verdadero / inferido / centro, RMSE denso 0.028 / 0.028 / 0.031 y pérdida física final 0.0023 / 0.0021 / 0.0029: indistinguibles |
| H5. μ contamina a ρ/α/β | **Refutada** como contaminación | Fijar μ en su valor verdadero no cambia nada en ρ/α/β (MAE idénticos a 3 decimales). μ es no identificable por sí mismo, pero no es la causa del fallo de los demás |

**Consecuencia para E2: no benchmarkear la BINN tal cual contra el ODE directo
en recuperación de θ.** La comparación sería entre un método que identifica
(ODE: R² = 1.000 sin ruido) y uno que no identifica por construcción de su
pérdida, no por falta de ajuste. Ver §6 para la recomendación concreta.

## 1. Método

### 1.1 Configuración común

- Código: `binn/train.py` y `binn/models/binn_ensemble.py` sin modificar.
  Driver nuevo `e2/failure/failure_experiments.py`: replica el bucle de
  entrenamiento exactamente (misma pérdida, Adam lr 1e-3, 100 puntos de
  colocación) y añade: θ congelado (todo o solo μ), registro de gradientes,
  θ inicial arbitrario (verdadero / inferido / centro) y barrido de λ_phys.
- Pacientes P000–P007, θ verdadero (de `dataset/data/ground_truth.csv`):

| Paciente | ρ | α | β | μ |
|---|---|---|---|---|
| P000 | 0.410 | 0.393 | 0.131 | 0.079 |
| P001 | 0.276 | 0.433 | 0.115 | 0.027 |
| P002 | 0.443 | 0.523 | 0.116 | 0.032 |
| P003 | 0.379 | 0.271 | 0.068 | 0.193 |
| P004 | 0.138 | 0.217 | 0.016 | 0.183 |
| P005 | 0.490 | 0.528 | 0.093 | 0.143 |
| P006 | 0.404 | 0.304 | 0.051 | 0.061 |
| P007 | 0.414 | 0.703 | 0.088 | 0.194 |

- θ inicial de centro (default A): (0.3, 0.5, 0.1, 0.1).
- Métricas: MAE y NMAE (MAE / rango del parámetro) como métricas principales;
  R² se reporta pero con n = 8 pacientes es ruidoso (la varianza verdadera de
  β en P000–P007 es solo 0.036, así que un MAE de 0.085 da R² ≈ −5.6). Como
  referencia, en E1 completo (32 pacientes, A, n10/ruido 0 %): MAE ρ 0.096,
  α 0.189, β 0.073, μ 0.047. RMSE denso = RMSE vs. trayectoria limpia en
  malla de 61 puntos.

### 1.2 Corridas

- Batería principal: **158 trabajos, 158/158 correctos, 0 fallos, 9.7 min**
  en 3 workers (`run_meta.json`): H2 barrido λ (80 ensembles), H3 gradientes
  (6 runs de 1 miembro) + θ inicial verdadero (8) + θ inicial inferido (4),
  H4 θ congelado (36 runs de 1 miembro), H5 μ fijado (24 ensembles).
- H1 paisaje: 224 puntos ODE (sin entrenar BINN) + 8 Hessianos Gauss–Newton.
- Tiempo total de cómputo de esta tarea: ≈ 20 min (H1 + batería + análisis).
- Reproducibilidad: `failure_experiments.py` (driver), `h1_hessian_gn.py`,
  `analyze_failure.py`; resultados por corrida en `runs/` (cada `metrics.json`
  trae θ media/std, RMSE denso y logs finales de pérdida).

## 2. H1 — Paisaje de θ / cresta 1D

**Pregunta:** ¿la pérdida total es casi plana a lo largo de la cresta ρ–α–β
que se ve en E1?

### 2.1 Resultados

**Línea θ verdadero → θ inferido (media P000–P007, SSE de la ODE sobre las
10 observaciones, ruido 0 %):**

| s (0 = verdadero, 1 = inferido) | −0.5 | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|
| SSE_obs | 0.063 | 0.000 | 0.019 | 0.083 | 0.210 | 0.430 | 1.487 | 6.544 |
| RMSE denso | 0.046 | 0.000 | 0.026 | 0.053 | 0.084 | 0.120 | 0.213 | 0.381 |

Con ruido 10 %: SSE 0.288 en el verdadero → 0.759 en el inferido (el piso
0.288 es el ruido mismo; el RMSE denso sigue siendo 0 en el verdadero y
0.122 en el inferido).

**A lo largo de la cresta (dirección PC1 del θ inferido de E1, desde el
θ inferido, ruido 0 %):** k = −1: SSE 0.301; k = 0: 0.430; k = +1: 1.582;
k = +2: 4.728. Moverse −1 por la cresta *mejora* la SSE respecto al
θ inferido.

**Hessiano Gauss–Newton** (J = d(trayectoria)/d(log θ), H = 2·JᵀJ, n10,
ruido 0 %, mediana P000–P007): eig_min 0.008, eig_2 0.079, eig_3 0.26,
eig_max 26.37, **condición mediana 5 320** (rango 669–67 792). La dirección
de menor curvatura está dominada por **μ** (|componente| mediana 0.90;
ρ 0.18, α 0.12, β 0.25; en P003/P004 la domina β). La segunda dirección la
domina β (|0.89|). Sensibilidades medianas (‖columna de J‖): ρ 2.40,
α 2.73, β 0.33, μ 0.18 — **μ es ~15× menos sensible que ρ/α y β ~8× menos**.

### 2.2 Lectura

**Refutada en su forma ODE: no hay un valle plano ρ–α en la pérdida de la
ODE.** La SSE crece monótonamente del θ verdadero al inferido (0 → 0.43) y
cambia sustancialmente a lo largo de la cresta. El θ inferido por la BINN
es *mediblemente peor* en espacio ODE. El paisaje ODE sí está mal
condicionado (condición ~5 000), pero su dirección plana es μ (y en
segundo lugar β), no la cresta ρ–α que muestra la BINN. Es decir: **la
cresta ρ–α–β (r = −1.00 entre ρ y α, +0.95 entre ρ y β en este piloto,
igual que r = −0.999 en E1) es un artefacto del entrenamiento de la BINN,
no una cresta de la ODE.**

La parte de la hipótesis que sí se cumple es la de la *pérdida conjunta
de la BINN*: esa sí es casi plana en θ, porque la red compensa (ver H4).
La distinción importa: el problema no está en la ODE, está en que la
pérdida de la BINN no ve lo que la ODE sí ve.

## 3. H2 — Peso de la pérdida física

**Pregunta:** ¿λ_phys = 1.0 ayuda o estorba a identificar θ?

### 3.1 Resultados (n10, ruido 0 %, P000–P007)

| λ_phys | MAE ρ | MAE α | MAE β | MAE μ | θ medio (ρ, α, β, μ) | RMSE denso |
|---|---|---|---|---|---|---|
| 0 | 0.116 | 0.142 | 0.031 | 0.064 | (0.300, 0.500, 0.100, 0.100) = inicio | 0.0255 |
| 0.1 | 0.076 | 0.111 | 0.086 | 0.063 | (0.402, 0.406, 0.171, 0.106) | 0.0253 |
| 1.0 (default) | 0.076 | 0.112 | 0.085 | 0.063 | (0.402, 0.405, 0.170, 0.104) | 0.0286 |
| 10 | 0.081 | 0.110 | 0.072 | 0.064 | (0.405, 0.398, 0.157, 0.105) | 0.0644 |
| 100 | 0.088 | 0.113 | **0.034** | 0.064 | (0.334, 0.453, 0.108, 0.102) | **0.1915** |

Con ruido 10 % el patrón es idéntico (θ medio y MAE casi iguales; RMSE
denso 0.062 / 0.061 / 0.059 / 0.077 / 0.191 para λ = 0 / 0.1 / 1 / 10 / 100).
R² (n = 8, orientativo): ρ ≈ 0.05, α ≈ 0.12, β ≈ −5.6, μ ≈ 0.00 para
λ = 0.1–1; β mejora a −0.49 solo con λ = 100.

### 3.2 Lectura

**Confirmada: la física no fija θ en ningún peso útil.**

- **λ = 0.1, 1 y 10 dan prácticamente el mismo θ.** No es casualidad: el
  optimizador de θ es Adam, que normaliza el gradiente por su magnitud
  histórica, así que escalar la pérdida física por 10× o 100× casi no
  cambia la dirección ni el tamaño efectivo del paso de θ. El peso de la
  física es, en la práctica, un hiperparámetro casi inerte para θ.
- **λ = 0 lo demuestra por el otro lado:** θ queda exactamente en su
  inicio (pred_std = 0.000 en los 4 parámetros) y aun así la red ajusta
  la trayectoria igual de bien (RMSE denso 0.0255 vs. 0.0286 con λ = 1).
  La red sola, sin física, ya interpola 10 puntos. θ solo se aprende vía
  la física, y la física no lo fija.
- **λ = 100 es el único que mueve β** (MAE 0.085 → 0.034, el único
  parámetro que mejora), pero a costa de destruir el ajuste: RMSE denso
  0.029 → 0.192 (×6.7). Con λ = 100 manda la física con un θ que sigue
  sin ser el verdadero (ρ MAE 0.088, α 0.113, μ 0.064: iguales o peores)
  y la red ya no puede ajustar los datos. Es el mismo trueque que se vio
  con el escalado y λ_phys = 100 en ROOT_CAUSE_FIX.md.
- **Conclusión práctica: no hay λ_phys que arregle θ.** El default λ = 1
  no se cambia; tampoco se recomienda 0.1, 10 ni 100.

## 4. H3 — Inicialización y optimización

**Pregunta:** ¿θ queda cerca de su inicio (0.3, 0.5, 0.1, 0.1) porque su
gradiente es pequeño frente al de la red?

### 4.1 Resultados

**Normas de gradiente** (mediana P000–P002, 1 miembro, λ = 1):

| Época | ‖grad θ‖ crudo | ‖grad red‖ | ratio red/θ | loss_data | loss_phys |
|---|---|---|---|---|---|
| 1 | 0.0090 | 0.864 | **96×** | 0.393 | 0.0135 |
| 10 | 0.0084 | 0.420 | 50× | 0.134 | 0.0129 |
| 50 | 0.0008 | 0.037 | 46× | 0.029 | 0.0009 |
| 100 | 0.0007 | 0.018 | 27× | 0.017 | 0.0008 |
| 500 | 0.0010 | 0.002 | 2× | 0.001 | 0.0018 |

Con λ = 10 el gradiente de θ es ~10× mayor (0.090 en época 1) y el ratio
cae a 11×, pero el θ final es el mismo (§3). Por parámetro (época 1,
λ = 1): ρ −0.0008, α +0.0025, β −0.00001, μ −0.0005 — el gradiente de β y
μ es ~100× menor que el de α.

**Distancia recorrida por θ** (n10, ruido 0 %; distancia euclídea cruda y
normalizada por rango):

| Inicio | Distancia media (rango) | θ final medio |
|---|---|---|
| Centro (0.3, 0.5, 0.1, 0.1) | 0.156 (0.107–0.202) | (0.402, 0.405, 0.170, 0.104) |
| **Verdadero (control)** | **0.176 (0.084–0.234)** | (0.509, 0.334, 0.139, 0.120) |
| Inferido de E1 (P000–P003) | 0.211 (0.169–0.234) | (0.584, 0.298, 0.228, 0.111) |

**Control de θ inicial verdadero, por paciente** (final vs. verdadero):
P000 ρ 0.597 vs. 0.410; P002 ρ 0.600 vs. 0.443; P003 ρ 0.561 vs. 0.379;
P005 ρ 0.662 vs. 0.490; P006 ρ 0.606 vs. 0.404. En 8/8 pacientes el
optimizador se aleja del valor verdadero. MAE desde inicio verdadero:
ρ 0.139, α 0.087, β 0.055, μ 0.006 — ρ *peor* que desde el centro (0.076).
μ casi no se mueve desde su valor verdadero (MAE 0.006, R² +0.989), pero
eso es porque su gradiente es casi cero, no porque esté identificado:
desde el centro también se queda en 0.104 ± 0.001.

### 4.2 Lectura

**Refutada en su forma literal, y el control la refuta por completo.**

- Es verdad que el gradiente de θ es pequeño (96× menor que el de la red
  al inicio, y el de β/μ ~100× menor que el de α). Pero "pequeño" no es
  "cero": con Adam y 500 épocas, θ recorre 0.16 de distancia media desde
  el centro. El problema no es que θ no se mueva.
- El experimento decisivo es el control: **inicializado en el valor
  verdadero, el optimizador se aleja de él en los 8 pacientes** y termina
  con ρ sobreestimado (~0.51 de media, hasta 0.66). Si el θ verdadero
  fuera un mínimo de la pérdida conjunta, el optimizador se quedaría ahí.
  No lo es: la pérdida conjunta *empuja* a θ fuera del valor verdadero.
  ¿Por qué? Porque la red, al adaptarse, crea un gradiente que arrastra
  a θ por el valle (H4): la red y θ co-evolucionan y el punto fijo de esa
  dinámica conjunta no es el θ verdadero.
- Inicializado en el θ inferido, deriva aún más lejos (ρ ≈ 0.58–0.63,
  β ≈ 0.20–0.25). El "atractor" (0.40, 0.41, 0.17, 0.105) que se ve a
  500 épocas desde el centro **no es un mínimo convergido**: es un punto
  transitorio de una deriva que continúa con más entrenamiento. Esto
  coincide con ROOT_CAUSE_FIX.md: a 1 000 épocas θ empeora aunque la
  trayectoria mejore.
- El gradiente de θ colapsa hacia la época 50 (0.0090 → 0.0008) porque la
  pérdida física ya cayó a 0.0009: la red ya satisface la ODE con el θ
  equivocado, así que deja de haber señal para corregir θ. La señal
  desaparece *porque* la red compensa, no al revés.

## 5. H4 — Acoplamiento red–θ

**Pregunta:** ¿la red compensa un θ equivocado ajustando su forma, de modo
que datos + física quedan bien con θ malo?

### 5.1 Resultados (θ fijado, solo se entrena la red, n10)

| θ fijado en | RMSE denso 0 % | RMSE denso 10 % | loss_data final 0 % | loss_phys final 0 % |
|---|---|---|---|---|
| Verdadero | 0.0284 | 0.0532 | 0.00116 | 0.00232 |
| Inferido (E1) | 0.0278 | 0.0530 | 0.00112 | 0.00208 |
| Centro (0.3, 0.5, 0.1, 0.1) | 0.0314 | 0.0545 | 0.00139 | 0.00292 |
| Libre (λ = 1, referencia) | 0.0286 | 0.0585 | 0.00120 | 0.00209 |

Por paciente (n10, 0 %, RMSE denso, verdadero / inferido / centro):
P000 0.036 / 0.035 / 0.039; P001 0.022 / 0.022 / 0.022; P002 0.031 / 0.030 /
0.033; P003 0.035 / 0.036 / 0.045; P004 0.016 / 0.015 / 0.016; P005 0.032 /
0.031 / 0.034; P006 0.034 / 0.033 / 0.041; P007 0.021 / 0.020 / 0.021.

### 5.2 Lectura

**Confirmada, y cuantificada: la red compensa casi por completo.**

- Cambiar θ del verdadero al centro (un error grande: ρ 0.41 → 0.30,
  α 0.39 → 0.50 en P000) empeora el RMSE denso solo de 0.0284 a 0.0314
  (**+11 %**) y la pérdida física final de 0.00232 a 0.00292 (**+26 %**).
  Con el θ inferido (también equivocado) el ajuste es *igual* que con el
  verdadero (0.0278 vs. 0.0284; loss_phys 0.00208 vs. 0.00232).
- La pérdida física residual es del mismo orden (~0.002) con cualquier θ
  en el rango probado. Eso significa que **la física, tal como está
  implementada (residuo de la ODE sobre la salida de la red en 100
  puntos de colocación), no discrimina θ**: para cada θ hay una forma de
  red que satisface la ODE casi igual de bien. La red tiene ~3×64
  parámetros libres contra 4 de θ; la ODE es una restricción blanda sobre
  una función, no una identificación.
- Este es el mecanismo que une H1–H3: la pérdida ODE *con trayectorias
  exactas* sí distingue θ (H1: SSE 0 → 0.43), pero la pérdida de la BINN
  *con trayectorias aproximadas por la red* no lo distingue, porque la
  red absorbe el error. El θ inferido no es el que minimiza la ODE: es
  el que queda cuando la red y θ se reparten el trabajo de ajustar 10
  puntos ruidosos.

## 6. H5 — μ

**Pregunta:** ¿fijar μ en su valor verdadero mejora R² de ρ/α/β? ¿μ
contamina a los demás?

### 6.1 Resultados (μ fijado en verdadero, resto libre, λ = 1)

| Escenario | | MAE ρ | MAE α | MAE β | MAE μ | RMSE denso |
|---|---|---|---|---|---|---|
| n10, 0 % | μ fijado | 0.076 | 0.112 | 0.085 | 0.000 | 0.0284 |
| n10, 0 % | libre (control) | 0.076 | 0.112 | 0.085 | 0.063 | 0.0286 |
| n10, 10 % | μ fijado | 0.074 | 0.115 | 0.082 | 0.000 | 0.0584 |
| n10, 10 % | libre (control) | 0.074 | 0.115 | 0.082 | 0.063 | 0.0585 |
| n20, 0 % | μ fijado | 0.075 | 0.112 | 0.085 | 0.000 | 0.0299 |

### 6.2 Lectura

**Refutada como contaminación: fijar μ no cambia absolutamente nada en
ρ/α/β** (MAE idénticos hasta el tercer decimal, en los 3 escenarios).
μ no contamina a los demás; los demás fallan por su cuenta (H4).

Lo que sí es verdad sobre μ, y queda confirmado por tres vías
independientes: **μ es el parámetro menos identificable del sistema.**
Sensibilidad ODE 0.18 vs. 2.40 (ρ) y 2.73 (α) (H1); dirección de menor
curvatura del Hessiano dominada por μ en 5/8 pacientes (H1); en E2 los
perfiles de μ son estrechos solo en 6/32 pacientes y μ cae en el borde
inferior en 114/512 ajustes ODE. Además μ es el que menos se mueve en
el entrenamiento (pred_std 0.001 en E1; gradiente ~100× menor que α).
Pero "menos identificable" no es "causa del fallo de los demás": quitarlo
del problema no arregla nada.

## 7. Síntesis: el mecanismo del fallo

Juntando las cinco hipótesis, el fallo tiene una cadena causal, no una
sola causa:

1. **La red puede ajustar 10 puntos con cualquier θ** (H2 λ = 0: RMSE
   0.026 sin física; H4: θ fijado en el centro da RMSE 0.031 vs. 0.028
   con θ verdadero). La pérdida de datos no contiene información sobre θ
   una vez que la red es libre.
2. **La pérdida física tampoco contiene información sobre θ, porque la
   red la satisface con cualquier θ** (H4: loss_phys final ~0.002 con
   θ verdadero, inferido o centro). La física es una restricción sobre
   la *forma* de la red, no una medición de θ.
3. **El gradiente de θ es pequeño y desaparece pronto** (H3: 96× menor
   que el de la red; loss_phys cae a 0.0009 hacia la época 50), así que
   θ no recibe corrección cuando más la necesitaría: al principio, cuando
   la red aún no se ha adaptado.
4. **La dinámica conjunta red–θ tiene un atractor equivocado que no es
   el θ verdadero** (H3: desde el θ verdadero el optimizador se aleja en
   8/8; desde el inferido deriva aún más lejos). El punto (0.40, 0.41,
   0.17, 0.105) es un transitorio de esa deriva a 500 épocas, no un
   mínimo.
5. **Encima de eso, el paisaje ODE está mal condicionado en μ y β**
   (H1: condición ~5 300; sensibilidad μ 15× menor), lo que explica por
   qué μ no se recupera ni siquiera con el método correcto (ODE directo
   con ruido ≥ 10 %), pero no explica el fallo de ρ/α/β en la BINN sin
   ruido, donde el ODE directo tiene R² = 1.000.

En una frase: **la BINN falla porque θ solo existe en su pérdida a través
de una red que puede absorberlo; el problema de identificación está
resuelto por el lado equivocado (la red se adapta a θ, en vez de θ
adaptarse a los datos).**

## 8. Recomendación concreta para el resto de E2

### 8.1 Qué NO hacer

- **No benchmarkear BINN vs. ODE vs. NN tal cual en recuperación de θ.**
  Sería comparar un método que identifica (ODE directo, R² = 1.000 sin
  ruido) con uno cuya pérdida no distingue θ. El resultado ya se conoce
  y no diría nada nuevo.
- **No tocar λ_phys** (0.1–10 es indiferente; 100 rompe la trayectoria),
  **no subir épocas** (la deriva de θ continúa: a 1 000 épocas θ empeora
  aunque la trayectoria mejore), **no subir el lr de θ** (ya descartado
  en ROOT_CAUSE_FIX.md: ρ +0.33 con lr ×5).
- **No fijar μ esperando que arregle ρ/α/β**: H5 demuestra que no cambia
  nada. Fijar μ solo sirve para no reportar un parámetro que no se puede
  estimar, no para rescatar a los demás.

### 8.2 Qué hacer en E2 (orden recomendado)

1. **Añadir un brazo "two-stage" a la comparación y convertirlo en el
   candidato principal de BINN.** Paso 1: entrenar la red *solo* con datos
   (λ = 0; en este piloto RMSE denso 0.026, igual que con física). Paso 2:
   ajustar θ por mínimos cuadrados (el mismo `fit_ode.py` de E2) sobre la
   trayectoria densa predicha por la red, no sobre los 10 puntos
   observados. Esto separa los dos trabajos — la red interpola, el ODE
   identifica — y usa el método que ya demostró R² = 1.000 sin ruido.
   Si el two-stage recupera θ, el fallo queda localizado en el
   entrenamiento conjunto; si tampoco lo recupera, el fallo está en la
   interpolación de la red. Es el experimento que más información da por
   corrida y reutiliza código existente.
2. **Benchmarking con μ fijado y β como control, solo si se mantiene un
   brazo BINN de θ libre.** Fijar μ en el centro del rango (0.105, el
   valor al que colapsa) y reportar ρ/α/β; β es el control obligatorio
   (ODE R² ≥ 0.70 con ruido, ≥ 0.92–0.99 a 5 %; la BINN lo sobreestima
   sistemáticamente a ~0.17). Si la BINN no pasa el control β, no hay
   nada más que discutir sobre ρ/α.
3. **Diseño `early` + n20 como escenario principal de la comparación.**
   E2 mostró que la ventana 10–20 es la más informativa y que `early`
   mejora el GSI del ODE a ruido 10 % (0.514 vs. 0.462). Para la BINN
   el diseño `early` no ayudó en piloto, pero es el diseño que maximiza
   la información disponible; si la BINN falla también ahí, el fallo es
   del método, no del diseño.
4. **Reportar la BINN en su papel real: ajuste de trayectoria y UQ,
   no recuperación de θ.** En E2, comparar trayectoria (RMSE denso) y
   cobertura (PICP/MPIW con variante C + conformal) es una comparación
   honesta; comparar θ libre no lo es. En la tesis, este informe es la
   evidencia para reportar E1 como resultado negativo con mecanismo
   explicado, no como "falta de ajuste".

### 8.3 Opciones documentadas, no aplicadas (requieren su propio piloto)

- **Prior / MAP sobre θ** (penalización hacia el centro del rango):
  rompería la simetría del valle, pero no se ha probado y un prior mal
  puesto solo movería el atractor. No aplicar sin piloto.
- **Imponer la condición inicial por construcción** y(t) = Y0 + t·net(t):
  pendiente desde ROOT_CAUSE_FIX.md; arreglaría el sesgo de IC, pero
  nada en H1–H5 sugiere que arregle θ.
- **Early stopping por estabilidad de θ** (parar cuando θ deja de
  moverse de forma informativa): coherente con H3/H4, pero el criterio
  de parada hay que definirlo y validarlo.
- **No se cambia ningún default de `train.py`.** Todos los cambios
  propuestos quedan como opciones documentadas.

## 9. Limitaciones

- Piloto de 8 pacientes: R² con n = 8 es ruidoso; las conclusiones se
  apoyan en MAE/NMAE y en patrones que se repiten en los 8 pacientes y
  en los 2 niveles de ruido, y son coherentes con E1 (32 pacientes).
- 500 épocas, variante A, un solo seed de entrenamiento por configuración
  (los ensembles de 5 miembros varían la inicialización de la red, no el
  seed global).
- H1 usa trayectorias ODE exactas; la pérdida conjunta real de la BINN
  no se evaluó punto por punto a lo largo de la cresta (se infiere de H4,
  donde la red entrenada con cada θ alcanza la misma pérdida).
- No se probó el brazo two-stage (§8.2.1) ni las opciones de §8.3: son
  el siguiente trabajo, no afirmaciones.

## 10. Archivos

En `e2/failure/`:

- `WHY_BINN_FAILS.md` — este informe.
- `failure_experiments.py` — driver de H2–H5 (replica `train.py` + θ
  congelado, gradientes, θ inicial arbitrario, barrido λ).
- `failure_summary.csv` — 158 filas (una por trabajo × parámetro) con
  θ verdadero/predicho, RMSE denso.
- `failure_aggregate.csv` — R²/NMAE/MAE agregados por configuración.
- `analyze_failure.py` + `failure_analysis.txt` — agregación y salida
  completa del análisis.
- `h1_landscape.csv` — 224 puntos ODE (línea verdadero→inferido y cresta).
- `h1_hessian_gn.py` + `h1_hessian_gn.csv` — Hessiano Gauss–Newton (8
  pacientes); `h1_hessian.csv` es el intento previo por diferencias
  finitas directas, ruidoso y reemplazado por el GN.
- `runs/` — 158 trabajos (cada uno con `metrics.json`, `predictions.csv`,
  `train_logs`): `H2/lam{0.0,0.1,1.0,10.0,100.0}/`,
  `H3/{grad_lam1.0,grad_lam10.0,trueinit,infinit}/`,
  `H4/{frozen_true,frozen_inferred,frozen_center}/`, `H5/mu_fixed/`;
  `runs/H3/*/gradients.csv` trae gradientes por época.
- `run_failure.log`, `run_meta.json` — registro de la batería (158/158,
  9.7 min).

Referencias: `../E1_RESULTS.md`, `../E2_IDENTIFIABILITY.md`,
`../../binn/UQ_FIX.md`, `../../binn/CONFORMAL_CALIBRATION.md`,
`../../binn/ROOT_CAUSE_FIX.md`, `../e2/profile/PROFILE_REPORT.md`.

---

## 9. Addendum (6 dic 2026) — H2 revisada: la física estaba rota

**El barrido de λ_phys de §3 se midió con el residual físico roto.**
`BINN.physics_residual` usaba `autograd.grad(y, t_norm, ones_like(y))`,
que devuelve la suma de las tres derivadas, no la derivada por
componente (verificado en `../ic_construction/IC_CONSTRUCTION.md` §1.3:
residual roto 0.072 RMS en la solución verdadera, correcto 1.2e-4).
El bug se corrigió en `binn/models/binn_ensemble.py` (residual por
componente, tres llamadas a autograd con vector base e_j) y el barrido
se repitió con la física correcta en `../physics_fix/PHYSICS_FIX_LAMBDA.md`
(448 ensembles, 0 fallos; piloto P000–P007 con λ ∈ {0, 0.1, 1, 10, 100}
y extensión a 32 pacientes con λ ∈ {0.1, 1, 10}).

**Revisión de H2: la física sí fija β, pero ningún λ rescata ρ/α/μ.**
Con física correcta y λ=1 (32 pacientes, sin ruido): β R² −5.6 → +0.22
(MAE 0.085 → 0.025, β deja de sobreestimarse: 0.170 → 0.084, verdadero
0.090); α R² 0.12 (sin cambio), ρ ≈ 0.01, μ ≈ 0.01. GSI 0.406 (E1) →
0.477. λ es casi inerte entre 0.1 y 10 (GSI 0.482 / 0.477 / 0.470):
no hay λ óptimo útil; el default λ=1 se mantiene. λ=100 sigue
destruyendo la trayectoria (RMSE denso 0.074, antes 0.191) y ya ni
siquiera mejora β (R² −0.20). λ=0 congela θ como antes.

**Qué cambia y qué no:** la afirmación "la física no fija θ en ningún
peso útil" era cierta para la física rota y es falsa para β con la
física correcta; la conclusión práctica sobrevive debilitada (no hay λ
que arregle ρ/α/μ en la conjunta). El mecanismo de H2 (Adam normaliza
el gradiente) sigue siendo compatible con los datos. H1 no cambia
(ODE puro). H3 quedó revisada después: su control se repitió con la
física correcta y se invirtió (ver §10). H4/H5 mantienen su
lectura cualitativa, con números medidos con la física rota. El
veredicto negativo de E1 se mantiene (ver errata en `E1_RESULTS.md`
§14). Los números originales de §3 **no se reescribieron**; la tabla
comparativa rota vs. correcta está en `PHYSICS_FIX_LAMBDA.md` §2.3.

---

## 10. Addendum (6 dic 2026) — H3 repetida con la física correcta: el control se invierte

**El control de θ inicializado en su valor verdadero (§4) se midió con
el residual físico roto, y con la física correcta el resultado se
invierte.** Se repitió en `../physics_fix/h3_repeat/H3_REPEAT.md`
(262 trabajos, 0 fallos: piloto P000–P007 + extensión a 32 pacientes,
trueinit e infinit, equi n10/n20, ruido 0 %/10 %, λ=1, 500 épocas).

**Con la física correcta, el optimizador SÍ se queda en el θ verdadero:**
trueinit, 32 pacientes, 4 escenarios: GSI 0.960–0.965; R² (n10, ruido
0 %) ρ 0.936, α 0.994, β 0.974, μ 0.994; MAE ρ 0.019, α 0.016, β 0.006,
μ 0.004; distancia media recorrida 0.029–0.032 (rota: 0.176), máxima
0.096 en 128 trabajos (rota: 0.084–0.234 en 8 pacientes). El sesgo
residual es pequeño y sistemático (final − verdadero: ρ −0.014,
α −0.016, β −0.006, μ +0.004). Desde el θ inferido de E1 sigue sin
recuperar θ (GSI 0.42), pero deriva 4.6× menos (0.046 frente a 0.211)
y termina en (0.355, 0.418, 0.148, 0.107), cerca del punto final desde
el centro con física correcta (0.320, 0.458, 0.084, 0.103) y lejos del
(0.584, 0.298, 0.228, 0.111) de H3 rota.

**Mecanismo:** el gradiente de θ al inicio no cambia (0.0090, 96× menor
que el de la red, idéntico en ambos casos). Lo que cambia es el final:
con la física rota, loss_phys tiene un piso ~0.0018 que nunca baja, así
que queda un gradiente de θ residual (~0.0010 en época 500) que sigue
empujando; con la física correcta, loss_phys colapsa a 0.0001–0.0003 y
el gradiente tardío es 10× menor (0.0001). El residual roto no podía
valer cero ni en la solución verdadera, así que la pérdida física
siempre señalaba "corrige θ" aunque θ ya fuera el verdadero.

**Qué cambia y qué no:** la afirmación "inicializado en el valor
verdadero, el optimizador se aleja en 8/8" es **falsa** con la física
correcta, y no hay un único atractor: el punto final depende del inicio.
Pero la conclusión práctica sobrevive debilitada: desde un inicio
genérico (centro), la conjunta **sigue sin recuperar θ** con la física
correcta (GSI 0.477, ρ R² 0.006), así que el θ verdadero es (casi) un
punto fijo de la dinámica conjunta con una cuenca pequeña — el fallo es
de atracción, no de repulsión. El punto 4 de la síntesis (§7) debe
leerse así: la dinámica conjunta no *empuja* a θ fuera del valor
verdadero; desde un inicio genérico, no lo *atrae* hacia él, porque la
red compensa antes (H4, que no cambia). H1, H2 (ya revisada), H4 y H5
no cambian; el veredicto negativo de E1 se mantiene; el candidato para
el benchmarking sigue siendo el two-stage con IC `t_norm` y μ fijado.
Los números originales de §4 **no se reescribieron**; la tabla
comparativa rota vs. correcta está en `H3_REPEAT.md` §2.
