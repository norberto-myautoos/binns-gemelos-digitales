# E3 — Gemelo digital contrafactual

Fecha: 7 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Cierra el último experimento del Maestro (E3). Sigue a
`../e2/benchmark/BENCHMARK.md`, `../e2/ic_construction/IC_CONSTRUCTION.md`
y `../E2_IDENTIFIABILITY.md`. Sin datos reales. Sin afirmaciones clínicas.
Herramienta in silico: los "tratamientos" son valores de u(t) en un ODE
sintético, no decisiones sobre pacientes.

## 0. Resumen ejecutivo

**El gemelo con θ inferido predice el contrafactual tan bien como
reproduce la historia observada — pero lo que predice bien es el efecto
sobre R, no sobre T, porque en esta cohorte sintética el tumor se
elimina solo y el efecto verdadero sobre T es casi cero.**

- **Efecto verdadero (θ verdadero, 32 pacientes):** ΔT_final mediana
  0.0002, máximo 0.0099; solo 1/32 pacientes supera 0.005. ΔT_max ≈ 0
  para todas las intervenciones que empiezan en t=10. El efecto real y
  medible es sobre R: ΔR_final mediana 0.0153, media 0.021, máximo
  0.105. El tumor alcanza su máximo en t ≈ 3.7 (mediana) y en 31/32
  pacientes ya está en ~0 al final sin tratamiento (T_final mediana
  0.0009). La cohorte de E1 es un régimen de "eliminación espontánea".
- **Q1 — ¿predice el efecto contrafactual?** Sí, el de R; no se puede
  resolver el de T. El gemelo candidato B (two-stage-IC, μ fijado)
  predice la trayectoria contrafactual con RMSE denso 0.0092 sin ruido
  y 0.0262 a ruido 10 %, prácticamente igual que su reproducción de la
  historia observada (0.0093 / 0.0274): la intervención no añade error
  más allá del error de θ. ΔR_final se predice con error relativo
  mediano 2.7 % sin ruido y 8.3 % a ruido 10 % (correlación
  predicho–verdadero 0.995). ΔT se predice con |error| ~0.0001–0.0002,
  pero el efecto verdadero es del mismo orden (mediana 0.0002): está
  por debajo de la resolución del gemelo y del ODE directo.
- **Q2 — ¿qué parámetro limita el contrafactual?** ρ/α/μ, no β.
  Ablación (RMSE denso, media 4 escenarios × 4 intervenciones):
  con solo el error de β (θ verdadero salvo β inferido) el error es
  4–6× menor que con θ inferido completo (B: 0.0031 vs 0.0177;
  A: 0.0009 vs 0.0128); con solo el error de ρ/α/μ el error es
  prácticamente el completo (B: 0.0184; A: 0.0130). β solo basta.
  **Pero en R ocurre lo contrario:** la trayectoria de R y ΔR se
  predicen MEJOR con el θ compensatorio completo que con solo el
  error de β (B, rmse_R 0.0014 vs 0.0035; error relativo en ΔR sin
  ruido 2.7 % vs 7.7 %). Mecanismo medido: β tiene sesgo +0.0008 y
  T se subestima −0.0042 en [0,10], así que el producto β·T
  (producción de R) tiene error medio −0.00014, casi cero. La
  compensación que estropea la recuperación de parámetros (H4)
  protege parcialmente la predicción contrafactual de R.
- **Q3 — ¿con ruido 10 % sigue siendo defendible?** Sí, para R.
  A ruido 10 % el gemelo B empata al ODE directo en el contrafactual
  (RMSE denso 0.0262 vs 0.0257; |err ΔR| 0.0019 en ambos; error
  relativo en ΔR 8.3 % vs 8.5 %). Sin ruido el ODE es exacto (0.0000)
  y B queda en 0.0092: el mismo cruce por régimen que en E2. La
  conjunta D (0.124) y la E1 histórica E (0.151) son ~5× peores y no
  dependen del ruido: su error es sesgo de θ, no ruido.
- **Q4 — ¿qué intervención es más sensible al error de θ?** La
  temprana, no la dosis alta. El RMSE denso es casi idéntico en las
  4 intervenciones no nulas (B: 0.0172–0.0180): el error lo fija θ,
  no la intervención. |err ΔR| es menor en el pulso (0.0007) y mayor
  en u=1 desde t=0 (0.0015); u=0.5 y u=1.0 desde t=10 son casi
  iguales (0.0013 vs 0.0015). Solo la intervención temprana tiene
  ΔT_max no degenerado (mediana 0.0008, máximo 0.0172), porque actúa
  durante el pico tumoral (t < 10), donde ρ/α mandan.

**Veredicto de E3: el gemelo digital predice contrafactuales con θ
inferido en el régimen en que el efecto existe (R) y con la precisión
del ODE directo cuando hay ruido; el efecto sobre T no es evaluable en
esta cohorte porque el tumor se elimina solo sin tratamiento.** Para un
contrafactual sobre T con sentido, haría falta una cohorte donde el
tumor persista (ρ alto / α bajo), que no es la de E1. Eso es una
limitación del diseño sintético, no del método.

## 1. Diseño y decisiones

### 1.1 Historia observada y métodos (reutilización, no re-entrenamiento)

- Historia observada: u(t)=0, como en E1/E2. Escenarios de inferencia:
  equi n10/n20 × ruido 0 %/10 % (los 4 donde el benchmarking midió al
  candidato B). Los θ inferidos se **reutilizaron** de
  `e2/benchmark/benchmark_per_patient.csv` (cobertura verificada:
  4 escenarios × 5 métodos × 32 pacientes = 640 θ; 0 re-entrenamientos).
- Métodos (etiquetas cortas E3): **B** two-stage-IC `t_norm` μ fijado
  (candidato principal), **A** ODE directo (referencia), **C**
  two-stage-IC libre, **D** conjunta física corregida λ=1, **E**
  conjunta E1 histórica (física rota, piso histórico).

### 1.2 Intervenciones u(t) — forma exacta

| Intervención | u(t) |
|---|---|
| u0 (control) | 0 siempre |
| u05_t10 | 0.5 si t ≥ 10, 0 antes |
| u10_t10 | 1.0 si t ≥ 10, 0 antes |
| pulse_t10_20 | 1.0 si 10 ≤ t < 20, 0 en el resto |
| u10_t00 | 1.0 siempre (temprana) |

- **Decisión documentada — u10_t00 añadida:** la tarea pedía escalón
  desde t=10 y un pulso. Al medir el efecto verdadero antes de la
  corrida completa (`check_true_effect.py`), T_max ocurre en t ≈ 3.7
  (mediana; 31/32 pacientes antes de t=10), así que ΔT_max es
  degenerado (≈ 0) para toda intervención que empiece en t=10. Se
  añadió u=1 desde t=0 como brazo temprano, que es además lo que
  pide la pregunta 4 ("temprana vs tardía"). No se cambió nada del
  Maestro: u(t) ∈ [0,1] y kdrug=0.5 en todos los casos.
- **Decisión documentada — el efecto que se evalúa es ΔR:** el efecto
  verdadero sobre T es ~0 en esta cohorte (ver §3.1). El fármaco actúa
  directamente sobre R (dR/dt = β·T − kdeg·R − kdrug·u·R), así que
  ΔR_final = R(u=0) − R(u) es el efecto primario medible, y ΔT el
  secundario. Se reportan los dos, con la advertencia de escala.

### 1.3 Variantes de θ (ablación) y métricas

Por (paciente, escenario, método), 3 variantes (el θ verdadero es la
referencia, no una variante más):

- **inferred:** θ inferido completo (en B, μ = 0.105 fijo).
- **beta_only:** θ verdadero salvo β inferido.
- **rest_only:** θ verdadero salvo ρ/α/μ inferidos (en B, μ = 0.105).

Simulación: `solve_ivp` RK45, rtol=1e-9, atol=1e-12, malla densa de
301 puntos en [0,30] (misma que el dataset), parámetros fijos y
Y0 = [0.1, 0.2, 0.0] del Maestro. Contrafactual verdadero: mismo u,
θ verdadero.

Métricas por fila (paciente, escenario, método, variante, intervención):
RMSE denso por variable (T/E/R) vs contrafactual verdadero; error en
T_final, T_max y R_final; y error en el efecto del tratamiento
ΔT_final, ΔT_max, ΔR_final, donde el efecto predicho se calcula con la
propia base u=0 de la variante (así los errores de base se cancelan
parcialmente, como debe hacer un gemelo: compara sus dos simulaciones).

## 2. Ejecución

Driver: `e3_counterfactual.py` (20 chunks reanudables de
(escenario, método); 32 pacientes × 3 variantes × 5 intervenciones
= 480 filas por chunk).

- **Verificación previa** (`verify_ode_e3.py`, antes de la corrida):
  u=0 + θ verdadero reproduce `trajectories_clean.csv` con
  max|diff| ≤ 1.8e-08 (P000/P015/P031). El RHS numpy con u(t) es el
  mismo ODE del Maestro.
- **Corrida completa: 9 600 filas en 189.8 s, 0 fallos.**
  5 métodos × 4 escenarios × 32 pacientes × 3 variantes ×
  5 intervenciones. Sanidad: en las 1 920 filas u0,
  err_ΔT = err_ΔR = 0 exacto por construcción (control).
- Análisis: `analyze_e3.py` (agregados + Wilcoxon pareado con Holm,
  como en el benchmarking).

## 3. Resultados

### 3.1 El efecto verdadero: sobre T casi no hay nada que predecir

| Intervención | ΔT_final media / mediana / máx | ΔT_max media / mediana / máx | ΔR_final media / mediana / máx |
|---|---|---|---|
| u05_t10 | 0.0009 / 0.0002 / 0.0098 | 0.0000 / 0.0000 / 0.0009 | 0.0207 / 0.0151 / 0.1025 |
| u10_t10 | 0.0009 / 0.0002 / 0.0099 | 0.0000 / 0.0000 / 0.0015 | 0.0215 / 0.0153 / 0.1054 |
| pulse_t10_20 | 0.0007 / 0.0002 / 0.0049 | 0.0000 / 0.0000 / 0.0015 | 0.0179 / 0.0137 / 0.0927 |
| u10_t00 | 0.0007 / 0.0002 / 0.0091 | 0.0023 / 0.0008 / 0.0172 | 0.0214 / 0.0153 / 0.1046 |

- T_final sin tratamiento: mediana 0.0009 (máx 0.074, solo 1/32 > 0.05).
  T_max: mediana 0.142, en t ≈ 3.7; 31/32 pacientes lo alcanzan antes
  de t=10. R_final sin tratamiento: mediana 0.0154; con u=1 desde
  t=10 cae a mediana 0.0001. El fármaco elimina la resistencia, pero
  el tumor ya está eliminado: el efecto sobre T es de segundo orden.
- El paciente con mayor ΔT_final es P019 (0.0099 con u10_t10); solo
  1/32 supera 0.005. La correlación predicho–verdadero de ΔT en B es
  0.988, pero está sostenida por esos pocos pacientes: la media
  predicha (0.00088) casi iguala a la verdadera (0.00082) porque el
  gemelo acierta en que el efecto es ~0.

### 3.2 Q1 — Trayectoria contrafactual y efecto (variante inferred)

RMSE denso de la trayectoria contrafactual, media sobre intervenciones
no nulas (u0 entre paréntesis: reproducción de la historia observada):

| Método | Ruido 0 % | Ruido 10 % |
|---|---|---|
| A) ODE directo | 0.0000 (0.0000) | 0.0257 (0.0266) |
| B) Two-stage-IC μ fij. | 0.0092 (0.0093) | 0.0262 (0.0274) |
| C) Two-stage-IC libre | 0.0068 (0.0071) | 0.0265 (0.0277) |
| D) Conjunta λ=1 | 0.1241 (0.1357) | 0.1235 (0.1350) |
| E) E1 histórica | 0.1502 (0.1703) | 0.1512 (0.1722) |

La intervención no añade error: el RMSE contrafactual es el mismo que
el de la historia observada en todos los métodos. El gemelo extrapola
al contrafactual tan bien (o tan mal) como reproduce lo observado.

Error en el efecto, variante inferred (media sobre intervenciones no nulas):

| Método | Ruido | \|err ΔR_final\| | err rel. ΔR mediana* | \|err ΔT_final\| |
|---|---|---|---|---|
| A | 0 % | 0.0000 | 0.0 % | 0.0000 |
| A | 10 % | 0.0019 | 8.5 % | 0.0001 |
| B | 0 % | 0.0006 | 2.7 % | 0.0001 |
| B | 10 % | 0.0019 | 8.3 % | 0.0002 |
| C | 0 % | 0.0005 | 2.8 % | 0.0001 |
| C | 10 % | 0.0020 | 8.8 % | 0.0002 |
| D | 0 % / 10 % | 0.0112 | 31.1 % / 31.5 % | 0.0007 / 0.0006 |
| E | 0 % / 10 % | 0.0343 / 0.0344 | 187 % / 184 % | 0.0013 |

\* Error relativo mediano solo donde |ΔR_true| > 0.005 (200 filas por
celda). E supera el 100 %: su ΔR predicho medio es 0.0156 frente a
0.0204 verdadero, y en muchos pacientes erra el efecto por completo.

Correlación predicho–verdadero (variante inferred, 4 escenarios):
ΔR: B 0.995, A 0.996, D 0.910. ΔT: B 0.988, A 0.994, D 0.913.

### 3.3 Q2 — Ablación por parámetro: ρ/α/μ limitan; β solo basta; R se compensa

RMSE denso, media sobre 4 escenarios × 4 intervenciones no nulas:

| Método | beta_only | inferred | rest_only |
|---|---|---|---|
| A) ODE directo | 0.0009 | 0.0128 | 0.0130 |
| B) Two-stage-IC μ fij. | 0.0031 | 0.0177 | 0.0184 |
| C) Two-stage-IC libre | 0.0021 | 0.0167 | 0.0170 |
| D) Conjunta λ=1 | 0.0082 | 0.1238 | 0.1232 |
| E) E1 histórica | 0.0240 | 0.1507 | 0.1434 |

Por ruido (B): beta_only 0.0027 (0 %) / 0.0035 (10 %);
inferred 0.0092 / 0.0262; rest_only 0.0095 / 0.0272. El patrón no
cambia con el ruido: **el error contrafactual de trayectoria lo
dominan ρ/α/μ en todos los métodos y ruidos**. Con β como único
error, la trayectoria contrafactual es casi exacta incluso a ruido
10 % (B: 0.0035; A: 0.0018).

**La excepción es R.** RMSE de R y error relativo en ΔR, B sin ruido:

| Variante | rmse_R | err rel. ΔR mediana |
|---|---|---|
| beta_only | 0.0035 | 7.7 % |
| inferred | 0.0014 | 2.7 % |
| rest_only | 0.0036 | 8.3 % |

Lo mismo en C (rmse_R 0.0027 / 0.0013 / 0.0028) y en A a ruido 10 %
(0.0024 / 0.0022 / 0.0028). El θ inferido completo predice R mejor
que el θ con solo el error de β. Mecanismo medido (B, ruido 0 %,
n10): sesgo medio de β +0.0008, de ρ −0.050, de α −0.079; T en
[0,10] se subestima −0.0042 de media; el producto β·T (producción
de R) tiene error medio **−0.00014**, casi cero. La subestimación
de ρ/α baja T justo lo necesario para compensar el sesgo de β en la
producción de R. Es la misma compensación de H4 (WHY_BINN_FAILS):
estropea la recuperación de parámetros, pero protege la predicción
contrafactual de R. En D/E el patrón de trayectoria es el mismo
(rest domina), pero su sesgo de θ es tan grande que ni la
compensación salva ΔR (31 % / 187 %).

### 3.4 Q3 — Ruido 10 %: el contrafactual sigue siendo defendible (para R)

Ver tabla §3.2: a ruido 10 %, B empata a A en RMSE denso (0.0262 vs
0.0257), en |err ΔR| (0.0019 en ambos) y en error relativo en ΔR
(8.3 % vs 8.5 %). Sin ruido, A es exacto y B queda en 0.0092 / 2.7 %.
Es el mismo cruce por régimen de E2: sin ruido el ODE gana por
construcción; con ruido, la red suaviza y empata. D y E no se mueven
con el ruido (0.124 / 0.151 en ambos): su error es sesgo, no varianza.

### 3.5 Q4 — Sensibilidad por intervención (variante inferred)

| Método | pulse | u05_t10 | u10_t10 | u10_t00 |
|---|---|---|---|---|
| RMSE denso, B | 0.0178 | 0.0180 | 0.0178 | 0.0172 |
| RMSE denso, A | 0.0129 | 0.0130 | 0.0129 | 0.0124 |
| \|err ΔR\|, B | 0.0007 | 0.0013 | 0.0015 | 0.0015 |
| \|err ΔR\|, A | 0.0007 | 0.0010 | 0.0011 | 0.0011 |
| \|err ΔT\|, B | 0.0001 | 0.0001 | 0.0001 | 0.0001 |

El RMSE denso no distingue intervenciones: el error lo fija θ.
|err ΔR| escala con el tamaño del efecto (pulso < u05 < u10) y es
mayor en la temprana (u10_t00, 0.0015 en B): actúa durante el pico
tumoral, donde ρ/α mandan y donde el error de θ más pesa. La dosis
(0.5 vs 1.0 desde t=10) apenas cambia la sensibilidad; el momento
(t=0 vs t=10) sí. Solo u10_t00 tiene ΔT_max no degenerado.

### 3.6 Estadística

Wilcoxon pareado por (paciente, escenario, intervención),
variante inferred, intervenciones no nulas (n=512 por par),
corrección de Holm sobre 12 comparaciones:

| Par | Métrica | Δ mediana | p | Holm |
|---|---|---|---|---|
| B vs A | \|err ΔR\| | +0.0002 | 3.4e-14 | 1.3e-13 |
| B vs A | rmse_dense | +0.0034 | 2.1e-23 | 1.1e-22 |
| B vs A | \|err ΔT\| | +0.0000 | 1.6e-26 | 9.8e-26 |
| B vs C | \|err ΔR\| | −0.0000 | 0.016 | 0.031 |
| B vs C | rmse_dense | −0.0000 | 0.63 | 0.63 |
| B vs C | \|err ΔT\| | +0.0000 | 2.3e-09 | 6.9e-09 |
| B vs D | \|err ΔR\| | −0.0073 | 3.9e-81 | 3.1e-80 |
| B vs D | rmse_dense | −0.0572 | 7.1e-82 | 7.1e-81 |
| B vs E | \|err ΔR\| | −0.0310 | 1.4e-85 | 1.7e-84 |
| B vs E | rmse_dense | −0.1162 | 1.4e-85 | 1.7e-84 |

B es significativamente peor que A en las tres métricas, pero las
diferencias medianas son minúsculas (+0.0002 en |err ΔR|, +0.0034 en
RMSE) y están sostenidas por los escenarios sin ruido, donde A es
exacto por construcción. B vs C: sin diferencia en RMSE denso
(p=0.63); B ligeramente mejor en |err ΔR| (Holm 0.031). B es
abrumadoramente mejor que D y E. Shapiro-Wilk sobre |err ΔR|:
no normal (B: W=0.626, p=7e-32; A: W=0.640, p=2e-31); por eso
Wilcoxon, no t.

## 4. Veredicto y lectura

1. **El gemelo predice el efecto contrafactual, no solo la
   trayectoria observada — en R.** La intervención no añade error
   más allá del error de θ (§3.2): el contrafactual se predice tan
   bien como la historia. ΔR con error relativo mediano 2.7 % sin
   ruido y 8.3 % a ruido 10 % es un resultado defendible para un
   gemelo con datos escasos y ruidosos.
2. **El contrafactual lo limitan ρ/α/μ, no β.** La ablación es
   inequívoca en los 5 métodos: con solo el error de β, la
   trayectoria contrafactual es casi exacta; con solo el error de
   ρ/α/μ, es casi el error completo. Es la misma conclusión de E2
   trasladada al contrafactual: β se recupera, el resto no, y el
   resto es lo que mueve la trayectoria.
3. **Pero la compensación protege R.** El resultado más fino de E3:
   el θ inferido completo predice R y ΔR mejor que el θ con solo
   el error de β, porque los errores de ρ/α y β se cancelan en el
   producto β·T. La compensación (H4) es mala para inferencia y
   buena para predicción contrafactual de R. El artículo debe
   contar las dos caras, no solo la mala.
4. **Con ruido 10 % el contrafactual es defendible; sin ruido, el
   ODE gana.** El cruce por régimen de E2 se repite en E3: B empata
   a A a ruido 10 % en las tres métricas de efecto y trayectoria.
5. **El efecto sobre T no es evaluable en esta cohorte.** No es un
   fallo del gemelo: el efecto verdadero es ~0 porque el tumor se
   elimina solo. Un E3 sobre T con sentido exigiría una cohorte
   donde el tumor persista (ρ alto / α bajo, o intervención antes
   del pico). Con los datos de E1, el contrafactual que se puede
   defender es el de R.
6. **La conjunta no sirve para contrafactuales.** D: error relativo
   en ΔR 31 %; E: 187 %. Su θ no se mueve con los datos y su
   trayectoria contrafactual hereda el sesgo.

## 5. Limitaciones

- Un solo seed de entrenamiento por configuración (como en E1/E2);
  los θ inferidos son los del benchmarking, no se re-entrenó nada.
- La cohorte es de "eliminación espontánea": T_final mediana 0.0009
  sin tratamiento. El contrafactual sobre T es casi vacuo por diseño
  del dataset, no por el método. No se generó una cohorte nueva para
  E3 (habría cambiado el diseño del Maestro).
- u(t) es un escalón perfecto desde t=10 (o t=0): sin rampa, sin
  farmacocinética, sin toxicidad. Es la intervención del Maestro,
  no un modelo de fármaco real.
- ΔT_max es degenerado para intervenciones desde t=10 (T_max ocurre
  antes); solo u10_t00 lo rescata parcialmente.
- La ablación cambia un parámetro cada vez manteniendo los demás en
  su valor verdadero: mide el error marginal de cada bloque, no
  interacciones entre bloques de error (salvo la compensación en R,
  que se midió directamente en §3.3).
- No se corrió E3 con la variante C de UQ ni con intervalos: E3
  evalúa el θ puntual del gemelo, no su incertidumbre. PICP/MPIW
  siguen siendo los de E1 (no 0.95).
- No se usaron datos reales; ninguna afirmación clínica.

## 6. Archivos

En `e3/`:

- `E3_RESULTS.md` — este informe.
- `e3_counterfactual.py` — driver (20 chunks reanudables;
  reutiliza θ de `e2/benchmark/benchmark_per_patient.csv`).
- `verify_ode_e3.py` — verificación previa del RHS con u(t)
  (u=0 + θ verdadero reproduce `trajectories_clean.csv`, ≤1.8e-08).
- `check_true_effect.py` + `true_effect_check.csv` — efecto
  verdadero por paciente e intervención (motivó añadir u10_t00).
- `analyze_e3.py` — agregación y estadística (Wilcoxon + Holm).
- `e3_per_patient.csv` — 9 600 filas: 5 métodos × 4 escenarios ×
  32 pacientes × 3 variantes × 5 intervenciones.
- `e3_per_scenario.csv` — medias por (método, escenario, variante,
  intervención).
- `e3_ablation.csv` — inferred vs beta_only vs rest_only.
- `e3_true_effect.csv` — efecto verdadero por paciente e intervención.
- `e3_stats.json` — Wilcoxon pareado + Holm.
- `e3_analysis.txt` — salida completa del análisis.
- `chunks/` — 20 chunks (escenario × método), 480 filas cada uno.
- `run_full.log`, `run_meta.json` — registro (9 600 filas, 189.8 s,
  0 fallos).

Referencias: `docs/
documento-maestro-binns-gemelos-digitales-v1.0.md`,
`../E1_RESULTS.md`, `../E2_IDENTIFIABILITY.md`,
`../e2/benchmark/BENCHMARK.md`,
`../e2/ic_construction/IC_CONSTRUCTION.md`,
`../e2/twostage/TWO_STAGE.md`,
`../e2/failure/WHY_BINN_FAILS.md`,
`../e2/physics_fix/PHYSICS_FIX_LAMBDA.md`,
`../binn/models/binn_ensemble.py`, `../e2/ode_baseline/fit_ode.py`.
