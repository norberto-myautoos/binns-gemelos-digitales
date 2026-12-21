# Control H3 repetido con la física correcta

Fecha: 6 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Revisa `../failure/WHY_BINN_FAILS.md` §4 (H3), la última pieza de ese
informe que quedaba sin revisar tras la corrección del bug del residual
físico. Sin datos reales. No es E1 de nuevo ni E3.

## 0. Resumen ejecutivo

**H3 queda REVISADA: el control se invierte. Con la física correcta, el
optimizador SÍ se queda en el θ verdadero.**

- **θ inicializado en su valor verdadero, 32 pacientes, 4 escenarios:**
  GSI **0.960–0.965** (con la física rota: el piloto n=8 daba un θ
  final con ρ R² −1.04 y MAE 0.139). R² por parámetro (n10, ruido 0 %):
  ρ **0.936**, α **0.994**, β **0.974**, μ **0.994**. MAE: ρ 0.019,
  α 0.016, β 0.006, μ 0.004. Distancia media recorrida desde el inicio:
  **0.029–0.032** (rota: 0.176); máxima en 128 trabajos: **0.096**
  (rota: 0.084–0.234 en solo 8 pacientes y 1 escenario).
- **El optimizador ya no es empujado fuera del θ verdadero.** La deriva
  que se veía en H3 era un artefacto del residual roto: ese residual no
  podía valer cero ni en la solución verdadera (piso de loss_phys
  ~0.0018), así que quedaba un gradiente espurio permanente que
  arrastraba a θ. Con el residual correcto, loss_phys colapsa a
  0.0001–0.0003 y el gradiente de θ tardío es 10× menor (0.0001 frente
  a 0.0010): la señal se apaga donde debe, en la solución verdadera.
- **Pero la conclusión práctica sobrevive debilitada.** Desde un inicio
  genérico (centro), la BINN conjunta **sigue sin recuperar θ** con la
  física correcta (barrido λ, λ=1, 32 pacientes: GSI 0.477, ρ R² 0.006).
  El θ verdadero es ahora (casi) un punto fijo de la dinámica conjunta,
  pero su cuenca es pequeña: desde el centro la red compensa antes de
  que θ pueda moverse hacia la verdad (H4, que no cambia).
- **El "atractor común" también se revisa.** Con la física correcta no
  hay un único atractor: el punto final depende del inicio — desde el
  centro (0.320, 0.458, 0.084, 0.103), desde el θ inferido de E1
  (0.355, 0.418, 0.148, 0.107), desde el verdadero se queda en el
  verdadero. Lo que parecía un atractor (0.40, 0.41, 0.17, 0.105) era
  el extremo de una deriva impulsada por el residual roto.

## 1. Diseño

- Código: `binn/models/binn_ensemble.py` con `physics_residual`
  corregido (por componente, tres llamadas a autograd con vector base
  e_j; verificado en `../physics_fix/PHYSICS_FIX_LAMBDA.md` §1.3:
  residual 8.8e-06 RMS en la solución verdadera). `train.py` sin cambios.
- Driver: `h3_repeat.py` (reutiliza
  `../failure/failure_experiments.train_ensemble`, mismo bucle que
  `train.py`); agregación: `analyze_h3.py` (lee los `metrics.json`).
- Controles, BINN conjunta variante A, λ_phys=1, 500 épocas, 5 miembros:
  - **trueinit:** θ_init = θ verdadero de cada paciente.
  - **infinit:** θ_init = θ inferido en E1 (mismo escenario).
  - **grad:** 1 miembro, P000–P002, λ=1 y 10, gradientes por época
    (mismos epochs registrados que H3: 1, 2, 5, 10, 25, 50, 100, 200,
    350, 500).
- Escenarios equi n10/n20, ruido 0 %/10 %. Piloto P000–P007 (70 trabajos:
  32 trueinit + 32 infinit + 6 grad). Señal clara en el piloto, así que
  se extendieron trueinit e infinit a los 32 pacientes (192 trabajos).
  **Total: 262 trabajos, 262/262 correctos, 0 fallos** (piloto 11.1 min,
  extensión 30.8 min, 4 workers).
- Comparadores: H3 original (física rota, `failure_summary.csv` /
  `failure_aggregate.csv` / `runs/H3/`) y arranque desde el centro con
  física correcta (barrido λ, λ=1, `lambda_merged_per_scenario.csv`).

## 2. Resultados

### 2.1 Control trueinit con la física correcta — 32 pacientes

R² / MAE por parámetro y GSI por escenario:

| Escenario | ρ R² | α R² | β R² | μ R² | GSI | dist. media | dist. máx. |
|---|---|---|---|---|---|---|---|
| n10, 0 % | 0.936 | 0.994 | 0.974 | 0.994 | 0.965 | 0.029 | 0.074 |
| n10, 10 % | 0.940 | 0.991 | 0.968 | 0.993 | 0.963 | 0.030 | 0.096 |
| n20, 0 % | 0.925 | 0.995 | 0.965 | 0.993 | 0.962 | 0.030 | 0.075 |
| n20, 10 % | 0.917 | 0.994 | 0.967 | 0.991 | 0.960 | 0.032 | 0.086 |

MAE (n10, ruido 0 %): ρ 0.019, α 0.016, β 0.006, μ 0.004. RMSE denso
0.021 (0 %) / 0.052 (10 %), igual que el arranque desde el centro.
θ final medio (n10, 0 %): (0.317, 0.510, 0.085, 0.105); θ verdadero
medio: (0.331, 0.527, 0.090, 0.102).

**Comparación rota vs. correcta (n10, ruido 0 %; rota n=8, correcta n=32):**

| Parámetro | R² rota | R² correcta | MAE rota | MAE correcta | θ final medio rota | θ final medio correcta |
|---|---|---|---|---|---|---|
| ρ | −1.04 | **0.936** | 0.139 | **0.019** | 0.509 | 0.317 |
| α | 0.64 | **0.994** | 0.087 | **0.016** | 0.334 | 0.510 |
| β | −1.87 | **0.974** | 0.055 | **0.006** | 0.139 | 0.085 |
| μ | 0.99 | **0.994** | 0.006 | **0.004** | 0.120 | 0.105 |
| Distancia media | — | — | **0.176** | **0.029** | — | — |

El piloto (n=8) ya daba la señal (GSI 0.939, distancia 0.040); la
extensión a 32 pacientes la confirma y la mejora un poco (GSI 0.965,
distancia 0.029). No hay paciente en el que el optimizador se aleje:
la distancia máxima en 128 trabajos es 0.096, y el rango con la física
rota era 0.084–0.234 en solo 8 pacientes y 1 escenario.

**Sesgo sistemático pequeño, pero real:** el desplazamiento medio
(final − verdadero, n10 0 %) es ρ −0.014, α −0.016, β −0.006, μ +0.004,
casi idéntico en los 4 escenarios (ρ −0.012…−0.017, α −0.014…−0.019).
El optimizador deriva un poco hacia ρ/α/β menores y μ mayor, pero se
queda a una distancia 6× menor que antes. Es un sesgo, no una huida.

### 2.2 Control infinit con la física correcta — 32 pacientes

| Escenario | ρ R² | α R² | β R² | μ R² | GSI | dist. media | θ final medio |
|---|---|---|---|---|---|---|---|
| n10, 0 % | −0.143 | 0.055 | −1.518 | 0.022 | 0.425 | 0.046 | (0.355, 0.418, 0.148, 0.107) |
| n10, 10 % | −0.129 | 0.043 | −1.454 | 0.030 | 0.424 | 0.046 | (0.358, 0.414, 0.147, 0.107) |
| n20, 0 % | −0.159 | 0.065 | −1.433 | 0.019 | 0.426 | 0.046 | (0.352, 0.421, 0.147, 0.108) |
| n20, 10 % | −0.172 | 0.058 | −1.413 | 0.016 | 0.425 | 0.048 | (0.352, 0.420, 0.146, 0.108) |

Desde el θ inferido de E1, el optimizador **sigue sin recuperar θ**
(GSI 0.42, β R² −1.5), pero deriva 4.6× menos que con la física rota
(distancia 0.046 frente a 0.211; ρ MAE 0.106 frente a 0.207, β MAE 0.060
frente a 0.121). El punto final ya no es el (0.584, 0.298, 0.228,
0.111) de H3 rota, sino (0.355, 0.418, 0.148, 0.107): se acerca al
punto final desde el centro con física correcta (0.320, 0.458, 0.084,
0.103), pero no coincide con él — sobre todo en β (0.148 frente a
0.084). **No hay un único atractor:** el final depende del inicio.

### 2.3 Gradientes: lo que cambia y lo que no

Normas de gradiente, mediana P000–P002, 1 miembro (rota vs. correcta):

| Época | ‖grad θ‖ crudo rota | ‖grad θ‖ crudo correcta | ‖grad red‖ rota | ‖grad red‖ correcta | loss_phys rota | loss_phys correcta |
|---|---|---|---|---|---|---|
| 1 | 0.0090 | 0.0090 | 0.864 | 0.864 | 0.0135 | 0.0136 |
| 10 | 0.0084 | 0.0080 | 0.420 | 0.421 | 0.0129 | 0.0125 |
| 50 | 0.0008 | 0.0003 | 0.037 | 0.037 | 0.0009 | 0.0003 |
| 100 | 0.0007 | 0.0001 | 0.018 | 0.018 | 0.0008 | 0.0001 |
| 500 | 0.0010 | 0.0001 | 0.002 | 0.002 | 0.0018 | 0.0003 |

Con λ=10 el patrón es el mismo (gradiente inicial de θ 0.090 en ambos
casos; loss_phys final 0.0008 rota frente a 0.0001 correcta).

**Lectura:** el hecho de H3 que no cambia es que el gradiente de θ es
pequeño al inicio (96× menor que el de la red, idéntico en ambos
casos). Lo que cambia es el final: con la física rota, loss_phys tiene
un piso ~0.0018 que nunca baja, así que queda un gradiente de θ
residual (~0.0010 en época 500) que sigue empujando; con la física
correcta, loss_phys colapsa a 0.0001–0.0003 y el gradiente de θ tardío
es 10× menor (0.0001). El mecanismo del alejamiento en H3 era ese
gradiente espurio permanente: el residual roto no podía valer cero ni
en la solución verdadera, así que la pérdida física siempre señalaba
"corrige θ" aunque θ ya fuera el verdadero.

## 3. Revisión de H3

**Veredicto: REVISADA (el control se invierte; la conclusión práctica
sobrevive debilitada).**

| Afirmación de H3 (física rota) | Con física correcta |
|---|---|
| "Inicializado en θ verdadero, el optimizador se aleja en 8/8" | **Falsa.** En 32/32 pacientes × 4 escenarios se queda (dist. media 0.029, máx. 0.096; R² 0.92–0.99). |
| "ρ final medio 0.509, MAE ρ 0.139 (peor que desde el centro)" | **Falsa.** ρ final medio 0.317, MAE 0.019 (mejor que desde el centro: MAE 0.098). |
| "El atractor (0.40, 0.41, 0.17, 0.105) no es un mínimo convergido, es un transitorio de una deriva" | **Revisada.** No hay un único atractor: el final depende del inicio. La deriva que se veía era impulsada por el residual roto. |
| "El gradiente de θ es 96× menor que el de la red al inicio" | **Sigue cierta** (idéntico: 0.0090 vs. 0.864). |
| "El gradiente de θ colapsa hacia la época 50 porque la red ya satisface la ODE con θ equivocado" | **Revisada.** Con la física correcta el gradiente colapsa 10× más (0.0001) porque la física *sí* se satisface; con la rota quedaba un piso espurio. |
| "Inicializado en el θ inferido, deriva aún más lejos" | **Revisada.** Sigue sin recuperar θ, pero deriva 4.6× menos (0.046 vs. 0.211) y termina cerca del punto final desde el centro. |

**Qué cambia en la síntesis de WHY_BINN_FAILS.md §7:** el punto 4
("la dinámica conjunta red–θ tiene un atractor equivocado que no es el
θ verdadero") debe reescribirse: con la física correcta, el θ verdadero
es (casi) un punto fijo de la dinámica conjunta — el optimizador no es
empujado fuera de él — pero su cuenca es pequeña: desde un inicio
genérico la red compensa antes de que θ se mueva hacia la verdad, y el
punto final depende del inicio. El fallo de la BINN conjunta desde el
centro **sigue siendo real** (GSI 0.477, ρ R² 0.006 con física correcta)
y sigue explicándose por H4 (la red compensa θ equivocado) y por la
interpolación (two-stage/IC), no por el residual. H1, H2 (ya revisada),
H4 y H5 no cambian. El veredicto negativo de E1 se mantiene.

**Consecuencia práctica:** nada cambia en la recomendación — el
candidato para el benchmarking sigue siendo el two-stage con IC
`t_norm` y μ fijado (GSI 0.70), y la conjunta queda fuera de θ también
con la física correcta. Lo que cambia es el relato del mecanismo: la
BINN conjunta no falla porque su pérdida *empuje* a θ fuera del valor
verdadero; falla porque, desde un inicio genérico, su pérdida no
*atrae* a θ hacia el valor verdadero. Es un problema de cuenca, no de
repulsión.

## 4. Limitaciones

- Un solo seed de entrenamiento por configuración (ensembles de 5
  miembros), igual que E1/E2.
- El control trueinit usa el θ verdadero como inicio: es un diagnóstico
  de la dinámica, no un método (en la práctica no se conoce θ).
- R² con n=8 en el piloto original era ruidoso; aquí el piloto (n=8)
  y la extensión (n=32) coinciden en el veredicto, con números mejores
  en 32 (GSI 0.965 frente a 0.939).
- No se repitió H4 con la física correcta (su lectura cualitativa no
  depende del residual, y el barrido λ con física correcta ya muestra
  que desde el centro θ no se recupera).
- No se re-corrió E1 completo ni E3; no se usaron datos reales.

## 5. Archivos

En `e2/physics_fix/h3_repeat/`:

- `H3_REPEAT.md` — este informe.
- `h3_repeat.py` — driver (piloto + extensión; reutiliza
  `failure_experiments.train_ensemble`).
- `analyze_h3.py` — agregación desde los `metrics.json` (per-patient,
  per-scenario, distancia, gradientes, comparación rota vs. correcta).
- `h3_pilot_per_patient.csv` (256 filas), `h3_pilot_per_scenario.csv`,
  `h3_pilot_distance.csv`, `h3_pilot_gradients.csv`,
  `h3_grad_comparison.csv` — piloto P000–P007.
- `h3_full_per_patient.csv` (1 024 filas: 256 ensembles × 4 parámetros),
  `h3_full_per_scenario.csv`, `h3_full_distance.csv` — piloto +
  extensión, 32 pacientes.
- `h3_comparison.csv` — rota vs. correcta (n10, ruido 0 %; la parte
  rota es n=8, la correcta n=32).
- `runs/trueinit/<escenario>/<paciente>/`,
  `runs/infinit/<escenario>/<paciente>/`,
  `runs/grad_lam{1.0,10.0}/<paciente>/` — 262 trabajos con
  `metrics.json`, `predictions.csv`, `theta_inferred.csv` (y
  `gradients.csv` en las corridas grad).
- `run_pilot.log`, `run_full.log`, `run_pilot_meta.json`,
  `run_full_meta.json` — registros (piloto 70/70, 11.1 min; extensión
  192/192, 30.8 min; 0 fallos).

Addendum en `../failure/WHY_BINN_FAILS.md` §10. Referencias:
`../failure/WHY_BINN_FAILS.md` §4, `../physics_fix/PHYSICS_FIX_LAMBDA.md`,
`../../binn/models/binn_ensemble.py`.

