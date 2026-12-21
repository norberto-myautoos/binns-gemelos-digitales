# Corrección del residual físico y barrido de λ_phys con la física correcta

Fecha: 6 de diciembre de 2026. Maestro v1.0 congelado, sin cambios de diseño.
Sigue a `../ic_construction/IC_CONSTRUCTION.md` §1.3 (hallazgo del bug) y
revisa `../failure/WHY_BINN_FAILS.md` §3 (H2). Sin datos reales. No es E1
de nuevo ni E3.

## 0. Resumen ejecutivo

**El bug era real y la corrección cambia la lectura de H2, pero no
rescata ρ/α/μ en la BINN conjunta.**

- **Bug confirmado y corregido** en `binn/models/binn_ensemble.py`:
  `BINN.physics_residual` usaba `autograd.grad(y, t_norm, ones_like(y))`,
  que devuelve la **suma** de las tres derivadas, no la derivada por
  componente. Verificación: en la solución verdadera de P000 el residual
  roto vale 0.0724 RMS y el correcto 8.8e-06 (reproduce IC §1.3); la
  derivada por componente coincide con diferencias finitas (error máx.
  1.4e-05) y con el residual analítico de una función conocida (3.0e-08).
- **Con la física correcta, λ_phys SÍ mueve θ — pero solo rescata β.**
  En 32 pacientes, sin ruido: β R² pasa de −5.6 (física rota, λ=1) a
  **+0.19…+0.22** (λ=0.1–1); α se queda en 0.12, ρ en ≈0.00 y μ en
  ≈0.01–0.06. GSI sube de 0.406 (E1, física rota) a **0.477–0.482**.
- **No hay un λ óptimo útil en 0.1–10:** GSI 0.482 / 0.477 / 0.470
  (n10, ruido 0 %) y diferencias ≤0.012 en los 4 escenarios. λ=0.1 es
  el mejor en los 4 escenarios, pero por un margen dentro del ruido del
  piloto; **el default λ=1 se mantiene** (ver §5).
- **λ=100 sigue destruyendo la trayectoria** (RMSE denso 0.074–0.081
  frente a 0.022–0.026 con λ≤10), aunque menos que con la física rota
  (0.19). λ=0 congela θ en su inicio, como antes.
- **H2 queda REVISADA, no confirmada:** "la física no fija θ" era cierta
  para la física rota. Con la física correcta la física sí fija β y
  sube el GSI +0.07, pero **ningún λ rescata ρ/α/μ en la conjunta**.
  La conclusión práctica de H2 sobrevive debilitada: no hay λ que
  arregle θ en la BINN conjunta. El candidato para el benchmarking
  sigue siendo el two-stage con IC `t_norm` y μ fijado (GSI 0.70),
  muy por encima de la mejor conjunta con física corregida (0.48).

## 1. El bug y la corrección

### 1.1 Qué estaba mal

`BINN.physics_residual` (antes, `binn/models/binn_ensemble.py` líneas
118–132):

```python
t_norm = (t / T_MAX).reshape(-1, 1).requires_grad_(True)
y = self.forward(t_norm)
dy_dt_norm = torch.autograd.grad(
    y, t_norm, torch.ones_like(y), create_graph=True)[0]
dy_dt = dy_dt_norm / T_MAX
rhs = ode_rhs(y, self.theta, self.fixed, u=0.0)
return dy_dt - rhs, y
```

`y` tiene forma (N, 3) y `t_norm` (N, 1). `autograd.grad` con vector
`ones_like(y)` calcula la derivada direccional de la **suma** de las
tres salidas: `dy_dt_norm` es (N, 1) = Σ_j dy_j/dt. Al restar el RHS
(N, 3), el resultado es `[Σ_j dy_j/dt − rhs_j]` por componente
(difusión por broadcasting). El residual que minimizaba E1 no era el
residual ODE: en la solución verdadera no vale cero (0.072 RMS,
comparable a los RHS típicos T 0.012, E 0.068, R 0.010), así que la
pérdida física **penalizaba activamente la solución verdadera**,
sobre todo a través de R (β es el parámetro más sensible a R).

### 1.2 La corrección (cambio mínimo, mismo archivo y método)

```python
t_norm = (t / T_MAX).reshape(-1, 1).requires_grad_(True)
y = self.forward(t_norm)
grads = []
for j in range(3):
    e = torch.zeros_like(y)
    e[:, j] = 1.0
    grads.append(torch.autograd.grad(
        y, t_norm, e, create_graph=True, retain_graph=True)[0])
dy_dt = torch.cat(grads, dim=1) / T_MAX
rhs = ode_rhs(y, self.theta, self.fixed, u=0.0)
return dy_dt - rhs, y
```

Es la misma implementación que `physics_residual_correct` de
`../ic_construction/ic_model.py` (tres llamadas a autograd, una por
componente con vector base e_j), ahora en la clase `BINN` original.
El docstring del método documenta el bug y la corrección. No se tocó
`train.py` ni ningún default de entrenamiento: `train_member` llama a
`model.physics_residual` y recibe ahora el residual correcto. Coste:
la física pasa de 1 a 3 llamadas a autograd por paso (~3× el coste
de la pérdida física; el barrido piloto tardó 17.7 min frente a 9.7
min de H2 con la misma batería).

### 1.3 Verificación (antes de entrenar) — `verify_physics_fix.py`

| Prueba | Resultado | Umbral |
|---|---|---|
| A) Residual sobre función analítica `y=[sin 2tn, cos 3tn, tn²]` vs. dy/dt analítico − RHS | error máx. **3.0e-08** | < 1e-5 |
| B) Solución verdadera P000 (solve_ivp, θ verdadero): residual CORRECTO (FD por componente) | RMS **8.8e-06** (T/E/R: 1.0e-05 / 8.5e-06 / 7.3e-06) | < 5e-4 |
| B) Misma solución, residual ROTO (suma de derivadas − RHS) | RMS **0.0724** (T/E/R: 0.091 / 0.023 / 0.083) | > 0.03 (reproduce IC §1.3) |
| C) dy/dt por componente de una BINN (semilla 0) vs. diferencias finitas | error máx. **1.4e-05** | < 1e-3 |

Smoke test posterior (`train.py --smoke-test`, P000, 30 épocas,
λ=1): pérdida 0.47 → 0.05, θ se mueve sin divergir, RMSE denso
0.216 (el smoke original con física rota era 0.229). La corrección
no rompe el entrenamiento.

## 2. Barrido de λ_phys con la física corregida

### 2.1 Diseño

BINN conjunta, θ libre, variante A, 500 épocas, 5 miembros por
ensemble, mismos seeds que E1/H2. λ ∈ {0, 0.1, 1, 10, 100},
escenarios equi n10/n20, ruido 0 %/10 %. Piloto P000–P007 (160
ensembles, 17.7 min, 160/160, 0 fallos). La señal fue clara — la
física ahora sí mueve θ (β −5.6 → +0.23 en piloto) — así que se
extendieron λ ∈ {0.1, 1, 10} a los 32 pacientes (P008–P031, 288
ensembles, 31.0 min, 288/288, 0 fallos). λ=0 y λ=100 quedan en
piloto n=8: λ=0 congela θ por construcción y λ=100 ya respondió la
pregunta (destruye la trayectoria). **Total: 448 ensembles, 0 fallos.**
Driver: `lambda_sweep.py` (reutiliza `failure_experiments.train_ensemble`,
mismo bucle que `train.py`); agregación: `analyze_lambda.py`.

### 2.2 Resultados — 32 pacientes (λ 0.1/1/10) y piloto (λ 0/100)

GSI por escenario (R² recortado a [0,1] en el GSI, como en el Maestro):

| Escenario | λ=0 (n=8) | λ=0.1 (n=32) | λ=1 (n=32) | λ=10 (n=32) | λ=100 (n=8) |
|---|---|---|---|---|---|
| n10, 0 % | 0.416 | **0.482** | 0.477 | 0.470 | 0.454 |
| n10, 10 % | 0.416 | **0.480** | 0.477 | 0.472 | 0.455 |
| n20, 0 % | 0.416 | **0.477** | 0.473 | 0.469 | 0.455 |
| n20, 10 % | 0.416 | **0.479** | 0.474 | 0.469 | 0.454 |

R² por parámetro, 32 pacientes, sin ruido (n10; n20 entre paréntesis):

| λ | ρ | α | β | μ |
|---|---|---|---|---|
| 0.1 | 0.015 (−0.007) | 0.119 (0.121) | **0.206 (0.183)** | 0.054 (0.053) |
| 1 | 0.006 (−0.016) | 0.116 (0.117) | **0.219 (0.200)** | 0.009 (0.009) |
| 10 | 0.004 (−0.007) | 0.151 (0.150) | 0.128 (0.127) | −0.010 (−0.011) |
| 0 (n=8) | −0.439 | −0.274 | −0.184 | −0.042 |
| 100 (n=8) | −0.127 (−0.113) | 0.200 (0.204) | −0.200 (−0.203) | −0.036 (−0.036) |

MAE por parámetro, 32 pacientes, n10 ruido 0 % (λ=0.1 / 1 / 10):
ρ 0.094 / 0.098 / 0.102; α 0.118 / 0.119 / 0.112; β 0.025 / 0.025 / 0.027;
μ 0.046 / 0.063 / 0.064. θ medio (λ=1, n10 0 %): (0.320, 0.458, 0.084,
0.103) — ya no es el atractor (0.40, 0.41, 0.17, 0.105) de E1; β deja
de sobreestimarse (0.084 frente a 0.090 verdadero, antes 0.170).

RMSE denso y pérdidas finales (n10, ruido 0 %):

| λ | RMSE denso | loss_phys final | loss_data final |
|---|---|---|---|
| 0 | 0.0255 | 0.00069 | 0.00085 |
| 0.1 | 0.0251 | 0.00043 | 0.00082 |
| 1 | 0.0234 | 0.00026 | 0.00074 |
| 10 | 0.0248 | 0.00010 | 0.00080 |
| 100 | **0.0741** | 0.00004 | **0.00628** |

### 2.3 Comparación contra los comparadores ya medidos

| Método | n | λ | GSI (n10 0 %) | β R² | ρ R² | RMSE denso |
|---|---|---|---|---|---|---|
| E1, conjunta A (física rota) | 32 | 1 | 0.406 | −2.57 | −0.07 | 0.029 |
| H2 original (física rota) | 8 | 0.1 / 1 / 10 / 100 | 0.398 / 0.394 / 0.407 / 0.448* | −5.70 / −5.64 / −4.14 / −0.49 | 0.05 / 0.05 / −0.01 / −0.04 | 0.025 / 0.029 / 0.064 / 0.191 |
| IC brazo C (física corr., piloto) | 8 | 1 | 0.471 | 0.23 | −0.18 | 0.023 |
| **Este trabajo (física corr.)** | **32** | **0.1 / 1 / 10** | **0.482 / 0.477 / 0.470** | **0.21 / 0.22 / 0.13** | **0.02 / 0.01 / 0.00** | **0.023 / 0.023 / 0.025** |
| IC two-stage E + μ fijado | 32 | — | 0.700 | 0.96 | 0.45 | 0.017 |

\* El GSI 0.448 de H2 rota con λ=100 es un artefacto del recorte:
el GSI recorta R² a [0,1], así que el β R² −0.49 cuenta como 0 y
esconde el desastre de trayectoria (RMSE 0.19). Con la física
correcta λ=100 tiene GSI 0.454 con el mismo artefacto. El GSI no
distingue "β malo" de "β catastrófico"; hay que leerlo con el RMSE
denso al lado. (El GSI de H2 rota se recalculó aquí desde
`failure_summary.csv` con las mismas fórmulas; coincide con los MAE
de WHY_BINN_FAILS.md §3.1.)

Replicación: λ=1 con física corregida en piloto n=8 da GSI 0.470880,
idéntico al brazo C del piloto IC (0.470880) — dos implementaciones
independientes del residual correcto dan el mismo número.

## 3. Lectura

1. **La física correcta sí fija β.** Es el cambio grande y el único:
   β R² −5.6 → +0.22, MAE 0.085 → 0.025, y β deja de sobreestimarse
   (0.170 → 0.084, verdadero 0.090). Tiene sentido: β es el parámetro
   más sensible a R, y el residual roto dañaba sobre todo la
   componente R (0.083 RMS frente a RHS típico 0.010). La física rota
   empujaba al optimizador lejos del β verdadero; la correcta lo
   acerca. Esto es coherente con el two-stage (β ya se rescataba sin
   física en la etapa 1) y con el ODE directo (β es el control positivo).
2. **ρ, α y μ no se mueven con ningún λ.** ρ R² ≈ 0.00–0.03 (antes
   0.05), α 0.12–0.15 (antes 0.12–0.17), μ 0.01–0.06 (antes 0.00–0.03).
   La física correcta no los rescata en la conjunta. El fallo de
   ρ/α/μ no era el residual roto: es el acoplamiento red–θ (H4) y la
   interpolación (two-stage/IC), que la física por sí sola no rompe.
3. **λ es casi inerte entre 0.1 y 10, también con la física correcta.**
   GSI 0.482 / 0.477 / 0.470; θ medio casi idéntico; loss_phys final
   sí baja con λ (0.00043 → 0.00010) pero θ no sigue. La explicación
   de H2 — Adam normaliza el gradiente, así que escalar la física
   casi no cambia el paso de θ — sigue siendo compatible con los
   datos: con gradientes correctos, el peso sigue sin importar mucho.
   Lo que cambia es la premisa, no el mecanismo: antes "la física no
   fija θ en ningún peso"; ahora "la física fija β en cualquier peso
   0.1–10, y ningún peso fija ρ/α/μ".
4. **λ=100 sigue siendo un mal trueque, solo menos malo.** RMSE denso
   0.074 (antes 0.191) y loss_data final ×8 (0.0063 vs. 0.0007): con
   λ=100 manda la física y la red ya no ajusta los datos. β empeora
   incluso (R² −0.20): a ese peso la física correcta tampoco ayuda.
5. **λ=0 es el mismo control de siempre:** θ congelado en el inicio,
   GSI 0.416 (todo de los términos 1−NMAE y 1−SMAPE, con R² recortado
   a 0), RMSE denso 0.0255. La red sola interpola igual de bien; θ
   solo se aprende vía la física, y la física correcta solo enseña β.

## 4. Revisión de H2 (WHY_BINN_FAILS.md §3)

**Veredicto: REVISADA (no confirmada, no refutada del todo).**

| Afirmación de H2 (física rota) | Con física correcta |
|---|---|
| "La física no fija θ en ningún peso útil" | **Falsa para β** (R² −5.6 → +0.22, GSI +0.07). **Cierta para ρ/α/μ** (sin cambio). |
| "λ 0.1/1/10 dan el mismo θ" | **Sigue cierta** (θ medio y GSI casi idénticos; diferencias ≤0.012). |
| "λ=0 congela θ y la red ajusta igual" | **Sigue cierta** (GSI 0.416, RMSE 0.0255). |
| "λ=100 solo mejora β y destruye la trayectoria" | **Revisada:** λ=100 ya NO mejora β (R² −0.20) y destruye menos la trayectoria (RMSE 0.074 vs. 0.191), pero sigue destruyéndola. |
| "No hay λ_phys que arregle θ" | **Sobrevive debilitada:** no hay λ que rescate ρ/α/μ en la conjunta; β sí se arregla con cualquier λ 0.1–10. |
| Mecanismo: Adam normaliza el gradiente | **Compatible** con los datos nuevos (λ sigue siendo casi inerte), pero ya no es la explicación del fracaso de β. |

La nota de revisión quedó como addendum en `WHY_BINN_FAILS.md`
(§9) y como errata breve en `E1_RESULTS.md` (§14). Los números
originales de H2 y de E1 **no se reescribieron**: se deja claro qué se
midió con la física rota y qué con la correcta.

## 5. Recomendación

1. **Default λ_phys = 1.0, sin cambio.** λ=0.1 es el mejor en los 4
   escenarios (GSI +0.005 sobre λ=1), pero el margen está dentro del
   ruido (n=32, R² de ρ/α cerca de cero) y λ=1 es el valor de todo el
   trabajo previo y del brazo C replicado exactamente. Cambiar el
   default por +0.005 de GSI no se justifica. No usar λ=10 (α sube
   un poco, β baja) ni λ=100.
2. **Todo trabajo futuro con la BINN conjunta usa ya la física
   corregida** (está en el código, no en una variante): cualquier
   número nuevo de física es comparable con el residual ODE; los
   números viejos de `loss_phys` (E1, ROOT_CAUSE_FIX) no lo son.
3. **El candidato para el benchmarking no cambia:** two-stage con IC
   `t_norm` y μ fijado (GSI 0.70) sigue muy por encima de la mejor
   conjunta con física corregida (0.48). La física corregida no es
   alternativa a la IC por construcción ni al two-stage: es un
   requisito previo para que la conjunta sea honesta.
4. **Pendiente, no hecho aquí:** repetir el control H3 (θ inicializado
   en el valor verdadero) con la física correcta — H3 se midió con la
   física rota y su veredicto ("el optimizador se aleja del θ
   verdadero en 8/8") podría cambiar cuantitativamente, aunque el
   mecanismo (H4) no depende del residual. Es barato (8 ensembles,
   λ=1) y es la única pieza de WHY_BINN_FAILS que queda sin revisar.

## 6. Qué cambia y qué no cambia en los resultados anteriores

- **E1 (veredicto negativo): SE MANTIENE.** Con física correcta y
  λ=1, ρ R² 0.01 y α 0.12 en 32 pacientes: la BINN conjunta sigue sin
  recuperar θ. Solo β mejora (−2.57 → +0.22). Los números de E1 no se
  tocaron; la errata en `E1_RESULTS.md` §14 remite aquí.
- **WHY_BINN_FAILS H1 (paisaje ODE): NO CAMBIA.** Es ODE puro, no usa
  `physics_residual`. H4 (red compensa θ fijado) y H5 (μ fijado):
  **lectura cualitativa en pie** — la compensación es un efecto de la
  pérdida de datos y no depende de que el residual sea correcto —,
  pero sus números se midieron con la física rota.
- **H3 (inicialización/gradientes): PENDIENTE DE REVISIÓN** (ver §5.4):
  las normas de gradiente y el control de θ verdadero se midieron con
  la física rota.
- **ROOT_CAUSE_FIX: lectura cualitativa en pie, números de física no
  comparables.** Penalizar la IC, el escalado por variable y las
  épocas se probaron con la física rota de fondo; el λ_phys=100 que
  ahí se descarta sigue descartado (peor: ahora ni β mejora). La
  IC por construcción (que usaba la física correcta) no se ve afectada.
- **UQ_FIX / CONFORMAL_CALIBRATION: conclusiones en pie, números
  anclados a modelos entrenados con la física rota.** El colapso del
  ensemble y la sobrecobertura conformal son efectos de diversidad
  de miembros y de calibración, no del término físico; si E1 se
  re-corriera con la física correcta, PICP/MPIW podrían moverse un
  poco, pero no hay razón para esperar que se cierren en 0.95.
- **IC_CONSTRUCTION (brazos D/E) y TWO_STAGE: NO CAMBIAN.** Ya usaban
  el residual correcto (D/E) o no usaban física en la etapa 1 (two-stage).

## 7. Limitaciones

- Un solo seed de entrenamiento por configuración (ensembles de 5
  miembros), igual que E1/E2.
- λ=0 y λ=100 solo en piloto n=8: sus veredictos no dependen de n
  (λ=0 congela θ por construcción; λ=100 destruye la trayectoria en
  los 8 pacientes y los 4 escenarios), pero sus números exactos no
  son comparables en n con λ 0.1/1/10 (32 pacientes).
- El GSI recorta R² a [0,1]: con β R² muy negativo, el GSI no
  distingue "β malo" de "β catastrófico" (ver §2.3). Las comparaciones
  de GSI entre física rota y correcta deben leerse con el R² de β y
  el RMSE denso al lado.
- No se repitió H3 con la física correcta, ni se re-corrió E1
  completo (no era el encargo: solo el barrido de λ).

## 8. Archivos

En `e2/physics_fix/`:

- `PHYSICS_FIX_LAMBDA.md` — este informe.
- `verify_physics_fix.py` — verificación A/B/C del residual
  (analítico, solución verdadera, diferencias finitas).
- `lambda_sweep.py` — driver del barrido (piloto + extensión).
- `analyze_lambda.py` — agregación combinada y comparación.
- `lambda_pilot_per_patient.csv` — 160 ensembles × 4 parámetros
  (640 filas) + `lambda_pilot_per_scenario.csv`.
- `lambda_full_per_patient.csv` — 288 ensembles × 4 parámetros
  (1 152 filas) + `lambda_full_per_scenario.csv`.
- `lambda_merged_per_patient.csv` — 448 ensembles × 4 parámetros
  (1 792 filas) + `lambda_merged_per_scenario.csv`,
  `lambda_comparison.csv` (H2 rota / brazo C / E1 / fija).
- `runs/lam{0.0,0.1,1.0,10.0,100.0}/<escenario>/<paciente>/` — 448
  trabajos con `metrics.json`, `predictions.csv`,
  `theta_inferred.csv`.
- `run_pilot.log`, `run_full.log`, `run_pilot_meta.json`,
  `run_full_meta.json` — registros (piloto 160/160, 17.7 min;
  extensión 288/288, 31.0 min; 0 fallos).

Modificado: `binn/models/binn_ensemble.py`
(`BINN.physics_residual`, corrección por componente; `train.py` sin
cambios). Addendum en `e2/failure/WHY_BINN_FAILS.md`
§9 y errata breve en `E1_RESULTS.md` §14.

Referencias: `../ic_construction/IC_CONSTRUCTION.md`,
`../failure/WHY_BINN_FAILS.md`, `../twostage/TWO_STAGE.md`,
`../E1_RESULTS.md`, `../../binn/train.py`,
`../../binn/models/binn_ensemble.py`.
