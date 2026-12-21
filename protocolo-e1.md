# PROTOCOLO E1 — Inferencia Paramétrica con BINNs en Datos Escasos

**Proyecto:** Gemelos Digitales Oncológicos basados en BINNs
**Documento Maestro:** v1.0, congelado 2026-12-05
(`docs/documento-maestro-binns-gemelos-digitales-v1.0.md`)
**Estado:** Protocolo completo. Resultados: **pendientes** — este documento
no contiene resultados de E1; las tablas T1–T3 se llenan al ejecutar el
experimento. No inventar métricas ni resultados.

---

## 1. Objetivo

Evaluar si una BINN con Deep Ensemble recupera los parámetros biológicos
latentes \(\theta_{bio} = \{\rho, \alpha, \beta, \mu\}\) a partir de
observaciones escasas y ruidosas de las trayectorias \(T(t), E(t), R(t)\),
y cuantificar cómo se degrada esa recuperación al disminuir el número de
observaciones y al aumentar el ruido.

## 2. Hipótesis

- **H1 (recuperación):** la BINN recupera \(\rho, \alpha, \beta, \mu\)
  con \(R^2 > 0\) en los escenarios con más observaciones y menos ruido,
  y mejor que una red neuronal convencional sin pérdida física (E2).
- **H2 (degradación):** la recuperación empeora de forma monótona al
  bajar de 20 a 5 observaciones y al subir el ruido de 0 % a 20 %.
- **H3 (incertidumbre):** los intervalos del 95 % del Deep Ensemble
  cubren los valores observados con PICP cercano al 95 % nominal, y el
  ancho (MPIW) crece con el ruido y con la escasez de datos.
- **H4 (identificabilidad):** no todos los parámetros se recuperan igual;
  se espera que \(\beta\) y \(\mu\) (efectos indirectos, a través de R
  y de la interacción E·T) sean los menos identificables con 5
  observaciones. Esta es una hipótesis a comprobar, no un resultado.

## 3. Variables

### 3.1 Inferidas (theta_bio, una por paciente)

| Parámetro | Significado | Rango verdadero (muestreo, semilla 42) |
|-----------|-------------|----------------------------------------|
| ρ | proliferación tumoral | [0.1, 0.5] |
| α | citotoxicidad inmune | [0.1, 1.0] |
| β | generación de resistencia | [0.01, 0.2] |
| μ | agotamiento inmunitario | [0.01, 0.2] |

### 3.2 Fijas (mismas en dataset y BINN; no se infieren)

K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1,
kdrug=0.5, T0=0.1, E0=0.2, R0=0.0, t en [0, 30], u(t)=0 en E1.
Justificación y valores en `dataset/README.md` y
`dataset/generate_synthetic.py`. Cambiar un valor fijo invalida la
comparación: hay que regenerar dataset y reentrenar todo.

### 3.3 Factores experimentales

- **n_obs:** 5, 10, 15, 20 observaciones por paciente (tiempos
  equiespaciados en [0, 30]).
- **Ruido:** 0 %, 5 %, 10 %, 20 % (gaussiano relativo a la escala de
  cada variable; ver `dataset/README.md`).

### 3.4 Variables de salida

Por paciente y escenario: theta inferido por miembro del ensemble y su
media; trayectorias media/desviación; PICP, MPIW, ECE, RMSE/MAE de
trayectoria. Por escenario (agregando 32 pacientes): R², RMSE, NMAE,
SMAPE por parámetro; GSI. Por parámetro (agregando escenarios): RI.

## 4. Diseño factorial

4 × 4 = **16 escenarios**, 32 pacientes virtuales por escenario,
5 miembros de ensemble por paciente.

| Escenario | n_obs | Ruido |
|-----------|-------|-------|
| scenario_n05_noise00 … n05_noise20 | 5 | 0 / 5 / 10 / 20 % |
| scenario_n10_noise00 … n10_noise20 | 10 | 0 / 5 / 10 / 20 % |
| scenario_n15_noise00 … n15_noise20 | 15 | 0 / 5 / 10 / 20 % |
| scenario_n20_noise00 … n20_noise20 | 20 | 0 / 5 / 10 / 20 % |

Total de entrenamientos E1: 16 × 32 × 5 miembros = 2 560 entrenamientos
de red (512 ensembles paciente-escenario). Es el costo completo de E1;
ver §9 para el orden de ejecución y el tiempo estimado.

## 5. Procedimiento paso a paso

1. **Generar el dataset** (una sola vez, ya hecho y verificado):
   `cd dataset && python generate_synthetic.py` → `data/ground_truth.csv`
   (32 pacientes), `data/trajectories_clean.csv` (9 632 filas),
   16 archivos `scenario_*.csv` (6 400 filas en total).
   Verificar con `data/manifest.json` y que regenerar dé archivos
   idénticos (hash MD5).
2. **Verificar la BINN** con el smoke test (ya hecho):
   `cd binn && python train.py --smoke-test` → 1 paciente (P000),
   escenario n10_noise00, 30 épocas, 5 miembros.
3. **Entrenar por escenario y paciente** (E1 completo, pendiente):
   ```bash
   cd binn
   for esc in scenario_n05_noise00 scenario_n05_noise05 ... scenario_n20_noise20; do
     python train.py --all-patients --scenario ${esc}.csv --epochs 500 \
       --out-dir results/${esc}
   done
   ```
   Comando exacto por paciente (si se corre uno solo):
   ```bash
   python train.py --scenario scenario_n10_noise00.csv --patient P000 --epochs 500
   ```
   Hiperparámetros fijos para todo E1: hidden=64, 3 capas, Tanh,
   Adam lr=1e-3 (red y theta, multiplicador 1.0), lambda_phys=1.0,
   n_colloc=100, base_seed=0, miembros=5, **épocas=500 (valor
   calibrado, ver §5 bis)**. No cambiarlos entre escenarios:
   cambiarlos es otro experimento.
4. **Agregar por escenario:** para cada parámetro, con los 32 valores
   verdaderos (ground_truth.csv) y los 32 valores inferidos (media del
   ensemble por paciente), calcular R², RMSE, NMAE, SMAPE (§6).
   Calcular PICP/MPIW/ECE agregados sobre los 32 pacientes.
5. **Calcular GSI por escenario y RI por parámetro** (§6, definiciones
   exactas del Maestro).
6. **Análisis estadístico** (§7) sobre las métricas por escenario.
7. **Llenar T1, T2, T3** (§8) y redactar resultados. No rellenar antes
   de ejecutar.

**Regla de oro:** entrenar solo con `t` y `*_obs`. Las columnas
`*_clean` son solo para evaluar la trayectoria. La trayectoria limpia
densa (`trajectories_clean.csv`) no se usa para entrenar.

### 5 bis. Calibración piloto (hecha, n=1 paciente — no es un resultado de E1)

Piloto P000, escenario n10_noise00 (theta verdadero rho=0.410,
alpha=0.393, beta=0.131, mu=0.079), en `binn/results/pilot_p000_*`:

| Épocas | Pérdida final | Theta media | RMSE trayectoria | PICP (T,E,R) |
|--------|---------------|-------------|------------------|--------------|
| 30 | 0.051–0.067 | (0.307, 0.489, 0.102, 0.102) | 0.229 | 0.20, 0.30, 0.60 |
| 500 | 0.0043–0.0047 | (0.419, 0.390, 0.178, 0.104) | 0.041 | 0.00, 0.10, 0.00 |
| 2000 | 0.00079 | (0.963, 0.230, 0.640, 0.102) | 0.014 | 0.00, 0.10, 0.00 |

Conclusiones del piloto: (a) 500 épocas es el valor calibrado —
a 2000 épocas la trayectoria mejora pero theta se desplaza a una
solución compensatoria errónea; (b) el lr de theta a 10× hacía
divergir theta y se corrigió a 1×; (c) el ensemble colapsa
(PICP ≈ 0, MPIW ≈ 0.01): los intervalos no cubren, hay que
diversificar miembros o cambiar el estimador de incertidumbre antes
de interpretar PICP en E1. Tiempo medido: 500 épocas ≈ 40 s por
paciente-escenario; E1 completo ≈ 512 × 40 s ≈ 5.7 h secuenciales.

## 6. Métricas

### 6.1 Definiciones (por parámetro, agregando los 32 pacientes)

- **R²:** \(1 - \sum(y-\hat y)^2 / \sum(y-\bar y)^2\), con \(y\) = valor
  verdadero, \(\hat y\) = media del ensemble.
- **RMSE:** \(\sqrt{\text{media}((y-\hat y)^2)}\).
- **MAE:** \(\text{media}(|y-\hat y|)\).
- **NMAE:** MAE / rango de los valores verdaderos
  (máx − mín en ground_truth, por parámetro).
- **SMAPE (%):** media de \(200 \cdot |y-\hat y| / (|y|+|\hat y|)\);
  si \(|y|+|\hat y| = 0\), el término es 0.
- **PICP:** fracción de valores observados dentro del intervalo del
  95 % (media ± 1.96·std del ensemble), por variable T/E/R.
- **MPIW:** ancho medio del intervalo del 95 % (2·1.96·std), por
  variable, en escala física.
- **ECE:** para niveles de confianza 10 %, …, 90 %: promedio de
  |cobertura empírica − nivel nominal|, suponiendo gaussiana
  (media, std del ensemble). Implementado en
  `binn/models/binn_ensemble.py:ece_gaussian`.

### 6.2 GSI y RI — definiciones EXACTAS del Maestro v1.0

- **GSI — Índice Global de Desempeño por escenario (Tabla T2):**
  para un escenario \(s\) y cada parámetro \(p\),
  \(score_p = (R^2_p + (1 - NMAE_p) + (1 - SMAPE_p/100)) / 3\),
  con \(R^2_p\) recortado a \([0,1]\).
  Entonces \(GSI_s = \text{promedio}_p(score_p)\).
  Rango \([0,1]\); mayor es mejor.
  Implementación: `gsi_from_param_metrics` en
  `binn/models/binn_ensemble.py` (el resultado final se recorta a
  [0, 1]).
- **RI — Índice de Robustez por parámetro (Tabla T3):**
  \(RI_p = \text{promedio}_{n \in \{5,10,15,20\}}
  (R^2_{p,n,20\%} / R^2_{p,n,0\%})\), recortado a \([0,1]\).
  Mide cuánto se degrada la recuperación al pasar de 0 % a 20 % de
  ruido; 1 = sin degradación. Si \(R^2\) a 0 % es ≤ 0 en un n, ese n
  se excluye (cociente no definido).
  Implementación: `ri_from_r2` en `binn/models/binn_ensemble.py`.

### 6.3 Primarias vs. secundarias

- **Primarias:** R², NMAE, SMAPE (por parámetro, Tabla T1).
- **Secundarias:** RMSE, MAE, PICP, MPIW, ECE.

## 7. Plan de análisis estadístico

Unidad de análisis: el escenario (n=16) para los efectos de n_obs y
ruido; el paciente (n=32) para la recuperación por parámetro dentro de
un escenario. Aplicar, en este orden:

1. **Shapiro-Wilk** (normalidad) sobre los errores de recuperación
   por parámetro y sobre GSI por escenario. Si no hay normalidad,
   reportarlo y usar la ANOVA como análisis principal con cautela,
   añadiendo Kruskal-Wallis como sensibilidad.
2. **Levene** (homogeneidad de varianzas) entre niveles de ruido y
   entre niveles de n_obs.
3. **ANOVA factorial** 4 (n_obs) × 4 (ruido) sobre GSI y sobre R² por
   parámetro, con interacción n_obs × ruido. Reportar F, p y
   eta-cuadrado parcial por efecto.
4. **Tukey HSD** post-hoc para las comparaciones por pares que la
   ANOVA declare significativas (por factor, con interacción
   significativa: comparaciones simples dentro de cada nivel).
5. **Correlación de Pearson** entre n_obs y R², entre ruido y R², y
   entre PICP y MPIW; reportar r y p. Si no hay normalidad, usar
   Spearman como sensibilidad y decirlo.
6. **R²** como métrica de recuperación (§6.1), no confundir con el
   R² de un ajuste de regresión en el análisis.

**No hacer:** no aplicar ANOVA sobre los 5 miembros del ensemble como
si fueran réplicas independientes (son el mismo paciente y escenario);
la réplica es el paciente. No hacer pruebas sobre métricas de un solo
paciente.

## 8. Plantillas de tablas (llenar solo con resultados reales)

### Tabla T1 — Recuperación Paramétrica (una por escenario, o agregada)

| Parámetro | R² | RMSE | NMAE | SMAPE |
|-----------|----|------|------|--------|
| ρ | | | | |
| α | | | | |
| β | | | | |
| μ | | | | |

Repetir T1 por escenario (16 tablas) o presentar una T1 por escenario
en anexo y una T1 resumen en el cuerpo. Decidirlo al redactar; no
mezclar escenarios en una sola T1 sin indicar el escenario.

### Tabla T2 — Desempeño por Escenario

| Observaciones | Ruido | GSI |
|---------------|--------|------|
| 5 | 0% | |
| 5 | 5% | |
| 5 | 10% | |
| 5 | 20% | |
| 10 | 0% | |
| 10 | 5% | |
| 10 | 10% | |
| 10 | 20% | |
| 15 | 0% | |
| 15 | 5% | |
| 15 | 10% | |
| 15 | 20% | |
| 20 | 0% | |
| 20 | 5% | |
| 20 | 10% | |
| 20 | 20% | |

### Tabla T3 — Robustez

| Parámetro | RI |
|-----------|------|
| ρ | |
| α | |
| β | |
| μ | |

## 9. Criterios de éxito — PROPUESTOS (no son resultados)

Estos umbrales son propuestas para decidir si E1 se considera
satisfactorio; se fijan antes de ver resultados y no se mueven después.

| Criterio | Umbral propuesto |
|----------|------------------|
| Recuperación en el mejor escenario (n20, ruido 0 %) | R² ≥ 0.80 en al menos 3 de 4 parámetros |
| Recuperación en el escenario más difícil (n5, ruido 20 %) | R² ≥ 0.0 en al menos 2 de 4 parámetros (mejor que predecir la media) |
| Cobertura del intervalo del 95 % | PICP entre 0.80 y 0.99 en el escenario n20_ruido00, por variable |
| Degradación con ruido | RI ≥ 0.50 en al menos 3 de 4 parámetros |
| GSI | GSI ≥ 0.70 en al menos la mitad de los escenarios |

Si no se cumplen, el resultado es igualmente válido: se reporta la
degradación y se discute identificabilidad (§10), no se ajustan los
umbrales a posteriori.

## 10. Checklist de reproducibilidad

- [ ] Dataset regenerado desde `generate_synthetic.py` con semilla 42;
  hash MD5 de los CSV verificado contra `data/manifest.json`.
- [ ] Parámetros fijos idénticos en dataset y BINN (K, gamma, sigma, c,
  h, delta, kdeg, kdrug, T0, E0, R0).
- [ ] Hiperparámetros idénticos en los 16 escenarios (épocas, lr,
  lambda_phys, hidden, n_colloc, base_seed, 5 miembros).
- [ ] Entrenamiento solo con `*_obs`; `*_clean` solo para evaluación.
- [ ] `theta_inferred.csv`, `predictions.csv` y `metrics.json`
  guardados por paciente y escenario.
- [ ] Agregación de R²/NMAE/SMAPE sobre los 32 pacientes, no sobre 1.
- [ ] GSI y RI calculados con las fórmulas exactas de §6.2.
- [ ] Versiones registradas: Python, torch, numpy, scipy, pandas,
  scikit-learn (ver `binn/results/*/metrics.json` y el informe final).
- [ ] Smoke test ejecutado y su salida guardada antes del E1 completo.

## 11. Riesgos y limitaciones

1. **Identificabilidad:** con 5 observaciones, ρ, α, β y μ pueden
   compensarse entre sí (mismo ajuste, theta distinto). El ensemble
   puede dar intervalos estrechos con theta equivocado. Mitigación:
   reportar R² por parámetro (no solo trayectorias) y la dispersión
   de theta entre miembros.
2. **Escala de E:** E llega a ~4.7 mientras T llega a ~0.5; la
   pérdida de datos sin escalado está dominada por E. Si la
   recuperación de ρ/α es mala, probar escalado por variable y
   documentarlo como variante, no como cambio silencioso.
3. **PICP con std pequeña:** si el ensemble colapsa (miembros casi
   idénticos), PICP ≈ 0 aunque la media sea buena. Reportar MPIW
   junto a PICP, siempre.
4. **Ruido recortado a ≥ 0:** el recorte introduce sesgo en valores
   cercanos a 0 (sobre todo R al inicio). Documentarlo al interpretar
   PICP/MPIW de R.
5. **Sin extrapolación temporal en este protocolo:** E1 evalúa
   recuperación dentro de [0, 30]. La extrapolación temporal es
   validación futura (E2/E3), no parte de E1.
6. **Costo computacional:** 512 ensembles × 500 épocas ≈ 40 s
   por paciente-escenario en esta CPU ≈ 5.7 h secuenciales
   (paralelizable por escenario). Si es inviable, reducir épocas
   solo con un estudio piloto previo que justifique el número
   y registrarlo; no bajar épocas a mitad del factorial. No usar
   2000 épocas: el piloto mostró que degrada theta (§5 bis).
7. **Datos sintéticos, no clínicos:** E1 no prueba nada sobre
   pacientes reales. Esa es la delimitación del Maestro v1.0.
