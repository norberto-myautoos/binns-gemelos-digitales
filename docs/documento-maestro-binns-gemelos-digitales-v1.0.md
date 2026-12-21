# DOCUMENTO MAESTRO BINNs – GEMELOS DIGITALES v1.0

**Estado:** CONGELADO — 5 de diciembre de 2026
**Autor:** Norberto Bravo Tadeo

## Título

**Gemelos Digitales Oncológicos Basados en Redes Neuronales Informadas por la Biología (BINNs): Inferencia de Mecanismos Biológicos Latentes, Cuantificación de Incertidumbre y Simulación Contrafactual en Escenarios de Datos Escasos**

---

# Resumen Ejecutivo

La presente investigación propone el desarrollo de un Gemelo Digital Oncológico basado en Redes Neuronales Informadas por la Biología (Biologically Informed Neural Networks, BINNs) que integre conocimiento mecanístico tumor-inmunidad con aprendizaje profundo para inferir parámetros biológicos latentes, cuantificar incertidumbre y generar simulaciones terapéuticas contrafactuales.

El objetivo central es construir un sistema capaz de operar bajo condiciones de datos clínicos escasos, superando las limitaciones tanto de los modelos matemáticos tradicionales como de los enfoques de inteligencia artificial puramente basados en datos.

La propuesta se sitúa en la convergencia de:

- Biomatemática.
- Inteligencia Artificial Científica.
- Oncología Computacional.
- Gemelos Digitales Biomédicos.
- Medicina de Precisión.

---

# Pregunta Principal

> ¿Puede un gemelo digital oncológico basado en Redes Neuronales Informadas por la Biología reconstruir mecanismos biológicos latentes y utilizar dicho conocimiento para generar simulaciones terapéuticas personalizadas con incertidumbre cuantificada bajo condiciones de datos escasos?

---

# Hipótesis General

> La integración explícita de conocimiento biológico mediante Redes Neuronales Informadas por la Biología permitirá construir un gemelo digital oncológico capaz de inferir parámetros biológicos latentes, generar predicciones robustas en escenarios de datos escasos y realizar simulaciones terapéuticas contrafactuales con incertidumbre cuantificada, superando el desempeño de modelos basados exclusivamente en datos.

---

# Conceptos Fundamentales

## Concepto 1 — Inferencia Biológica

Capacidad de inferir mecanismos biológicos ocultos:

- proliferación tumoral (ρ);
- citotoxicidad inmune (α);
- resistencia tumoral (β);
- agotamiento inmunitario (μ).

## Concepto 2 — Inteligencia Artificial Científicamente Informada

Integración de:

```text
Biología + Datos + Aprendizaje Profundo
```

para mejorar robustez, interpretabilidad y extrapolación.

## Concepto 3 — Gemelo Digital Contrafactual

Representación computacional capaz de responder:

> ¿Qué habría ocurrido si el tratamiento hubiese sido distinto?

---

# Objetivo General

Desarrollar y validar un gemelo digital oncológico basado en BINNs capaz de inferir parámetros biológicos latentes, cuantificar incertidumbre y generar simulaciones contrafactuales en escenarios caracterizados por datos escasos.

---

# Contribuciones Originales

- **C1** — Arquitectura híbrida BINN para sistemas tumor-inmunidad.
- **C2** — Inferencia de parámetros biológicos no observables.
- **C3** — Cuantificación de incertidumbre mediante Deep Ensembles.
- **C4** — Simulación contrafactual mecanísticamente consistente.
- **C5** — Marco de trabajo para escenarios de datos escasos.
- **C6** — Ruta hacia gemelos digitales biomédicos adaptativos.

---

# Modelo Matemático

Variables:

- \(T(t)\) — Tumor
- \(E(t)\) — Células T Efectoras
- \(R(t)\) — Resistencia tumoral

Sistema dinámico:

\[
\frac{dT}{dt} = \rho T \left(1-\frac{T}{K}\right) -\alpha\frac{ET}{1+\gamma R}
\]

\[
\frac{dE}{dt} = \sigma +\frac{cTE}{h+T} -\delta E -\mu ET
\]

\[
\frac{dR}{dt} = \beta T - k_{deg}R - k_{drug} \cdot u(t) \cdot R
\]

Donde \(u(t) \in [0,1]\) es la función de intervención terapéutica (0 = sin tratamiento, 1 = dosis máxima) y \(k_{drug}\) es la eficacia del fármaco sobre la resistencia. En E1 se usa \(u(t)=0\) para aislar los parámetros intrínsecos; en E3 se varía \(u(t)\) para los contrafactuales.

### Parámetros inferidos vs. fijos

- **Inferidos en E1 (θbio):** \(\rho, \alpha, \beta, \mu\).
- **Fijos en la fase sintética, con valores de literatura / sintéticos declarados en el dataset:** \(K, \gamma, \sigma, c, h, \delta, k_{deg}, k_{drug}\), además de las condiciones iniciales \(T(0), E(0), R(0)\).

### Definiciones de GSI y RI

- **GSI — Índice Global de Desempeño por escenario (Tabla T2):** para un escenario \(s\) y cada parámetro \(p\), \(score_p = (R^2_p + (1 - NMAE_p) + (1 - SMAPE_p/100)) / 3\), con \(R^2_p\) recortado a \([0,1]\). Entonces \(GSI_s = \text{promedio}_p(score_p)\). Rango \([0,1]\); mayor es mejor.
- **RI — Índice de Robustez por parámetro (Tabla T3):** \(RI_p = \text{promedio}_{n \in \{5,10,15,20\}} (R^2_{p,n,20\%} / R^2_{p,n,0\%})\), recortado a \([0,1]\). Mide cuánto se degrada la recuperación al pasar de 0% a 20% de ruido; 1 = sin degradación.

---

# Diseño Experimental

## Experimento E1 — Inferencia Paramétrica

Objetivo: evaluar la recuperación de \(\rho, \alpha, \beta, \mu\) utilizando observaciones escasas.

## Experimento E2 — Benchmarking

Comparación contra:

- ODE clásicas.
- Redes neuronales convencionales.
- BINN.

## Experimento E3 — Gemelo Digital Contrafactual

Evaluar:

- tratamientos alternativos;
- incertidumbre;
- coherencia biológica.

---

# Diseño Estadístico

## Diseño Factorial

Factores:

- Observaciones: 5, 10, 15, 20
- Ruido: 0%, 5%, 10%, 20%

Total: \(4 \times 4 = 16\) escenarios.

## Análisis

- Shapiro-Wilk.
- Levene.
- ANOVA factorial.
- Tukey.
- Correlación Pearson.
- R².

---

# Métricas

## Primarias

- **R²** — Capacidad de recuperación paramétrica.
- **NMAE** — Error absoluto normalizado.
- **SMAPE** — Error porcentual simétrico.

## Secundarias

- RMSE
- MAE
- PICP
- MPIW
- ECE

---

# Tabla T1 — Recuperación Paramétrica

| Parámetro | R² | RMSE | NMAE | SMAPE |
|-----------|----|------|------|--------|
| ρ | | | | |
| α | | | | |
| β | | | | |
| μ | | | | |

# Tabla T2 — Desempeño por Escenario

| Observaciones | Ruido | GSI |
|---------------|--------|------|
| 5 | 0% | |
| 5 | 5% | |
| 5 | 10% | |
| 5 | 20% | |
| 10 | 0% | |
| ... | ... | ... |

# Tabla T3 — Robustez

| Parámetro | RI |
|-----------|------|
| ρ | |
| α | |
| β | |
| μ | |

---

# Resultados Esperados

## Científicos

- Inferencia biológica personalizada.
- Identificabilidad de parámetros.
- Validación de BINNs.

## Tecnológicos

- Gemelo digital funcional.
- Motor contrafactual.
- Cuantificación de incertidumbre.

## Académicos

- Artículos científicos.
- Capítulos de tesis.
- Software reproducible.

---

# Metas

## 12 Meses

- Cohorte sintética.
- BINN funcional.
- Experimento E1.

## 24 Meses

- Benchmarking.
- Validación biológica.
- Publicaciones.

## 60 Meses

- Gemelo digital adaptativo.
- Datos reales.
- Plataforma nacional.

---

# Visión Estratégica

## Gemelos Digitales Adaptativos

Actualización continua mediante:

- Bayesian Updating.
- Data Assimilation.
- Kalman Filters.

## Integración Multimodal

- CT.
- MRI.
- PET.
- Transcriptómica.
- Biomarcadores.
- Histopatología Digital.

---

# Impacto Nacional

La visión de largo plazo es construir una Plataforma Nacional de Investigación en Gemelos Digitales Biomédicos para:

- Oncología Computacional.
- Medicina de Precisión.
- Inteligencia Artificial Interpretable.
- Salud Digital.

---

# Conclusión

La propuesta integra biomatemática, inteligencia artificial científicamente informada y medicina computacional dentro de un marco reproducible orientado a la construcción de gemelos digitales oncológicos. La investigación busca demostrar que es posible inferir mecanismos biológicos latentes a partir de datos escasos y utilizar dicho conocimiento para generar simulaciones terapéuticas personalizadas con incertidumbre cuantificada, estableciendo las bases para futuros sistemas adaptativos de medicina de precisión.

---

# Notas de congelamiento — correcciones aplicadas el 5 de diciembre de 2026

Las 3 correcciones mínimas ya están aplicadas en este documento, sin cambiar el diseño conceptual:

1. ✅ **Término de intervención restituido:** \(dR/dt = \beta T - k_{deg}R - k_{drug} \cdot u(t) \cdot R\), con \(u(t) \in [0,1]\). E1 usa \(u(t)=0\); E3 varía \(u(t)\).
2. ✅ **GSI y RI definidos:** ver sección Modelo Matemático, con fórmulas reproducibles.
3. ✅ **Parámetros fijos vs. inferidos precisados:** inferidos \(\rho, \alpha, \beta, \mu\); fijos \(K, \gamma, \sigma, c, h, \delta, k_{deg}, k_{drug}\).

Documento cerrado como v1.0. Siguiente paso estratégico, en orden: 1) dataset sintético, 2) implementación BINN mínima, 3) Experimento E1 completo, 4) primer artículo científico.
