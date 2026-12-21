# Dataset sintético — BINNs / Gemelos Digitales Oncológicos (E1)

Documento Maestro v1.0, congelado 2026-12-05. Datos **sintéticos**, generados
con `solve_ivp` (SciPy, RK45). No hay datos reales ni clínicos.

## Cómo regenerar

```bash
# Entorno recomendado (venv del proyecto, con torch instalado):
python generate_synthetic.py
# o, con el venv activado:
python generate_synthetic.py [--out-dir data] [--seed 42] [--n-patients 32]
```

Semilla fija **42** para los theta verdaderos; el ruido usa
`default_rng(42000 + índice_de_escenario)`. Regenerar con los mismos
parámetros produce archivos byte-idénticos salvo metadatos de fecha.

## Sistema ODE (corregido)

```
dT/dt = rho*T*(1-T/K) - alpha*E*T/(1+gamma*R)
dE/dt = sigma + c*T*E/(h+T) - delta*E - mu*E*T
dR/dt = beta*T - kdeg*R - kdrug*u(t)*R,   con u(t)=0 en E1
t en [0, 30], T0=0.1, E0=0.2, R0=0.0
```

## Parámetros fijos (declarados en `generate_synthetic.py`)

| Parámetro | Valor | Justificación |
|-----------|-------|---------------|
| K | 1.0 | Escala de la capacidad de carga tumoral |
| gamma | 1.0 | Atenuación de citotoxicidad por R, orden 1 |
| sigma | 0.1 | Influjo basal de células T |
| c | 0.5 | Reclutamiento inmune máximo |
| h | 0.5 | Semisaturación del reclutamiento |
| delta | 0.1 | Muerte basal de células T |
| kdeg | 0.1 | Degradación basal de R |
| kdrug | 0.5 | Eficacia sobre R (solo E3; en E1 u=0) |

## Parámetros inferidos (theta_bio), muestreados con semilla 42

| Parámetro | Rango uniforme |
|-----------|----------------|
| rho | [0.1, 0.5] |
| alpha | [0.1, 1.0] |
| beta | [0.01, 0.2] |
| mu | [0.01, 0.2] |

Cohorte: **32 pacientes virtuales** (`P000`–`P031`).

## Diseño factorial 4×4 = 16 escenarios

- Observaciones por paciente: 5, 10, 15, 20 — tiempos equiespaciados en
  [0, 30] (`np.linspace(0, 30, n_obs)`), interpolados desde la trayectoria
  limpia densa (301 puntos).
- Ruido: 0 %, 5 %, 10 %, 20 % — gaussiano, con desviación
  `ruido × escala`, donde escala = máximo de la trayectoria limpia de esa
  variable en ese paciente. Observaciones recortadas a ≥ 0.

## Archivos en `data/`

| Archivo | Contenido |
|---------|-----------|
| `ground_truth.csv` | 32 filas. Columnas: `patient_id, rho, alpha, beta, mu` |
| `trajectories_clean.csv` | 32 × 301 = 9 632 filas. `patient_id, t, T, E, R` (sin ruido) |
| `scenario_n{05,10,15,20}_noise{00,05,10,20}.csv` | 16 archivos, 32 pacientes × n_obs filas c/u. Columnas: `patient_id, t, T_obs, E_obs, R_obs, T_clean, E_clean, R_clean, noise_frac, n_obs` |
| `manifest.json` | Semilla, parámetros fijos, rangos, lista de escenarios y conteos |

**Regla de uso:** las columnas `*_clean` son solo para evaluación.
El entrenamiento de la BINN usa únicamente `t` y `*_obs`. Usar
`*_clean` como entrada de entrenamiento invalidaría E1.

## Requisitos

Ver `requirements.txt` (`numpy`, `pandas`, `scipy`). Torch no es
necesario para generar el dataset.
