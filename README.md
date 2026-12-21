# BINNs — Gemelos digitales oncológicos: la BINN ajusta la trayectoria, pero no identifica el mecanismo

Código, datos sintéticos e informes del artículo «La BINN ajusta la trayectoria,
pero no identifica el mecanismo» (resultado negativo con mecanismo explicado en
gemelos digitales oncológicos basados en redes neuronales informadas por la
biología, BINNs), enviado a *Computación y Sistemas* (CIC-IPN).
[enlace/DOI del artículo — pendiente]

**Autor único:** Norberto Bravo Tadeo — Instituto Tecnológico Superior de
Uruapan, Tecnológico Nacional de México (TecNM Campus Uruapan), Ingeniería en
Sistemas Computacionales, Carretera Uruapan-Carapan No. 5555, Col. La Basilia,
C.P. 60015, Uruapan, Michoacán, México.
Correo de correspondencia: BATN021022@itsuruapan.edu.mx

## Resultado principal

Una BINN conjunta ajusta bien las trayectorias tumor–inmunidad–resistencia,
pero no recupera los parámetros del mecanismo (R² ≤ 0 en E1): la red compensa
cualquier θ equivocado y la pérdida conjunta casi no distingue el verdadero.
Separar el ajuste en dos etapas y fijar la condición inicial por construcción
rescata β (R² ≈ 0.95 sin ruido) y empata al ajuste ODE directo cuando el ruido
es ≥ 10 %, pero ρ, α y μ siguen sin identificarse con datos escasos y ruidosos.
Es decir: el valor de la red aparece con datos malos, no con datos perfectos.
El gemelo con θ inferido predice el efecto contrafactual sobre la resistencia
R (error relativo en ΔR de 2.7 % sin ruido y 8.3 % con ruido del 10 %).

**Ningún dato es real ni clínico:** todo es sintético, generado con el sistema
de EDO del Documento Maestro v1.0 (`docs/`), 32 pacientes virtuales, semilla 42.

## Estructura

| Ruta | Contenido |
|---|---|
| `docs/documento-maestro-binns-gemelos-digitales-v1.0.md` | Diseño conceptual congelado (5 dic 2026): EDO, parámetros, GSI/RI, factorial 4×4 |
| `dataset/` | Generador del dataset sintético (`generate_synthetic.py`) y `data/` con `ground_truth.csv`, `trajectories_clean.csv` y los 16 escenarios (n = 5/10/15/20 × ruido 0/5/10/20 %) |
| `binn/` | Implementación de la BINN (`train.py`, `models/binn_ensemble.py` con el `physics_residual` corregido por componente), driver y agregados de E1 (`results/e1/`), calibración conformal y pilotos de UQ/causa raíz con sus informes |
| `E1_RESULTS.md`, `protocolo-e1.md` | Protocolo e informe completo de E1 |
| `E2_IDENTIFIABILITY.md` | Informe de identificabilidad (E2) |
| `e2/ode_baseline/`, `e2/profile/`, `e2/sampling/` | Baseline ODE directo, profile likelihood y diseño de muestreo |
| `e2/failure/` | Por qué falla la BINN (`WHY_BINN_FAILS.md`, hipótesis H1–H5) |
| `e2/twostage/` | Brazo en dos etapas (`TWO_STAGE.md`) |
| `e2/ic_construction/` | Condición inicial por construcción (`IC_CONSTRUCTION.md`) |
| `e2/physics_fix/` | Corrección del residual físico, barrido de λ (`PHYSICS_FIX_LAMBDA.md`), `verify_physics_fix.py` y repetición de H3 (`h3_repeat/H3_REPEAT.md`) |
| `e2/benchmark/` | Benchmarking formal de 5 métodos × 16 escenarios (`BENCHMARK.md`) y sus CSVs |
| `e3/` | Contrafactual E3 (`E3_RESULTS.md`) y sus CSVs |
| `articulo/figuras/` | Código que genera las Figuras 1–3 del artículo y los PNG resultantes |

Los archivos crudos por corrida individual (miles de CSV/JSON por trabajo y los
logs de ejecución) no se incluyen: los CSVs agregados por paciente/escenario de
cada carpeta bastan para verificar cada tabla y figura, y los drivers regeneran
las corridas.

## Qué CSV sostiene cada tabla y figura del artículo

| Elemento | Fuente |
|---|---|
| Tabla T1 (recuperación paramétrica sin ruido) | `e2/benchmark/benchmark_per_scenario.csv` (filas sin ruido) |
| Tabla T2 (GSI por escenario, 16 escenarios) | `e2/benchmark/benchmark_per_scenario.csv`, columna `gsi` |
| Tabla T3 (RI, Apéndice A) | `e2/benchmark/benchmark_ri.csv` |
| Tabla T4 (E3 contrafactual) | `e3/e3_per_patient.csv`, `e3/e3_ablation.csv`, `e3/e3_true_effect.csv` |
| Figura 1 (mapa de calor del GSI) | `e2/benchmark/benchmark_per_scenario.csv`, columna `gsi` |
| Figura 2 (R² de β frente al ruido) | `e2/benchmark/benchmark_per_scenario.csv`, parámetro β |
| Figura 3 (ΔR predicho vs. verdadero) | `e3/e3_per_patient.csv`, columnas `dR_final_pred` / `dR_final_true` |
| Resultados de E1 | `binn/results/e1/e1_per_patient.csv`, `binn/results/e1/e1_per_scenario.csv` |

## Cómo reproducir

Entorno usado: **Python 3.12.3**, PyTorch CPU. Semilla del dataset: **42**.

```bash
python3 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
# torch CPU (si pip trae la variante con CUDA):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Orden de los experimentos (cada informe `.md` detalla comandos, tiempos y
verificaciones; los tiempos son de CPU y algunos pasos tardan horas):

```bash
# 0. Dataset sintético (ya incluido en dataset/data/; regenera byte a byte)
cd dataset && python generate_synthetic.py --seed 42 && cd ..

# 1. Verificación del residual físico corregido (rápido, sin entrenar)
python e2/physics_fix/verify_physics_fix.py

# 2. E1 completo (1 024 ensembles; ver protocolo-e1.md y E1_RESULTS.md)
python binn/run_e1.py --workers 3
python binn/aggregate_e1.py

# 3. E2: baseline ODE, identificabilidad, mecanismo de fallo, dos etapas,
#    condición inicial, física corregida + λ, H3 y benchmarking formal
#    (drivers y análisis en cada subcarpeta de e2/; p. ej. el benchmarking:)
python e2/benchmark/benchmark_driver.py --part all --workers 4
python e2/benchmark/analyze_benchmark.py

# 4. E3 contrafactual (reutiliza el θ del benchmarking, no reentrena)
python e3/e3_counterfactual.py
python e3/analyze_e3.py

# 5. Figuras 1–3 del artículo, desde los CSVs agregados
python articulo/figuras/generar_figuras.py
```

## Declaración de uso de IA generativa

Se utilizó el asistente de IA generativa Muse (Meta) para redactar el borrador
del artículo y sus revisiones a partir de los informes de los experimentos,
generar las figuras desde los archivos CSV, y escribir y ejecutar el código de
los experimentos E1, E2 y E3 y de las verificaciones, siempre bajo la
dirección de Norberto Bravo Tadeo, quien definió el diseño (Documento Maestro
v1.0), tomó todas las decisiones de diseño y de publicación, revisó el
manuscrito completo y es responsable de su contenido. Todos los números del
artículo provienen de corridas ejecutadas y verificadas; ningún resultado fue
inventado por la IA. La IA no se usó para generar datos ni para sustituir la
revisión por pares ni la verificación de resultados. Todas las referencias se
verificaron manualmente.

## Cita sugerida

> Bravo Tadeo, N. (2026). La BINN ajusta la trayectoria, pero no identifica el
> mecanismo: resultado negativo con mecanismo explicado en gemelos digitales
> oncológicos. *Computación y Sistemas*. [enlace/DOI — pendiente]

## Licencia

MIT (ver `LICENSE`).
