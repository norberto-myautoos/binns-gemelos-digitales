#!/usr/bin/env bash
# E2 bloque 1 — profile likelihood completo.
# 8 pacientes x 4 escenarios = 32 unidades, 4 en paralelo.
# Cada unidad escribe en parts/<pid>_<scen>/; al final se fusionan los CSV.
set -u
cd "$(dirname "$0")"
PY=python
mkdir -p parts logs
PIDS="P000 P001 P002 P003 P004 P005 P006 P007"
SCENS="n10_noise00 n10_noise10 n20_noise00 n20_noise10"
run_one() {
  local pid="$1" scen="$2"
  local out="parts/${pid}_${scen}"
  if [ -f "$out/profile_summary.csv" ]; then echo "skip $pid $scen (ya hecho)"; return 0; fi
  mkdir -p "$out"
  $PY profile_likelihood.py --patients "$pid" --scenarios "$scen" --out-dir "$out" \
    > "logs/${pid}_${scen}.log" 2>&1
  echo "fin $pid $scen rc=$? $(date +%H:%M:%S)"
}
export -f run_one
export PY
START=$(date +%s)
for pid in $PIDS; do
  for scen in $SCENS; do
    run_one "$pid" "$scen" &
    while [ "$(jobs -r | wc -l)" -ge 4 ]; do wait -n; done
  done
done
wait
END=$(date +%s)
echo "TODAS LAS UNIDADES TERMINADAS en $((END-START))s"
$PY - <<'EOF'
import pandas as pd, glob, json, pathlib
parts = sorted(glob.glob("parts/*/profile_likelihood.csv"))
print("parts:", len(parts))
pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv("profile_likelihood.csv", index=False)
pd.concat([pd.read_csv(p) for p in sorted(glob.glob("parts/*/profile_summary.csv"))], ignore_index=True).to_csv("profile_summary.csv", index=False)
pd.concat([pd.read_csv(p) for p in sorted(glob.glob("parts/*/free_fit.csv"))], ignore_index=True).to_csv("free_fit.csv", index=False)
metas = [json.loads(pathlib.Path(p).read_text()) for p in sorted(glob.glob("parts/*/profile_run_meta.json"))]
tot = dict(n_units=len(metas), n_profile_fits=sum(m["n_profile_fits"] for m in metas),
           elapsed_s_total=sum(m["elapsed_s"] for m in metas),
           patients=sorted({p for m in metas for p in m["patients"]}),
           scenarios=sorted({s for m in metas for s in m["scenarios"]}))
pathlib.Path("profile_run_meta.json").write_text(json.dumps(tot, indent=2))
print(json.dumps(tot, indent=2))
EOF
