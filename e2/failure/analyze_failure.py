"""Aggregate e2/failure results into report tables. Run from e2/failure/."""
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(".")
SUM = pd.read_csv(ROOT / "failure_summary.csv")
RANGE = {"rho": 0.4, "alpha": 0.9, "beta": 0.19, "mu": 0.19}
CENTER = {"rho": 0.3, "alpha": 0.5, "beta": 0.1, "mu": 0.1}

def metrics_for(exp, variant=None, scenario=None):
    d = SUM[SUM.exp == exp]
    if variant is not None:
        d = d[d.variant == variant]
    if scenario is not None:
        d = d[d.scenario == scenario]
    return d

def per_param_table(d, label):
    print(f"\n### {label}  (n_patients={d.patient.nunique()}, scenarios={sorted(d.scenario.unique())})")
    for p, g in d.groupby("param"):
        tv, pv = g["true"].values, g["pred"].values
        r2 = 1 - np.sum((tv - pv) ** 2) / np.sum((tv - tv.mean()) ** 2)
        print(f"  {p:6s} R2={r2:+.3f}  MAE={np.mean(np.abs(tv-pv)):.3f}  NMAE={np.mean(np.abs(tv-pv))/RANGE[p]:.3f}  "
              f"pred_mean={pv.mean():.3f} pred_std={pv.std():.3f} true_mean={tv.mean():.3f} true_std={tv.std():.3f}")
    print(f"  rmse_dense mean={d.groupby(['patient','scenario'])['rmse_dense'].first().mean():.4f}")

# ---------- H2 ----------
print("=" * 70 + "\nH2 lambda_phys sweep")
for lam in [0.0, 0.1, 1.0, 10.0, 100.0]:
    for sc in ["scenario_n10_noise00", "scenario_n10_noise10"]:
        per_param_table(metrics_for("H2_lambda", f"lam{lam}", sc), f"lam={lam} {sc}")

# ---------- H3 gradients ----------
print("\n" + "=" * 70 + "\nH3 gradients (median over P000-P002, single member)")
for lam_dir in ["grad_lam1.0", "grad_lam10.0"]:
    rows = []
    for f in sorted((ROOT / "runs/H3" / lam_dir).rglob("gradients.csv")):
        rows.append(pd.read_csv(f))
    g = pd.concat(rows)
    print(f"\n-- {lam_dir} --")
    for ep in [1, 2, 5, 10, 50, 100, 250, 500]:
        gg = g[g.epoch == ep]
        if len(gg) == 0:
            continue
        print(f"  epoch {ep:3d}: grad_theta_raw_L2={gg.grad_theta_raw_l2.median():.5f} "
              f"grad_theta_L2={gg.grad_theta_l2.median():.5f} grad_net_L2={gg.grad_net_l2.median():.4f} "
              f"ratio net/theta_raw={gg.grad_net_l2.median()/gg.grad_theta_raw_l2.median():.0f}x "
              f"loss_data={gg.loss_data.median():.4f} loss_phys={gg.loss_phys.median():.4f}")

# ---------- H3 true-init / inferred-init: distance travelled ----------
print("\n" + "=" * 70 + "\nH3 init control: distance travelled from init (n10 noise00, P000-P007)")
gt = pd.read_csv("../../dataset/data/ground_truth.csv").set_index("patient_id")
e1 = pd.read_csv("../../binn/results/e1/e1_per_patient.csv")
e1a_long = e1[(e1.variant == "A") & (e1.scenario == "scenario_n10_noise00")]
e1a = e1a_long.pivot(index="patient", columns="param", values="pred")

def dist(df, init_fn):
    ds = []
    for (pat), g in df.groupby("patient"):
        init = init_fn(pat)
        fin = {p: g[g.param == p]["pred"].values[0] for p in RANGE}
        d = np.sqrt(sum((fin[p] - init[p]) ** 2 for p in RANGE))
        dn = np.sqrt(sum(((fin[p] - init[p]) / RANGE[p]) ** 2 for p in RANGE))
        ds.append((pat, d, dn, fin))
    return ds

base = metrics_for("H2_lambda", "lam1.0", "scenario_n10_noise00")
for pat, d, dn, fin in dist(base, lambda p: CENTER):
    print(f"  center-init {pat}: dist={d:.3f} dist_norm={dn:.3f} final rho={fin['rho']:.3f} alpha={fin['alpha']:.3f} beta={fin['beta']:.3f} mu={fin['mu']:.3f} true rho={gt.loc[pat,'rho']:.3f}")

ti = metrics_for("H3_trueinit")
for pat, d, dn, fin in dist(ti, lambda p: {k: float(gt.loc[p, k]) for k in RANGE}):
    print(f"  TRUE-init   {pat}: dist={d:.3f} dist_norm={dn:.3f} final rho={fin['rho']:.3f} alpha={fin['alpha']:.3f} beta={fin['beta']:.3f} mu={fin['mu']:.3f} true rho={gt.loc[pat,'rho']:.3f} alpha={gt.loc[pat,'alpha']:.3f} beta={gt.loc[pat,'beta']:.3f} mu={gt.loc[pat,'mu']:.3f}")

ii = metrics_for("H3_infinit")
for pat, d, dn, fin in dist(ii, lambda p: {k: float(e1a.loc[p, k]) for k in RANGE}):
    print(f"  INFERRED-init {pat}: dist={d:.3f} dist_norm={dn:.3f} final rho={fin['rho']:.3f} alpha={fin['alpha']:.3f} beta={fin['beta']:.3f} mu={fin['mu']:.3f}")
per_param_table(ti, "H3 true-init (control, n10 noise00)")
per_param_table(ii, "H3 inferred-init (n10 noise00)")

# ---------- H4 frozen theta ----------
print("\n" + "=" * 70 + "\nH4 frozen theta: final losses from train_logs")
def final_losses(exp, variant):
    rows = []
    for f in sorted((ROOT / "runs" / exp / variant).rglob("metrics.json")):
        d = json.loads(f.read_text())
        logs = d["train_logs"]
        rows.append(dict(exp=exp, variant=variant, patient=d["patient"], scenario=d["scenario"],
                         loss_data=np.mean([l["loss_data"] for l in logs]),
                         loss_phys=np.mean([l["loss_phys"] for l in logs]),
                         rmse_dense=d["rmse_dense_vs_clean"]))
    return pd.DataFrame(rows)

for variant in ["frozen_true", "frozen_inferred", "frozen_center"]:
    df = final_losses("H4", variant)
    print(f"\n-- H4 {variant} --")
    for sc, g in df.groupby("scenario"):
        print(f"  {sc}: n={len(g)} rmse_dense={g.rmse_dense.mean():.4f} (std {g.rmse_dense.std():.4f}) "
              f"loss_data_final={g.loss_data.mean():.5f} loss_phys_final={g.loss_phys.mean():.5f}")
    # also free baseline (H2 lam1.0) for same patients/scenarios
df_free = final_losses("H2", "lam1.0")
print("\n-- H2 lam1.0 (free theta, same config, for comparison) --")
for sc, g in df_free.groupby("scenario"):
    print(f"  {sc}: n={len(g)} rmse_dense={g.rmse_dense.mean():.4f} loss_data_final={g.loss_data.mean():.5f} loss_phys_final={g.loss_phys.mean():.5f}")
# per-patient H4 table (n10 noise00)
for variant in ["frozen_true", "frozen_inferred", "frozen_center"]:
    df = final_losses("H4", variant)
    g = df[df.scenario == "scenario_n10_noise00"].sort_values("patient")
    print(f"  {variant} n10/0% rmse_dense by patient: " + ", ".join(f"{r.patient}:{r.rmse_dense:.3f}" for r in g.itertuples()))

# ---------- H5 mu fixed ----------
print("\n" + "=" * 70 + "\nH5 mu fixed at true value")
h5 = metrics_for("H5_mu_fixed")
for sc in sorted(h5.scenario.unique()):
    per_param_table(h5[h5.scenario == sc], f"H5 mu_fixed {sc}")
    per_param_table(base if sc == "scenario_n10_noise00" else metrics_for("H2_lambda", "lam1.0", sc),
                    f"control free-theta lam1.0 {sc}")

# ---------- H1 landscape summary ----------
print("\n" + "=" * 70 + "\nH1 landscape (from h1_landscape.csv)")
land = pd.read_csv(ROOT / "h1_landscape.csv")
print(land.groupby(["noise", "kind", "s"]).agg(sse=("sse_obs", "mean"), rmse=("rmse_dense", "mean")).round(4).to_string())
print("\nH1 GN Hessian (from h1_hessian_gn.csv)")
h = pd.read_csv(ROOT / "h1_hessian_gn.csv")
print(h.describe().round(4).to_string())
print("median eig_min/eig_max/cond:", h.eig_min.median(), h.eig_max.median(), h.cond.median())
print("median |v_min| components:", h[["vmin_rho", "vmin_alpha", "vmin_beta", "vmin_mu"]].median().round(2).to_dict())
print("median sensitivities:", h[["sens_rho", "sens_alpha", "sens_beta", "sens_mu"]].median().round(2).to_dict())
