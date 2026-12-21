#!/usr/bin/env python3
"""Agregación de la repetición de H3 con la física corregida.

Lee los metrics.json ya generados en runs/ (no re-entrena) y produce:
 - h3_<tag>_per_patient.csv  (un fila por trabajo x parámetro)
 - h3_<tag>_per_scenario.csv (R²/NMAE/SMAPE/MAE/GSI por escenario x variante)
 - h3_<tag>_distance.csv     (distancia recorrida por theta desde su inicio)
 - h3_<tag>_gradients.csv    (normas de gradiente por época, corridas grad)
 - h3_<tag>_comparison.csv   (rota vs. correcta, por escenario x variante)

Uso: python analyze_h3.py [--tag pilot] [--merge rest]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parent.parent.parent  # binns-v1/
BINN_DIR = ROOT / "binn"
sys.path.insert(0, str(BINN_DIR))
sys.path.insert(0, str(BINN_DIR / "models"))
from models.binn_ensemble import (  # noqa: E402
    THETA_NAMES, THETA_INIT, gsi_from_param_metrics, nmae, r2_score, smape,
)

FAILURE_DIR = ROOT / "e2" / "failure"
RANGES = {"rho": 0.4, "alpha": 0.9, "beta": 0.19, "mu": 0.19}


def load_records(tag):
    recs = []
    for path in sorted(glob.glob(str(HERE / "runs" / "*" / "*" / "*" / "metrics.json"))):
        r = json.loads(Path(path).read_text())
        recs.append(r)
    return recs


def aggregate(records, out_prefix):
    ctrl = [r for r in records if r["variant"] in ("trueinit", "infinit")]
    flat = []
    for r in ctrl:
        for param in THETA_NAMES:
            flat.append(dict(patient=r["patient"], scenario=r["scenario"],
                             variant=r["variant"], param=param,
                             true=r["theta_true"][param],
                             pred=r["theta_mean"][param],
                             pred_std=r["theta_std"][param],
                             rmse_dense=r.get("rmse_dense_vs_clean"),
                             rmse_traj=r["rmse_traj_vs_clean"],
                             loss_phys_final=float(np.mean(
                                 [lg["loss_phys"] for lg in r["train_logs"]]))
                             if r.get("train_logs") else np.nan,
                             loss_data_final=float(np.mean(
                                 [lg["loss_data"] for lg in r["train_logs"]]))
                             if r.get("train_logs") else np.nan))
    flat_df = pd.DataFrame(flat)
    flat_df.to_csv(HERE / f"{out_prefix}_per_patient.csv", index=False)
    agg = []
    for (sc, var), grp in flat_df.groupby(["scenario", "variant"]):
        recs = [r for r in ctrl if r["scenario"] == sc and r["variant"] == var]
        metrics = []
        row = dict(scenario=sc, variant=var, n=len(recs))
        for param in THETA_NAMES:
            tv = grp[grp.param == param]["true"].to_numpy(float)
            pv = grp[grp.param == param]["pred"].to_numpy(float)
            m = dict(r2=float(r2_score(tv, pv)), nmae=float(nmae(tv, pv)),
                     smape=float(smape(tv, pv)),
                     mae=float(np.mean(np.abs(tv - pv))))
            metrics.append(m)
            for k, v in m.items():
                row[f"{param}_{k}"] = v
            row[f"{param}_pred_mean"] = float(np.mean(pv))
            row[f"{param}_pred_std"] = float(np.std(pv))
        row["gsi"] = float(gsi_from_param_metrics(metrics))
        row["rmse_dense_mean"] = float(np.nanmean(
            [r.get("rmse_dense_vs_clean") or np.nan for r in recs]))
        row["rmse_traj_mean"] = float(np.mean(
            [r["rmse_traj_vs_clean"] for r in recs]))
        row["loss_phys_final_mean"] = float(np.nanmean(
            grp.groupby("patient")["loss_phys_final"].first()))
        row["loss_data_final_mean"] = float(np.nanmean(
            grp.groupby("patient")["loss_data_final"].first()))
        agg.append(row)
    agg_df = pd.DataFrame(agg)
    agg_df.to_csv(HERE / f"{out_prefix}_per_scenario.csv", index=False)
    # distancia recorrida desde el inicio
    rows = []
    for r in ctrl:
        init = r["theta_init_per_member"][0]
        fin = r["theta_mean"]
        d_raw = float(np.sqrt(sum((fin[k] - init[k]) ** 2 for k in THETA_NAMES)))
        d_norm = float(np.sqrt(sum(((fin[k] - init[k]) / RANGES[k]) ** 2
                                   for k in THETA_NAMES)))
        row = dict(patient=r["patient"], scenario=r["scenario"],
                   variant=r["variant"], dist_raw=d_raw, dist_norm=d_norm,
                   rmse_dense=r.get("rmse_dense_vs_clean"))
        for k in THETA_NAMES:
            row[f"init_{k}"] = float(init[k])
            row[f"final_{k}"] = float(fin[k])
            row[f"true_{k}"] = float(r["theta_true"][k])
            row[f"delta_{k}"] = float(fin[k] - init[k])
        rows.append(row)
    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(HERE / f"{out_prefix}_distance.csv", index=False)
    # gradientes (corridas grad_lam*, 1 miembro)
    gframes = []
    for path in sorted(glob.glob(str(HERE / "runs" / "grad_lam*" / "*" / "gradients.csv"))):
        g = pd.read_csv(path)
        g["lam"] = float(Path(path).parts[-3].replace("grad_lam", ""))
        gframes.append(g)
    if gframes:
        gdf = pd.concat(gframes, ignore_index=True)
        gdf.to_csv(HERE / f"{out_prefix}_gradients.csv", index=False)
    else:
        gdf = pd.DataFrame()
    return flat_df, agg_df, dist_df, gdf


def comparison(agg_df, dist_df, gdf):
    """Tabla rota vs. correcta para trueinit (n10 ruido 0 %) e infinit,
    gradientes y distancia media. La parte 'rota' sale de
    e2/failure/failure_summary.csv, failure_aggregate.csv y runs/H3."""
    rows = []
    old = pd.read_csv(FAILURE_DIR / "failure_summary.csv")
    old_agg = pd.read_csv(FAILURE_DIR / "failure_aggregate.csv")
    for var, old_exp in [("trueinit", "H3_trueinit"), ("infinit", "H3_infinit")]:
        o_rows = old_agg[old_agg.exp == f"{old_exp}|scenario_n10_noise00|lam1.0|{var}"]
        n = agg_df[(agg_df.scenario == "scenario_n10_noise00")
                   & (agg_df.variant == var)]
        if len(o_rows) and len(n):
            n = n.iloc[0]
            for param in THETA_NAMES:
                o = o_rows[o_rows.param == param].iloc[0]
                rows.append(dict(variant=var, scenario="scenario_n10_noise00",
                                 param=param,
                                 r2_rota=float(o["r2"]),
                                 r2_correcta=float(n[f"{param}_r2"]),
                                 mae_rota=float(o["mae"]),
                                 mae_correcta=float(n[f"{param}_mae"]),
                                 pred_mean_rota=float(o["pred_mean"]),
                                 pred_mean_correcta=float(n[f"{param}_pred_mean"])))
    comp = pd.DataFrame(rows)
    # distancia media rota: de failure_summary (init conocido)
    for var, old_exp, init_mode in [("trueinit", "H3_trueinit", "true"),
                                    ("infinit", "H3_infinit", "inferred")]:
        o = old[old.exp == old_exp]
        dists = []
        for (pat,), grp in o.groupby(["patient"]):
            init = {r.param: r.true for r in grp.itertuples()} if init_mode == "true" \
                else {r.param: None for r in grp.itertuples()}
            if init_mode == "inferred":
                # inferido E1: se lee del ground truth de E1 no; se usa
                # theta_init_per_member del metrics.json original
                m = json.loads((FAILURE_DIR / "runs" / "H3" / var /
                                pat / "metrics.json").read_text())
                init = m["theta_init_per_member"][0]
            fin = {r.param: r.pred for r in grp.itertuples()}
            dists.append(float(np.sqrt(sum((fin[k] - init[k]) ** 2
                                           for k in THETA_NAMES))))
        n_dist = dist_df[(dist_df.scenario == "scenario_n10_noise00")
                         & (dist_df.variant == var)]["dist_raw"]
        comp = pd.concat([comp, pd.DataFrame([dict(
            variant=var, scenario="scenario_n10_noise00", param="DISTANCIA",
            r2_rota=np.nan, r2_correcta=np.nan,
            mae_rota=float(np.mean(dists)), mae_correcta=float(n_dist.mean()),
            pred_mean_rota=np.nan, pred_mean_correcta=np.nan)])],
            ignore_index=True)
    comp.to_csv(HERE / "h3_comparison.csv", index=False)
    return comp


def grad_comparison(gdf):
    """Mediana de gradientes por época y lambda, rota vs. correcta."""
    rows = []
    for lam, tag in [(1.0, "grad_lam1.0"), (10.0, "grad_lam10.0")]:
        old = pd.concat([pd.read_csv(f) for f in
                         glob.glob(str(FAILURE_DIR / "runs" / "H3" / tag / "*" / "gradients.csv"))])
        new = gdf[gdf.lam == lam] if len(gdf) else pd.DataFrame()
        for epoch in sorted(old.epoch.unique()):
            o = old[old.epoch == epoch]
            rows.append(dict(lam=lam, epoch=int(epoch),
                             grad_theta_raw_rota=float(o.grad_theta_raw_l2.median()),
                             grad_theta_raw_correcta=float(
                                 new[new.epoch == epoch].grad_theta_raw_l2.median())
                             if len(new) and len(new[new.epoch == epoch]) else np.nan,
                             grad_net_rota=float(o.grad_net_l2.median()),
                             grad_net_correcta=float(
                                 new[new.epoch == epoch].grad_net_l2.median())
                             if len(new) and len(new[new.epoch == epoch]) else np.nan,
                             loss_phys_rota=float(o.loss_phys.median()),
                             loss_phys_correcta=float(
                                 new[new.epoch == epoch].loss_phys.median())
                             if len(new) and len(new[new.epoch == epoch]) else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "h3_grad_comparison.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()
    records = load_records(args.tag)
    print(f"Registros leídos: {len(records)}")
    flat_df, agg_df, dist_df, gdf = aggregate(records, f"h3_{args.tag}")
    print(agg_df.to_string(index=False))
    print("\nDistancia media por escenario x variante:")
    print(dist_df.groupby(["scenario", "variant"])[
        ["dist_raw", "dist_norm"]].mean().round(3).to_string())
    comp = comparison(agg_df, dist_df, gdf)
    print("\nComparación rota vs. correcta (n10 ruido 0 %):")
    print(comp.to_string(index=False))
    if len(gdf):
        gc = grad_comparison(gdf)
        print("\nGradientes (mediana P000-P002):")
        print(gc.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
