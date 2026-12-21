#!/usr/bin/env python3
"""Genera las 3 figuras del artículo BINNs (resultado negativo, Maestro v1.0).

Solo usa valores medidos en los CSVs reales; no inventa ningún número.
Antes de guardar cada figura verifica los valores clave contra el borrador:
  - GSI B (ic_twostage_tnorm_mufix) n=10, ruido 0% = 0.700
  - GSI ODE directo (ode_direct) n=10, ruido 0% = 1.000
  - beta R2 B sin ruido (media sobre n=5/10/15/20) ~ 0.955
Si alguna verificación falla, el script se detiene sin guardar (no corrige a mano).

Datos:
  ../e2/benchmark/benchmark_per_scenario.csv
  ../e3/e3_per_patient.csv
Salidas (PNG, 200 dpi):
  fig1_gsi_heatmap.png, fig2_beta_r2.png, fig3_dr_pred_vs_true.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

BASE = os.path.dirname(os.path.abspath(__file__))
E2 = os.path.join(BASE, "..", "..", "e2", "benchmark", "benchmark_per_scenario.csv")
E3 = os.path.join(BASE, "..", "..", "e3", "e3_per_patient.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 200,
})

N_OBS = [5, 10, 15, 20]
NOISE = [0, 5, 10, 20]

# ---------------------------------------------------------------- datos E2
b = pd.read_csv(E2)

# GSI único por método+escenario: verificar que no varía dentro del grupo
gsi_spread = b.groupby(["method", "scenario"])["gsi"].agg(lambda s: s.max() - s.min())
assert (gsi_spread == 0).all(), f"GSI varía dentro de grupo: {gsi_spread[gsi_spread > 0]}"
print(f"[check] GSI constante dentro de cada grupo método+escenario "
      f"({b.groupby(['method', 'scenario']).ngroups} grupos, dispersión máx. 0.0)")

gsi1 = b.drop_duplicates(["method", "scenario"]).set_index(["method", "n_obs", "noise"])["gsi"]


def gsi_val(method, n, noise):
    return float(gsi1.loc[(method, n, noise)])


# Verificación contra el borrador (no corregir a mano si falla)
checks = [
    ("GSI B n=10 ruido 0%", gsi_val("ic_twostage_tnorm_mufix", 10, 0), 0.700),
    ("GSI ODE n=10 ruido 0%", gsi_val("ode_direct", 10, 0), 1.000),
]
for name, got, want in checks:
    ok = abs(got - want) < 0.005
    print(f"[check] {name}: CSV={got:.3f} borrador={want:.3f} -> {'OK' if ok else 'DISCREPANCIA'}")
    assert ok, f"{name}: {got} != {want}"

beta = b[b["param"] == "beta"]
beta_mean = beta.groupby(["method", "noise"])["r2"].mean()
b_beta0 = float(beta_mean.loc[("ic_twostage_tnorm_mufix", 0)])
print(f"[check] beta R2 B sin ruido (media n=5/10/15/20): {b_beta0:.4f} "
      f"(borrador ~0.955) -> {'OK' if abs(b_beta0 - 0.955) < 0.005 else 'DISCREPANCIA'}")
assert abs(b_beta0 - 0.955) < 0.005
print(f"[info] GSI medio B={b[b.method=='ic_twostage_tnorm_mufix']['gsi'].mean():.3f} "
      f"(borrador 0.549), ODE={b[b.method=='ode_direct']['gsi'].mean():.3f} (borrador 0.595)")

# ------------------------------------------------------------------ Fig. 1
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True,
                           constrained_layout=True)
norm = Normalize(vmin=0.0, vmax=1.0)
cmap = plt.get_cmap("viridis")
panels = [
    ("ic_twostage_tnorm_mufix", "B — two-stage-IC, μ fijado (candidato)"),
    ("ode_direct", "A — ODE directo"),
]
for ax, (method, title) in zip(axes, panels):
    mat = np.array([[gsi_val(method, n, nz) for n in N_OBS] for nz in NOISE])
    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
    ax.set_title(title, fontsize=12)
    ax.set_xticks(range(len(N_OBS)))
    ax.set_xticklabels([f"n = {n}" for n in N_OBS])
    ax.set_yticks(range(len(NOISE)))
    ax.set_yticklabels([f"{nz} %" for nz in NOISE])
    ax.set_xlabel("Observaciones por paciente")
    for i in range(len(NOISE)):
        for j in range(len(N_OBS)):
            v = mat[i, j]
            # texto legible según luminosidad del fondo
            color = "white" if v < 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=color, fontsize=11, fontweight="bold")
    # cruce entre 5% y 10% de ruido: línea entre la fila de 5% (i=1) y la de 10% (i=2)
    ax.axhline(1.5, color="red", linewidth=2.5, linestyle="--")
    ax.text(1.5, 1.5, "cruce entre 5 % y 10 %",
            color="red", fontsize=10, fontweight="bold",
            ha="center", va="bottom",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))
axes[0].set_ylabel("Ruido (%)")
fig.suptitle("Fig. 1 — GSI (índice de recuperación global, 0–1; mayor = mejor)",
             fontsize=13, fontweight="bold")
cbar = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
cbar.set_label("GSI", fontsize=11)
out1 = os.path.join(BASE, "fig1_gsi_heatmap.png")
fig.savefig(out1, dpi=200)
plt.close(fig)
print(f"[ok] {out1}")

# ------------------------------------------------------------------ Fig. 2
labels = {
    "ode_direct": "A — ODE directo",
    "ic_twostage_tnorm_mufix": "B — two-stage-IC, μ fijado",
    "ic_twostage_tnorm_free": "C — two-stage-IC, libre",
    "joint_physfix_lam1": "D — conjunta, λ = 1",
    "binn_joint_A_hist": "E — E1 histórica",
}
markers = {"ode_direct": "o", "ic_twostage_tnorm_mufix": "s",
           "ic_twostage_tnorm_free": "^", "joint_physfix_lam1": "D",
           "binn_joint_A_hist": "v"}
order = ["ode_direct", "ic_twostage_tnorm_mufix", "ic_twostage_tnorm_free",
         "joint_physfix_lam1", "binn_joint_A_hist"]

fig, ax = plt.subplots(figsize=(7.8, 5.2))
for m in order:
    y = [float(beta_mean.loc[(m, nz)]) for nz in NOISE]
    ax.plot(NOISE, y, marker=markers[m], linewidth=2, markersize=7, label=labels[m])
ax.axhline(0.9, color="gray", linestyle="--", linewidth=1.5)
ax.text(20, 0.92, "umbral pre-registrado R² = 0.9", ha="right", va="bottom",
        fontsize=10, color="gray")
ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_xlabel("Ruido (%)")
ax.set_ylabel("R² de β (media sobre n = 5/10/15/20, 32 pacientes)")
ax.set_xticks(NOISE)
ax.set_xticklabels(["0 %", "5 %", "10 %", "20 %"])
ax.set_ylim(-2.8, 1.1)
ax.set_title("Fig. 2 — R² de β frente al ruido: solo β es robusto sin ruido",
             fontsize=12, fontweight="bold")
ax.legend(loc="lower left", framealpha=0.95)
ax.grid(alpha=0.3)
fig.tight_layout()
out2 = os.path.join(BASE, "fig2_beta_r2.png")
fig.savefig(out2, dpi=200)
plt.close(fig)
print(f"[ok] {out2}")
print("[info] beta R2 (media sobre n_obs) por método y ruido:")
print(beta_mean.unstack().round(3).to_string())

# ------------------------------------------------------------------ Fig. 3
e = pd.read_csv(E3)
sub = e[(e["method"] == "B_twostageIC_mufix")
        & (e["variant"] == "inferred")
        & (e["intervention"] != "u0")].copy()
groups = {
    "Ruido 0 %": sub[sub["scenario"].isin(["scenario_n10_noise00", "scenario_n20_noise00"])],
    "Ruido 10 %": sub[sub["scenario"].isin(["scenario_n10_noise10", "scenario_n20_noise10"])],
}
stats = {}
for name, g in groups.items():
    r = float(np.corrcoef(g["dR_final_true"], g["dR_final_pred"])[0, 1])
    stats[name] = (len(g), r)
    print(f"[info] Fig. 3 {name}: n={len(g)} puntos, Pearson r={r:.4f}")

fig, ax = plt.subplots(figsize=(6.8, 6.2))
styles = {"Ruido 0 %": ("tab:blue", "o"), "Ruido 10 %": ("tab:orange", "s")}
lim = max(sub["dR_final_true"].max(), sub["dR_final_pred"].max()) * 1.05
ax.plot([0, lim], [0, lim], color="gray", linestyle=":", linewidth=1.5, label="y = x")
for name, g in groups.items():
    c, mk = styles[name]
    n, r = stats[name]
    ax.scatter(g["dR_final_true"], g["dR_final_pred"], s=28, alpha=0.55,
               color=c, marker=mk, label=f"{name} (n = {n}, r = {r:.3f})")
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_xlabel("ΔR_final verdadero")
ax.set_ylabel("ΔR_final predicho (B, variante inferred)")
ax.set_title("Fig. 3 — Efecto contrafactual sobre R: predicho vs. verdadero\n"
             "método B (two-stage-IC, μ fijado), intervenciones no nulas",
             fontsize=12, fontweight="bold")
ax.legend(loc="upper left", framealpha=0.95)
ax.grid(alpha=0.3)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
out3 = os.path.join(BASE, "fig3_dr_pred_vs_true.png")
fig.savefig(out3, dpi=200)
plt.close(fig)
print(f"[ok] {out3}")
print("Figuras generadas sin discrepancias con el borrador.")
