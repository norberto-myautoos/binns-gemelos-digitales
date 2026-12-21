"""
BINN mínima — Gemelos Digitales Oncológicos (Maestro v1.0, E1).

Red MLP t -> [T, E, R] con parámetros biológicos entrenables
theta_bio = {rho, alpha, beta, mu} positivos vía Softplus.
El resto de parámetros son FIJOS (mismos valores que el dataset):
K=1.0, gamma=1.0, sigma=0.1, c=0.5, h=0.5, delta=0.1, kdeg=0.1,
kdrug=0.5, u(t)=0 en E1, t en [0, 30].

Pérdida = pérdida de datos + lambda_phys * pérdida física, con los
residuales ODE calculados con torch.autograd.grad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_MAX = 30.0

FIXED = {
    "K": 1.0, "gamma": 1.0, "sigma": 0.1, "c": 0.5, "h": 0.5,
    "delta": 0.1, "kdeg": 0.1, "kdrug": 0.5,
}
THETA_INIT = {"rho": 0.3, "alpha": 0.5, "beta": 0.1, "mu": 0.1}
THETA_NAMES = ["rho", "alpha", "beta", "mu"]
# Rangos de muestreo del dataset (ground truth) para la inicialización
# muestreada de theta (UQ_FIX, variante B). Muestreo log-uniforme:
# exp(uniforme(log(lo), log(hi))), adecuado para parámetros positivos
# que abarcan un orden de magnitud (beta, mu: 0.01-0.2).
THETA_RANGES = {"rho": (0.1, 0.5), "alpha": (0.1, 1.0),
                "beta": (0.01, 0.2), "mu": (0.01, 0.2)}


def sample_theta_init(rng):
    """Una inicialización de theta muestreada log-uniforme en
    THETA_RANGES, con un generador numpy ya sembrado (reproducible)."""
    out = {}
    for k in THETA_NAMES:
        lo, hi = THETA_RANGES[k]
        out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return out


def _inv_softplus(x: float) -> float:
    return math.log(math.exp(x) - 1.0)


@dataclass
class FixedParams:
    K: float = 1.0
    gamma: float = 1.0
    sigma: float = 0.1
    c: float = 0.5
    h: float = 0.5
    delta: float = 0.1
    kdeg: float = 0.1
    kdrug: float = 0.5

    def as_dict(self):
        return {k: getattr(self, k) for k in
                ["K", "gamma", "sigma", "c", "h", "delta", "kdeg", "kdrug"]}


def ode_rhs(y, theta, fixed: FixedParams, u: float = 0.0):
    """RHS del ODE en tensores torch. y: (..., 3), theta: dict de tensores."""
    T, E, R = y[..., 0], y[..., 1], y[..., 2]
    rho, alpha, beta, mu = (theta[k] for k in THETA_NAMES)
    dT = rho * T * (1 - T / fixed.K) - alpha * E * T / (1 + fixed.gamma * R)
    dE = (fixed.sigma + fixed.c * T * E / (fixed.h + T)
          - fixed.delta * E - mu * E * T)
    dR = beta * T - fixed.kdeg * R - fixed.kdrug * u * R
    return torch.stack([dT, dE, dR], dim=-1)


class BINN(nn.Module):
    """MLP t_norm -> [T, E, R] + theta_bio entrenable (Softplus)."""

    def __init__(self, hidden: int = 64, n_layers: int = 3,
                 fixed: FixedParams | None = None, seed: int = 0,
                 theta_init: dict | None = None):
        super().__init__()
        torch.manual_seed(seed)
        self.fixed = fixed or FixedParams()
        layers, d_in = [], 1
        for _ in range(n_layers):
            layers += [nn.Linear(d_in, hidden), nn.Tanh()]
            d_in = hidden
        layers += [nn.Linear(hidden, 3)]
        self.net = nn.Sequential(*layers)
        # theta en escala cruda (Softplus la hace positiva); por defecto
        # inicio en valores centrales de los rangos de muestreo del
        # dataset. Con theta_init se usa esa inicialización (p. ej.
        # muestreada log-uniforme, distinta por miembro, UQ_FIX B).
        init = theta_init or THETA_INIT
        self.theta_init = {k: float(init[k]) for k in THETA_NAMES}
        self.raw_theta = nn.Parameter(torch.tensor(
            [_inv_softplus(self.theta_init[k]) for k in THETA_NAMES],
            dtype=torch.float32))

    @property
    def theta(self):
        vals = F.softplus(self.raw_theta)
        return {k: vals[i] for i, k in enumerate(THETA_NAMES)}

    def theta_values(self):
        return {k: float(v.detach()) for k, v in self.theta.items()}

    def forward(self, t_norm):
        """t_norm en [0, 1] (t / 30). Salida Softplus -> T, E, R >= 0."""
        return F.softplus(self.net(t_norm))

    def physics_residual(self, t):
        """Residual ODE en tiempos t (sin normalizar, requiere grad).

        Devuelve (residual, predicción). dY/dt = (dY/dt_norm) / T_MAX.

        CORRECCIÓN (6 dic 2026, ver e2/physics_fix/PHYSICS_FIX_LAMBDA.md):
        la derivada debe calcularse POR COMPONENTE. La versión anterior
        usaba torch.autograd.grad(y, t_norm, torch.ones_like(y)), que
        devuelve la SUMA de las tres derivadas (forma N×1); al restar
        el RHS (N×3) el residual quedaba roto y penalizaba la solución
        verdadera (RMS 0.072 en vez de ~1e-4). Aquí cada componente j
        usa su vector base e_j, así que dy_dt[:, j] = dy_j/dt.
        """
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


class BINNEnsemble:
    """Deep Ensemble de N miembros con semillas distintas."""

    def __init__(self, n_members: int = 5, hidden: int = 64,
                 base_seed: int = 0, fixed: FixedParams | None = None,
                 theta_init_mode: str = "center", theta_init_seed: int = 42):
        if theta_init_mode == "sampled":
            rng = np.random.default_rng(theta_init_seed)
            theta_inits = [sample_theta_init(rng) for _ in range(n_members)]
        else:
            theta_inits = [None] * n_members
        self.members = [BINN(hidden=hidden, fixed=fixed,
                             seed=base_seed + i,
                             theta_init=theta_inits[i])
                        for i in range(n_members)]

    def predict(self, t_np):
        """Media y desviación estándar del ensemble en tiempos t_np."""
        t = torch.tensor(np.asarray(t_np, dtype=np.float32)).reshape(-1, 1)
        with torch.no_grad():
            preds = np.stack([
                m((t / T_MAX)).numpy() for m in self.members], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def theta_table(self):
        rows = []
        for i, m in enumerate(self.members):
            row = {"member": i}
            row.update(m.theta_values())
            rows.append(row)
        return rows


# ---------------------------------------------------------------------------
# Métricas (definiciones del Maestro v1.0 / protocolo E1)
# NMAE = MAE / rango (máx - mín) de los valores verdaderos.
# SMAPE en %, con denominador 0 -> término 0.
# ---------------------------------------------------------------------------
def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot


def nmae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = float(y_true.max() - y_true.min())
    if rng == 0:
        return float(np.mean(np.abs(y_true - y_pred)))
    return float(np.mean(np.abs(y_true - y_pred)) / rng)


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    terms = np.where(denom == 0, 0.0,
                     2.0 * np.abs(y_pred - y_true) / denom)
    return float(np.mean(terms) * 100.0)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def picp_mpiw(y_obs, y_mean, y_std, z: float = 1.96):
    """PICP y MPIW del intervalo del 95 % (media ± z·std), por variable."""
    lo, hi = y_mean - z * y_std, y_mean + z * y_std
    picp = ((y_obs >= lo) & (y_obs <= hi)).mean(axis=0)
    mpiw = (hi - lo).mean(axis=0)
    return picp, mpiw


def ece_gaussian(y_obs, y_mean, y_std):
    """ECE de regresión: cobertura empírica vs. nominal en niveles
    10 %..90 %, suponiendo gaussiana (media, std del ensemble).
    Devuelve el promedio absoluto de |cobertura - nivel|."""
    from scipy.stats import norm
    errs = []
    for level in np.arange(0.1, 1.0, 0.1):
        z = norm.ppf(0.5 + level / 2.0)
        lo, hi = y_mean - z * y_std, y_mean + z * y_std
        cov = ((y_obs >= lo) & (y_obs <= hi)).mean()
        errs.append(abs(cov - level))
    return float(np.mean(errs))


def gsi_from_param_metrics(metrics):
    """GSI por escenario (Maestro v1.0, exacto):
    score_p = (R²_p recortado a [0,1] + (1-NMAE_p) + (1-SMAPE_p/100)) / 3
    GSI = promedio_p(score_p). El resultado se recorta a [0, 1]."""
    scores = []
    for m in metrics:
        r2 = min(max(m["r2"], 0.0), 1.0)
        scores.append((r2 + (1 - m["nmae"]) + (1 - m["smape"] / 100.0)) / 3.0)
    return float(min(max(np.mean(scores), 0.0), 1.0))


def ri_from_r2(r2_at_0pct, r2_at_20pct):
    """RI por parámetro (Maestro v1.0, exacto):
    RI_p = promedio_n(R²_{p,n,20%} / R²_{p,n,0%}), recortado a [0, 1].
    Si R² a 0 % es <= 0, ese n se excluye (no definido)."""
    ratios = [a / b for a, b in zip(r2_at_20pct, r2_at_0pct) if b > 0]
    if not ratios:
        return float("nan")
    return float(min(max(np.mean(ratios), 0.0), 1.0))
