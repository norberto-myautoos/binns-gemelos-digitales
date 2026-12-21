#!/usr/bin/env python3
"""Condición inicial por construcción — BINNs / Gemelos Digitales.

Variante de la BINN mínima (binn/models/binn_ensemble.py) con la
condición inicial impuesta por construcción:

    y(t) = Y0 + t * net(t),   Y0 = (0.1, 0.2, 0.0) conocido.

Así y(0) = Y0 exactamente, sin término de pérdida que compita con los
datos (ROOT_CAUSE_FIX.md §7: la penalización con lambda_ic=10 bajaba
el error IC de 0.102 a 0.003 pero empeoraba el RMSE denso 0.031->0.071).

Decisión de implementación — salida LIBRE de net(t) (sin Softplus):
las tres variables son NO monótonas en los datos reales (medido en
trajectories_clean.csv, P000/P001): T sube a ~0.23 y cae a ~0.005,
E sube a ~1.8 y cae, R sube a ~0.17 y cae. Con Softplus, net(t) >= 0
y y(t) = Y0 + t*net(t) sería monótona creciente por componente: no
podría reproducir la caída de T, E ni R. Por eso net(t) tiene salida
lineal (sin activación final). Consecuencia documentada: y(t) puede
en principio tomar valores negativos; en la práctica la pérdida de
datos (observaciones >= 0) y la física la anclan, y se vigila en las
métricas (mínimo de la predicción densa por variable).

Derivada para la pérdida física (autograd, no a mano):
    dy/dt = net(t) + t * dnet/dt
porque y(t) = Y0 + t*net(t). Se obtiene automáticamente con
torch.autograd.grad sobre y(t) construido: forward usa
t = t_norm * T_MAX (diferenciable respecto a t_norm, que requiere
grad), así que dy/dt_norm incluye los dos términos y
dy/dt = dy/dt_norm / T_MAX es la derivada correcta. NO se debe usar
net'(t) directamente como dy/dt.

BUG ENCONTRADO EN LA BINN ORIGINAL — residual físico incorrecto
(verificado 6 dic 2026, ver IC_CONSTRUCTION.md §1.3):
binn/models/binn_ensemble.py::BINN.physics_residual usa
    torch.autograd.grad(y, t_norm, torch.ones_like(y))
que devuelve la SUMA de las tres derivadas (forma N×1), no la
derivada por componente: sum_j dy_j/dt. Al restar el RHS (N×3),
el resultado es [sum_j dy_j/dt − rhs_j] por componente, difundido.
Verificación con semilla 0: sum-grad [0.0496, ...] = 0.0212+0.0242+
0.0042 (componentes T, E, R). El residual físico de E1/E2 y de
WHY_BINN_FAILS.md NO era el residual ODE por componente, y en la
solución verdadera NO es cero (ver §1.3 para la magnitud medida).
Por eso TODAS las variantes de este experimento usan el residual
correcto por componente (tres llamadas a autograd, una por
componente, con vector base e_j), incluido el brazo control
BINN_FixedPhys (arquitectura original, física corregida, sin IC),
que separa el efecto de la IC del efecto de corregir la física.

Interfaz idéntica a BINN (forward(t_norm), physics_residual(t),
theta_values(), raw_theta entrenable), así que train.py::train_member
y train.py::evaluate_ensemble se reutilizan sin modificar train.py.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.binn_ensemble import (  # noqa: E402
    BINN, THETA_INIT, THETA_NAMES, T_MAX, FixedParams, ode_rhs,
)

Y0 = torch.tensor([0.1, 0.2, 0.0], dtype=torch.float32)


def physics_residual_correct(model, t):
    """Residual ODE por componente, correcto.

    t: tiempos sin normalizar. Devuelve (residual (N,3), y (N,3)).
    Para cada componente j, dy_j/dt se calcula con autograd y vector
    base e_j (NO torch.ones_like(y), que suma las tres derivadas).
    """
    t_norm = (t / T_MAX).reshape(-1, 1).requires_grad_(True)
    y = model.forward(t_norm)
    grads = []
    for j in range(3):
        e = torch.zeros_like(y)
        e[:, j] = 1.0
        g = torch.autograd.grad(y, t_norm, e, create_graph=True,
                                retain_graph=True)[0]
        grads.append(g)
    dy_dt = torch.cat(grads, dim=1) / T_MAX
    rhs = ode_rhs(y, model.theta, model.fixed, u=0.0)
    return dy_dt - rhs, y


class BINN_IC(nn.Module):
    """MLP t_norm -> y(t) = Y0 + t * net(t), theta_bio entrenable.

    Misma arquitectura que BINN (3x64, Tanh) salvo la salida de net,
    que es lineal (ver docstring del módulo: Softplus haría y(t)
    monótona creciente, incompatible con los datos). Física con el
    residual correcto por componente.
    """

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
        layers += [nn.Linear(hidden, 3)]  # salida LIBRE, sin Softplus
        self.net = nn.Sequential(*layers)
        self.register_buffer("y0", Y0.clone())
        init = theta_init or THETA_INIT
        self.theta_init = {k: float(init[k]) for k in THETA_NAMES}
        self.raw_theta = nn.Parameter(torch.tensor(
            [math.log(math.exp(self.theta_init[k]) - 1.0)
             for k in THETA_NAMES], dtype=torch.float32))

    @property
    def theta(self):
        vals = F.softplus(self.raw_theta)
        return {k: vals[i] for i, k in enumerate(THETA_NAMES)}

    def theta_values(self):
        return {k: float(v.detach()) for k, v in self.theta.items()}

    def forward(self, t_norm):
        """t_norm en [0, 1] (t / 30). y(0) = Y0 exacto por construcción."""
        t = t_norm * T_MAX
        return self.y0 + t * self.net(t_norm)

    def physics_residual(self, t):
        return physics_residual_correct(self, t)


class BINN_FixedPhys(BINN):
    """BINN original (Softplus) con el residual físico CORREGIDO.

    Brazo control: separa el efecto de corregir la física del efecto
    de la IC por construcción. Misma arquitectura y forward que BINN;
    solo cambia physics_residual (por componente, no la suma).
    """

    def physics_residual(self, t):
        return physics_residual_correct(self, t)


class BINN_IC_TN(BINN_IC):
    """Variante de condicionamiento: y(t) = Y0 + t_norm * net(t).

    Misma clase de funciones que y = Y0 + t*net(t) (net se reescala
    por 1/T_MAX: net_TN = T_MAX * net_t), así que la diferencia es
    SOLO de dinámica de optimización, no de representación. Con
    y = Y0 + t*net, dy/dt = net + t*net' y el término t*net' con
    t hasta 30 hace la pérdida física rígida (stiff): en el smoke
    test, la pérdida física inicial de un miembro fue 2505 y la
    conjunta divergió (loss_data 87-131 a 500 épocas). Con t_norm,
    dy/dt = (net + t_norm*net')/T_MAX y el factor de net' es
    t_norm/T_MAX <= 1/30 en vez de t <= 30: la rigidez baja ~900x.
    Brazo D/E del piloto: distingue "la IC por construcción falla"
    de "la IC con escala t entrena mal con lr 1e-3".
    """

    def forward(self, t_norm):
        """t_norm en [0, 1]. y(0) = Y0 exacto por construcción."""
        return self.y0 + t_norm * self.net(t_norm)
