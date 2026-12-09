"""Modelo térmico del congelador (separata SAM 2026-2), común a los exámenes 2 y 3.

Estados x = [Ta, Tp, Tw] (aire, producto, pared) en °C.
Entradas u = [qc, Te] (extracción térmica en W, temperatura ambiente en °C).
Puerta d ∈ {0, 1} (cerrada / abierta).
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class Parametros:
    Ca: float = 6000.0      # J/K, aire
    Cp: float = 60000.0     # J/K, producto
    Cw: float = 30000.0     # J/K, pared
    Gaw: float = 8.0        # W/K, aire-pared
    Gap: float = 3.0        # W/K, aire-producto
    Gwe: float = 0.8        # W/K, pared-ambiente
    Gs: float = 0.15        # W/K, sello
    Gd: float = 12.0        # W/K, adicional con puerta abierta
    Te: float = 25.0        # °C, ambiente nominal
    q_on: float = 250.0     # W térmicos con extracción encendida

    def escalar(self, **factores):
        return replace(self, **{k: getattr(self, k) * v for k, v in factores.items()})


NOMINAL = Parametros()
X0 = np.array([-25.0, -25.0, -20.45])
H = np.array([[1.0, 0.0, 0.0],      # RTD aire
              [1.0, 0.0, 0.0],      # NTC aire
              [0.0, 0.0, 1.0]])     # pared
CONSIGNA, BANDA = -25.0, (-26.0, -24.0)
RANGO_PRODUCTO = (-50.0, -15.0)


def matrices(p: Parametros = NOMINAL, d: float = 0.0):
    """A(d), B(d) continuas: ẋ = A x + B u, u = [qc, Te]."""
    g = p.Gs + p.Gd * d
    A = np.array([
        [-(p.Gaw + p.Gap + g) / p.Ca, p.Gap / p.Ca, p.Gaw / p.Ca],
        [p.Gap / p.Cp, -p.Gap / p.Cp, 0.0],
        [p.Gaw / p.Cw, 0.0, -(p.Gwe + p.Gaw) / p.Cw],
    ])
    B = np.array([
        [-1.0 / p.Ca, g / p.Ca],
        [0.0, 0.0],
        [0.0, p.Gwe / p.Cw],
    ])
    return A, B


def discretizar(A, B, dt):
    """F = e^{AΔt}, BΔ = ∫0^Δt e^{Aτ} B dτ con la exponencial de la matriz aumentada.

    No requiere que A sea invertible (Van Loan / bloque aumentado).
    """
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def derivada(x, u, p: Parametros = NOMINAL, d: float = 0.0):
    A, B = matrices(p, d)
    return A @ x + B @ u


def rk4(x, u, dt, p: Parametros = NOMINAL, d: float = 0.0):
    f = lambda xx: derivada(xx, u, p, d)
    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    return x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def observabilidad(F, Hm):
    """Matriz de observabilidad discreta, su rango y número de condición."""
    n = F.shape[0]
    O = np.vstack([Hm @ np.linalg.matrix_power(F, k) for k in range(n)])
    s = np.linalg.svd(O, compute_uv=False)
    return O, int(np.sum(s > 1e-12 * s[0])), s[0] / s[-1]
