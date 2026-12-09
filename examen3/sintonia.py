"""Sintonía de x0, P0, Q y R con las semillas de DESARROLLO (101-105). La prueba (201-205) no se toca.

Usar la verdad de desarrollo para estimar Q y R es un ensayo de desarrollo permitido por la guía;
los filtros nunca reciben la verdad: solo las matrices resultantes.
"""
import sys
from pathlib import Path

import numpy as np

from filtros import leer_mediciones, leer_verdad, modelo_discreto

sys.stdout.reconfigure(encoding="utf-8")

DATOS = Path(__file__).resolve().parent / "datos"
DESARROLLO = range(101, 106)
SIGMA_QD0 = 3.0       # W: dispersión del error de balance del aire por parámetros ±10 % (ver diagnóstico)
SIGMA_QD_PASO = 0.02  # W por paso de 10 s: deriva lenta permitida


def _pares(escenario):
    for s in DESARROLLO:
        yield (leer_mediciones(DATOS / f"{escenario}_{s}_mediciones.csv"),
               leer_verdad(DATOS / f"{escenario}_{s}_verdad.csv")[0])


def estadistica_sensores():
    """Sesgo por semilla (media del residuo) y ruido por muestra (desv. dentro de la semilla)."""
    H3 = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 1]], float)
    sesgos, ruido = [], []
    for serie, xv in _pares("nominal"):
        r = serie.z - xv @ H3.T
        sesgos.append(np.nanmean(r, axis=0))
        ruido.append(np.nanvar(r - np.nanmean(r, axis=0), axis=0))
    sesgos = np.array(sesgos)
    return sesgos, np.mean(ruido, axis=0)


def q_empirica(puerta_conocida=True):
    """Covarianza del residuo de predicción a un paso con el modelo nominal."""
    mod = modelo_discreto("3")
    W = []
    for serie, xv in _pares("nominal"):
        for k in range(len(xv) - 1):
            m = mod.modo(serie.puerta[k]) if puerta_conocida else 0
            W.append(xv[k + 1] - mod.F[m] @ xv[k] - mod.B[m] @ serie.u[k])
    W = np.array(W)
    return np.cov(W.T), W


def sintonia(variante="3", puerta_conocida=True):
    sesgos, ruido = estadistica_sensores()
    # uniforme ±0.3 °C (separata); si la dispersión observada en desarrollo es mayor (la NTC
    # reconstruida con β y R25 nominales hereda su tolerancia), se usa la observada.
    var_sesgo = np.maximum(0.6 ** 2 / 12, np.var(sesgos, axis=0, ddof=1))
    Q3, _ = q_empirica(puerta_conocida)
    if variante == "3":
        R = np.diag(ruido + var_sesgo)                     # sesgo tratado como ruido
        Q = Q3
    elif variante == "5" or variante == "6":
        # Sesgo común del aire = media de los sesgos RTD y NTC; la diferencia individual queda en R.
        R = np.diag(ruido + np.array([var_sesgo[0] / 2, var_sesgo[1] / 2, 0.0]))
        n = int(variante)
        Q = np.zeros((n, n))
        Q[:3, :3] = Q3
        Q[3, 3] = Q[4, 4] = 1e-10                           # sesgos constantes (casi sin deriva)
        if n == 6:
            Q[5, 5] = SIGMA_QD_PASO ** 2                    # perturbación de calor: caminata lenta
    return {"R": R, "Q": Q, "ruido": ruido, "var_sesgo": var_sesgo, "sesgos_dev": sesgos}


def inicial(serie, variante, R, sigma_producto=2.0):
    """x0 y P0 solo con información disponible: primera medición y conocimiento del setpoint."""
    z0 = serie.z[0]
    ta = np.nanmean(z0[:2])
    var_ta = 0.25 * (R[0, 0] + R[1, 1])
    x0 = np.array([ta, ta, z0[2]])                          # producto: se supone cerca del aire
    P0 = np.diag([var_ta, sigma_producto ** 2, R[2, 2]])
    if variante in ("5", "6"):
        n = int(variante)
        vs = 0.6 ** 2 / 12
        x0 = np.r_[x0, np.zeros(n - 3)]
        P = np.zeros((n, n))
        P[:3, :3] = np.diag([var_ta, sigma_producto ** 2, 0.04])
        P[3, 3], P[4, 4] = vs / 2, vs
        if n == 6:
            P[5, 5] = SIGMA_QD0 ** 2
        P0 = P
    return x0, P0


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    sesgos, ruido = estadistica_sensores()
    print("Sesgo por semilla [RTD, NTC, pared] (°C):\n", sesgos)
    print("Desv. del ruido por muestra (°C):", np.sqrt(ruido))
    for pc in (True, False):
        Q, W = q_empirica(pc)
        print(f"Q empírica (puerta {'conocida' if pc else 'oculta'}): desv =", np.sqrt(np.diag(Q)),
              " corr Ta-Tw =", round(Q[0, 2] / np.sqrt(Q[0, 0] * Q[2, 2]), 3))
