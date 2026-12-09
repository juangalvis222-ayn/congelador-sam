"""Calibración con baños virtuales (-40, -30, -20, -10 °C) y validación en baños distintos
(-35, -25, -15 °C). La validación nunca entra en el ajuste.

Modelo de baño: la temperatura del baño es T_b; el termómetro de referencia lee T_b + e_ref con
e_ref ~ N(0, 0.05 °C) COMÚN a todos los canales de la unidad en ese baño. Cada canal promedia
M_BANO muestras (ruido por muestra) con su sesgo y tolerancias propias de la unidad.

Corrección por canal (2 parámetros, mínimos cuadrados contra la referencia):
  - 'lineal':  T = a + b·T_rec                 (RTD: equivalente exacto a ajustar R0 y α)
  - 'inversa': 1/T_K = a + b/T_rec,K           (NTC: equivalente a ajustar R25 y β)
"""
import numpy as np

import medicion as med

BANOS_CAL = np.array([-40.0, -30.0, -20.0, -10.0])
BANOS_VAL = np.array([-35.0, -25.0, -15.0])
M_BANO = 30            # muestras promediadas por baño (5 min a 10 s)
SIGMA_REF = 0.05       # °C, error del termómetro de referencia (común por baño)
K0 = 273.15


def lecturas_bano(rng, sens, temps, m=M_BANO, sigma_ref=SIGMA_REF, k_ruido=1.0):
    """Lecturas promedio por canal en cada baño. Devuelve Tref (nb,N) y dict canal -> (nb,N).
    sigma_ref y k_ruido permiten aislar el error de modelo (ambos en 0)."""
    N = sens["R0"].size
    temps = np.asarray(temps, float)
    eref = rng.normal(0.0, 1.0, (temps.size, N)) * sigma_ref
    lect = {c: np.empty((temps.size, N)) for c in med.CANALES}
    s = sens["sesgo"]
    col = lambda v: np.asarray(v)[:, None]
    for j, T in enumerate(temps):
        eps = rng.standard_normal((3, N, m)) * k_ruido
        TT = np.full((N, m), T)
        lect["rtd"][j] = med.medir_resistivo(TT, "rtd", R0=col(sens["R0"]), alfa=col(sens["alfa"]),
                                             sesgo=col(s[:, 0]), ruido=med.SIGMA["rtd"] * eps[0]).mean(1)
        lect["ntc"][j] = med.medir_resistivo(TT, "ntc", R25=col(sens["R25"]), beta=col(sens["beta"]),
                                             sesgo=col(s[:, 1]), ruido=med.SIGMA["ntc"] * eps[1]).mean(1)
        lect["pared"][j] = med.medir_pared(TT, col(s[:, 2]), med.SIGMA["pared"] * eps[2]).mean(1)
    return temps[:, None] + eref, lect


def _ajuste(x, y):
    """Recta y = a + b x por mínimos cuadrados, vectorizada en la 2.ª dimensión (nb, N)."""
    xm, ym = x.mean(0), y.mean(0)
    b = ((x - xm) * (y - ym)).sum(0) / ((x - xm) ** 2).sum(0)
    return ym - b * xm, b


def ajustar(Tref, x, modo):
    if modo == "lineal":
        return _ajuste(x, Tref)
    if modo == "inversa":
        return _ajuste(1.0 / (x + K0), 1.0 / (Tref + K0))
    raise ValueError(modo)


def aplicar(T, coef):
    a, b, modo = coef
    if modo == "lineal":
        return a + b * T
    return 1.0 / (a + b / (T + K0)) - K0


MODOS = {"rtd": "lineal", "ntc": "inversa", "pared": "lineal"}


def calibrar(rng, sens, modos=MODOS, banos_val=BANOS_VAL, **kw):
    """Calibra una población de unidades y valida en baños independientes.

    Devuelve coeficientes por canal, errores de calibración (residuo contra la referencia) y de
    validación contra la temperatura verdadera del baño, antes (crudo) y después de corregir.
    """
    banos_val = np.asarray(banos_val, float)
    Tref, lc = lecturas_bano(rng, sens, BANOS_CAL, **kw)
    Tref_v, lv = lecturas_bano(rng, sens, banos_val, **kw)
    coef, res = {}, {}
    for c in med.CANALES:
        coef[c] = (*ajustar(Tref, lc[c], modos[c]), modos[c])
        res[c] = {
            "cal_residuo": aplicar(lc[c], coef[c]) - Tref,
            "cal_crudo": lc[c] - BANOS_CAL[:, None],
            "val_crudo": lv[c] - banos_val[:, None],
            "val_corr": aplicar(lv[c], coef[c]) - banos_val[:, None],
        }
    return coef, res


def calibrar_lote(semillas, sens, modos=MODOS):
    """Calibra cada unidad del lote con la corriente semilla+20000 de su semilla."""
    S = len(semillas)
    N = sens["R0"].size
    coef = {c: [np.empty(N), np.empty(N), modos[c]] for c in med.CANALES}
    for s, sem in enumerate(semillas):
        idx = np.arange(s, N, S)
        sub = {k: v[idx] for k, v in sens.items()}
        cs, _ = calibrar(np.random.default_rng(sem + 20000), sub, modos)
        for c in med.CANALES:
            coef[c][0][idx], coef[c][1][idx] = cs[c][0], cs[c][1]
    return {c: tuple(v) for c, v in coef.items()}


def u_calibracion(T, canal, m=M_BANO):
    """Incertidumbre estándar de la curva ajustada en T (propagación de la recta, b ≈ 1):
    u² = σ_pto²·(1/nb + (T - T̄)²/Sxx), σ_pto² = σ_ref² + σ_ruido²/m."""
    x = BANOS_CAL
    s2 = SIGMA_REF ** 2 + med.SIGMA[canal] ** 2 / m
    return np.sqrt(s2 * (1 / x.size + (np.asarray(T) - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum()))
