"""Kalman lineal y filtro de partículas bootstrap para el congelador (examen 3).

Los filtros solo reciben: tiempo, potencia aplicada, ambiente, mediciones (RTD, NTC, pared) y,
en el escenario nominal, el registro de puerta. Nunca la temperatura verdadera del producto.

Variantes de estado (ver modelo_discreto):
  * "3": x = [Ta, Tp, Tw]                          (H del enunciado; el sesgo de sensor va en R)
  * "5": x = [Ta, Tp, Tw, b_aire, b_pared]         (sesgos constantes por trayectoria como estados)
  * "6": x = [Ta, Tp, Tw, b_aire, b_pared, qd]     (+ perturbación de calor sobre el aire; la elegida)
"Fallas numéricas" cuenta: en KF, covarianzas no finitas o no semidefinidas; en PF, pasos en que
todos los pesos resultan no finitos (verosimilitudes nulas o NaN) y se reinician a 1/N.
"""
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun.modelo import NOMINAL, X0, discretizar, matrices  # noqa: E402

DT = 10.0  # s, periodo de adquisición


# --------------------------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------------------------
@dataclass
class Serie:
    t: np.ndarray        # (K,)
    u: np.ndarray        # (K, 2) [qc, Te]
    z: np.ndarray        # (K, 3) [RTD, NTC, pared] con NaN si falta
    puerta: np.ndarray   # (K,) 0/1 si se conoce; NaN si está oculta


def leer_mediciones(ruta):
    import csv
    filas = list(csv.DictReader(open(ruta, newline="", encoding="utf-8")))
    f = lambda s: float(s) if s not in ("", None) else np.nan
    t = np.array([f(r["t_s"]) for r in filas])
    u = np.array([[f(r["q_frio_W"]), f(r["T_amb_C"])] for r in filas])
    z = np.array([[f(r["T_RTD_C"]), f(r["T_NTC_C"]), f(r["T_pared_C"])] for r in filas])
    d = np.array([f(r["puerta_conocida"]) for r in filas])
    return Serie(t, u, z, d)


def leer_verdad(ruta):
    import csv
    filas = list(csv.DictReader(open(ruta, newline="", encoding="utf-8")))
    x = np.array([[float(r["T_aire_C"]), float(r["T_producto_C"]), float(r["T_pared_C"])] for r in filas])
    d = np.array([float(r["puerta_real"]) for r in filas])
    return x, d


# --------------------------------------------------------------------------------------------
# Modelo discreto (con o sin estados de sesgo)
# --------------------------------------------------------------------------------------------
@dataclass
class ModeloDiscreto:
    n: int
    F: dict            # modo de puerta -> F
    B: dict            # modo de puerta -> BΔ
    H: np.ndarray

    def modo(self, d):
        return 0 if (d is None or np.isnan(d)) else int(d)


def modelo_discreto(variante="3", p=NOMINAL, dt=DT):
    """Variantes: "3" (H del enunciado), "5" (+ sesgos de sensor), "6" (+ sesgos y perturbación
    de calor constante qd [W] sobre el aire, que absorbe el error de balance por parámetros)."""
    n = {"3": 3, "5": 5, "6": 6}[variante]
    F, B = {}, {}
    for d in (0, 1):
        A3, B3 = matrices(p, d)
        A = np.zeros((n, n))
        A[:3, :3] = A3
        Bc = np.zeros((n, 2))
        Bc[:3] = B3
        if variante == "6":
            A[0, 5] = 1.0 / p.Ca          # Ca·Ṫa = … + qd
        F[d], B[d] = discretizar(A, Bc, dt)
    H = np.zeros((3, n))
    H[0, 0] = H[1, 0] = H[2, 2] = 1.0
    if n >= 5:
        H[0, 3] = H[1, 3] = H[2, 4] = 1.0
    return ModeloDiscreto(n, F, B, H)


# --------------------------------------------------------------------------------------------
# Resultado común
# --------------------------------------------------------------------------------------------
@dataclass
class Estimacion:
    x: np.ndarray                 # (K, n) media
    lo: np.ndarray                # (K,) percentil 2.5 de Tp
    hi: np.ndarray                # (K,) percentil 97.5 de Tp
    var: np.ndarray               # (K, n) varianzas marginales
    extra: dict = field(default_factory=dict)
    seg_por_muestra: float = 0.0
    fallas: int = 0


# --------------------------------------------------------------------------------------------
# Kalman lineal (forma de Joseph, sin inversas explícitas)
# --------------------------------------------------------------------------------------------
def kalman(serie: Serie, mod: ModeloDiscreto, x0, P0, Q, R):
    K = len(serie.t)
    n = mod.n
    xs, Ps = np.zeros((K, n)), np.zeros((K, n, n))
    innov = np.full((K, 3), np.nan)
    nis = np.full(K, np.nan)
    x, P = x0.copy(), P0.copy()
    fallas = 0
    I = np.eye(n)
    t0 = time.perf_counter()
    for k in range(K):
        if k > 0:  # predicción con la entrada y el modo del intervalo anterior
            m = mod.modo(serie.puerta[k - 1])
            F, B = mod.F[m], mod.B[m]
            x = F @ x + B @ serie.u[k - 1]
            P = F @ P @ F.T + Q
        ok = ~np.isnan(serie.z[k])
        if ok.any():  # actualización solo con los canales disponibles
            Hk, Rk = mod.H[ok], R[np.ix_(ok, ok)]
            e = serie.z[k, ok] - Hk @ x
            S = Hk @ P @ Hk.T + Rk
            Kk = np.linalg.solve(S, Hk @ P).T          # K = P Hᵀ S⁻¹ sin invertir S
            x = x + Kk @ e
            IKH = I - Kk @ Hk
            P = IKH @ P @ IKH.T + Kk @ Rk @ Kk.T        # forma de Joseph
            innov[k, ok] = e
            nis[k] = e @ np.linalg.solve(S, e)
        P = 0.5 * (P + P.T)
        if not np.all(np.isfinite(P)) or np.min(np.linalg.eigvalsh(P)) < -1e-9:
            fallas += 1
        xs[k], Ps[k] = x, P
    seg = (time.perf_counter() - t0) / K
    var = np.einsum("kii->ki", Ps)
    sd = np.sqrt(np.maximum(var[:, 1], 0))
    return Estimacion(xs, xs[:, 1] - 1.96 * sd, xs[:, 1] + 1.96 * sd, var,
                      {"innov": innov, "nis": nis, "P": Ps}, seg, fallas)


# --------------------------------------------------------------------------------------------
# Filtro de partículas bootstrap
# --------------------------------------------------------------------------------------------
def _percentil_ponderado(v, w, qs):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    c /= c[-1]
    return [v[o][np.searchsorted(c, q)] for q in qs]


def _remuestreo_sistematico(w, rng):
    N = len(w)
    pos = (rng.random() + np.arange(N)) / N
    c = np.cumsum(w)
    c[-1] = 1.0
    return np.searchsorted(c, pos)


def _regularizar(Xr, X, w, rng, a):
    """Núcleo de Liu-West tras remuestrear: conserva la media y la covarianza ponderadas (de X, w,
    antes de remuestrear) y evita que estados casi constantes (Tp, sesgos, qd) colapsen en copias
    idénticas (empobrecimiento de muestras)."""
    m = w @ X
    C = (X - m).T @ ((X - m) * w[:, None])
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(m)))
    return a * Xr + (1 - a) * m + np.sqrt(1 - a * a) * rng.standard_normal(Xr.shape) @ L.T


def particulas(serie: Serie, mod: ModeloDiscreto, x0, P0, Q, R, N=1000, semilla=0, a_liu_west=None):
    rng = np.random.default_rng(semilla)
    K, n = len(serie.t), mod.n
    LQ = np.linalg.cholesky(Q)
    X = x0 + rng.standard_normal((N, n)) @ np.linalg.cholesky(P0).T   # misma info inicial que KF
    w = np.full(N, 1.0 / N)
    xs = np.zeros((K, n))
    var = np.zeros((K, n))
    lo, hi = np.zeros(K), np.zeros(K)
    neff = np.zeros(K)
    remuestreos = np.zeros(K, bool)
    fallas = 0
    t0 = time.perf_counter()
    for k in range(K):
        if k > 0:
            m = mod.modo(serie.puerta[k - 1])
            X = X @ mod.F[m].T + serie.u[k - 1] @ mod.B[m].T + rng.standard_normal((N, n)) @ LQ.T
        ok = ~np.isnan(serie.z[k])
        if ok.any():
            Hk, Rk = mod.H[ok], R[np.ix_(ok, ok)]
            Lr = np.linalg.cholesky(Rk)
            E = serie.z[k, ok] - X @ Hk.T                       # (N, m)
            y = np.linalg.solve(Lr, E.T)                         # blanqueo
            loglik = -0.5 * np.sum(y * y, axis=0)
            logw = np.log(w) + loglik
            logw -= logw.max()                                   # restar el máximo
            w = np.exp(logw)
            s = w.sum()
            if not np.isfinite(s) or s <= 0:                     # todas las verosimilitudes ~ 0
                fallas += 1
                w = np.full(N, 1.0 / N)
            else:
                w /= s
        neff[k] = 1.0 / np.sum(w * w)
        xs[k] = w @ X
        var[k] = w @ (X - xs[k]) ** 2
        lo[k], hi[k] = _percentil_ponderado(X[:, 1], w, (0.025, 0.975))  # antes del remuestreo
        if ok.any() and neff[k] < N / 2:
            Xr = X[_remuestreo_sistematico(w, rng)]
            if a_liu_west is not None:   # núcleo con la media y covarianza ponderadas previas
                Xr = _regularizar(Xr, X, w, rng, a_liu_west)
            X = Xr
            w = np.full(N, 1.0 / N)
            remuestreos[k] = True
    seg = (time.perf_counter() - t0) / K
    return Estimacion(xs, lo, hi, var, {"neff": neff, "remuestreos": remuestreos}, seg, fallas)
