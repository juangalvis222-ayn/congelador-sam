"""Gemelo digital vectorizado del congelador (separata SAM 2026-2).

Simula N trayectorias a la vez (numpy) con RK4 de paso fijo (1 s por defecto), termostato con
histéresis evaluado en cada paso, puerta por intervalos y falla opcional de refrigeración.
Reutiliza los parámetros nominales y la discretización exacta de comun/modelo.py.
"""
import numpy as np

import config  # noqa: F401  (agrega comun/ al path)
from modelo import NOMINAL, X0, BANDA, Parametros, matrices, discretizar

CLAVES = ("Ca", "Cp", "Cw", "Gaw", "Gap", "Gwe", "Gs", "Gd")
TASA_PUERTA = 0.5 / 3600.0      # aperturas por segundo
DUR_PUERTA = (20.0, 90.0)       # s


def params_arrays(p: Parametros = NOMINAL, n=1):
    """Parámetros físicos como diccionario de arreglos (n,)."""
    return {k: np.full(n, float(getattr(p, k))) for k in CLAVES}


def generar_puertas(rng, horizonte=config.HORIZONTE, tasa=TASA_PUERTA, dur=DUR_PUERTA):
    """Aperturas aleatorias: esperas exponenciales, duración uniforme, sin solapamiento."""
    intervalos = []
    t = rng.exponential(1.0 / tasa)
    while t < horizonte:
        fin = t + rng.uniform(*dur)
        intervalos.append((t, fin))
        t = fin + rng.exponential(1.0 / tasa)
    return intervalos


def mascara_puerta(intervalos, horizonte=config.HORIZONTE, dt=config.DT):
    """d[k, j] = 1 si la puerta j está abierta al inicio del paso k (a <= k·dt < b)."""
    n = int(round(horizonte / dt)) + 1
    d = np.zeros((n, len(intervalos)), dtype=bool)
    for j, lista in enumerate(intervalos):
        for a, b in lista:
            k0, k1 = int(np.ceil(a / dt)), int(np.ceil(b / dt))
            d[max(k0, 0):min(k1, n), j] = True
    return d


def simular(par, Te, x0=X0, horizonte=config.HORIZONTE, dt=config.DT, ts=config.TS,
            puerta=None, falla=None, q_on=250.0, termostato=True, q_fijo=None,
            metodo="rk4", on0=False):
    """Simula N trayectorias en paralelo.

    par: dict de arreglos (N,) con CLAVES; Te: (N,); x0: (3,) o (N,3);
    puerta: None o arreglo bool (n_pasos+1, N); falla: None o (t_ini, t_fin) con q=0;
    termostato: enciende si Ta >= -24, apaga si Ta <= -26 (evaluado en cada paso);
    q_fijo: si no es None, extracción constante (W) sin termostato.
    Devuelve dict con t (M,), Ta, Tp, Tw, d, q (M, N) muestreados cada ts y energía (N,) en J.
    """
    Te = np.atleast_1d(np.asarray(Te, float))
    N = Te.size
    n = int(round(horizonte / dt))
    pm = int(round(ts / dt))
    X = np.broadcast_to(np.asarray(x0, float), (N, 3)).copy()
    a, p, w = X[:, 0].copy(), X[:, 1].copy(), X[:, 2].copy()
    iCa, iCp, iCw = 1 / par["Ca"], 1 / par["Cp"], 1 / par["Cw"]
    Gaw, Gap, Gwe, Gs, Gd = par["Gaw"], par["Gap"], par["Gwe"], par["Gs"], par["Gd"]
    on = np.full(N, bool(on0))
    M = n // pm + 1
    out = {k: np.empty((M, N)) for k in ("Ta", "Tp", "Tw", "d", "q")}
    energia = np.zeros(N)
    lo, hi = BANDA

    def f(a_, p_, w_, g, q):
        return ((Gaw * (w_ - a_) + Gap * (p_ - a_) + g * (Te - a_) - q) * iCa,
                Gap * (a_ - p_) * iCp,
                (Gwe * (Te - w_) + Gaw * (a_ - w_)) * iCw)

    for k in range(n + 1):
        t = k * dt
        if q_fijo is not None:
            q = np.full(N, float(q_fijo))
        else:
            if termostato:
                on = np.where(a >= hi, True, np.where(a <= lo, False, on))
            q = q_on * on
        if falla is not None and falla[0] <= t < falla[1]:
            q = np.zeros(N)
        d = puerta[k] if puerta is not None else 0.0
        if k % pm == 0:
            i = k // pm
            out["Ta"][i], out["Tp"][i], out["Tw"][i] = a, p, w
            out["d"][i], out["q"][i] = d, q
        if k == n:
            break
        g = Gs + Gd * d
        energia += q * dt
        if metodo == "euler":
            k1 = f(a, p, w, g, q)
            a, p, w = a + dt * k1[0], p + dt * k1[1], w + dt * k1[2]
        else:   # RK4 (entradas constantes dentro del paso)
            k1 = f(a, p, w, g, q)
            k2 = f(a + .5 * dt * k1[0], p + .5 * dt * k1[1], w + .5 * dt * k1[2], g, q)
            k3 = f(a + .5 * dt * k2[0], p + .5 * dt * k2[1], w + .5 * dt * k2[2], g, q)
            k4 = f(a + dt * k3[0], p + dt * k3[1], w + dt * k3[2], g, q)
            a = a + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            p = p + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            w = w + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    out["t"] = np.arange(M) * ts
    out["energia"] = energia
    return out


def simular_exacta(p: Parametros = NOMINAL, x0=X0, horizonte=config.HORIZONTE, dt=config.DT,
                   ts=config.TS, puerta=None, on0=False):
    """Trayectoria nominal única con discretización exacta por modo de puerta (referencia)."""
    FG = {d: discretizar(*matrices(p, d), dt) for d in (0, 1)}
    n, pm = int(round(horizonte / dt)), int(round(ts / dt))
    x, on = np.array(x0, float), on0
    estados = []
    for k in range(n + 1):
        if x[0] >= BANDA[1]:
            on = True
        elif x[0] <= BANDA[0]:
            on = False
        if k % pm == 0:
            estados.append(x.copy())
        if k == n:
            break
        d = int(puerta[k, 0]) if puerta is not None else 0
        F, G = FG[d]
        x = F @ x + G @ np.array([p.q_on * on, p.Te])
    return np.array(estados)


# ---------------------------------------------------------------- sorteo de trayectorias
def sortear_semilla(semilla, n, horizonte=config.HORIZONTE):
    """Sorteos por trayectoria (separata) para una semilla: física, Te, sensores y puertas.

    Corrientes independientes: semilla -> física/puertas; semilla+10000 -> ruido por muestra;
    semilla+20000 -> calibración (error de referencia y ruido en baños).
    """
    rng = np.random.default_rng(semilla)
    fac = rng.uniform(0.9, 1.1, (n, len(CLAVES)))
    par = {k: getattr(NOMINAL, k) * fac[:, i] for i, k in enumerate(CLAVES)}
    Te = rng.uniform(23.0, 27.0, n)
    sens = {
        "R0": 100.0 * rng.uniform(0.999, 1.001, n),
        "alfa": 0.00385 * rng.uniform(0.995, 1.005, n),
        "R25": 1e4 * rng.uniform(0.999, 1.001, n),
        "beta": 3950.0 * rng.uniform(0.995, 1.005, n),
        "sesgo": rng.uniform(-0.3, 0.3, (n, 3)),     # RTD, NTC, pared (°C)
    }
    puertas = [generar_puertas(rng, horizonte) for _ in range(n)]
    return par, Te, sens, puertas


def _intercalar(arrs):
    """Intercala bloques por semilla: trayectoria i*S+s viene de la semilla s (subconjuntos anidados)."""
    return np.stack(arrs, axis=1).reshape((-1,) + arrs[0].shape[1:])


def sortear_lote(semillas, N, horizonte=config.HORIZONTE):
    """N trayectorias repartidas entre las semillas, intercaladas para que los primeros n
    (100, 200, 400) contengan todas las semillas por igual."""
    n = N // len(semillas)
    partes = [sortear_semilla(s, n, horizonte) for s in semillas]
    par = {k: _intercalar([pt[0][k] for pt in partes]) for k in CLAVES}
    Te = _intercalar([pt[1] for pt in partes])
    sens = {k: _intercalar([pt[2][k] for pt in partes]) for k in partes[0][2]}
    puertas = [partes[s][3][i] for i in range(n) for s in range(len(semillas))]
    return {"par": par, "Te": Te, "sens": sens, "puertas": puertas,
            "semillas": tuple(semillas), "N": n * len(semillas)}


def ruido_lote(semillas, N, M):
    """Ruido normal estándar por muestra (3 canales, N, M) desde las corrientes semilla+10000."""
    n = N // len(semillas)
    partes = [np.random.default_rng(s + 10000).standard_normal((n, 3, M)) for s in semillas]
    return np.moveaxis(_intercalar(partes), 1, 0)


def rng_calibracion(semillas, N):
    """Generadores de calibración por semilla (semilla+20000)."""
    return [np.random.default_rng(s + 20000) for s in semillas]
