"""Monte Carlo sobre trayectorias (pasos 5 y 6).

Un lote = N trayectorias de 12 h con sorteos por trayectoria (C, G ±10 %, Te U(23,27), sensores,
sesgos, puertas aleatorias) y ruido por muestra. Los escenarios del mismo lote comparten TODAS las
realizaciones aleatorias (números aleatorios comunes): solo cambia lo que define el escenario.
"""
import time

import numpy as np

import calibracion as cal
import config
import gemelo as g
import incertidumbre as I
import medicion as med
from modelo import RANGO_PRODUCTO

ESCENARIOS = {
    "a_nominal": dict(gs=1.0, falla=False),
    "b_fuga_x2": dict(gs=2.0, falla=False),
    "a_falla": dict(gs=1.0, falla=True),
    "b_falla": dict(gs=2.0, falla=True),
}
VENTANA_ESTABLE = 600.0   # s, puerta cerrada (y refrigeración disponible) al menos 10 min
PCTL_T = (2.5, 25, 50, 75, 97.5)


def u_crudo():
    """Incertidumbre estándar por muestra de las lecturas crudas (presupuesto lineal a −25 °C)."""
    J = I.jacobiano()
    u = np.sqrt(np.diag(J @ I.sigma_theta() @ J.T))
    return {"rtd": u[0], "ntc": u[1], "pared": u[2]}


def u_calibrado(T, canal):
    """u por muestra tras calibrar: ruido por muestra + incertidumbre de la curva en T."""
    if canal == "fusion":
        w = I.W_RTD
        s2 = w ** 2 * med.SIGMA["rtd"] ** 2 + (1 - w) ** 2 * med.SIGMA["ntc"] ** 2
        x = cal.BANOS_CAL
        s2p = cal.SIGMA_REF ** 2 + s2 / cal.M_BANO
        ucal2 = s2p * (1 / x.size + (T - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
        return np.sqrt(s2 + ucal2)
    return np.sqrt(med.SIGMA[canal] ** 2 + cal.u_calibracion(T, canal) ** 2)


def tiempo_desde(cond_mala, ts=config.TS):
    """Tiempo (s) desde la última muestra en que cond_mala fue verdadera (M, N); inf si nunca."""
    M, N = cond_mala.shape
    out = np.empty((M, N))
    ult = np.full(N, -np.inf)
    for i in range(M):
        ult = np.where(cond_mala[i], i * ts, ult)
        out[i] = i * ts - ult
    return out


def metricas_medicion(err, h, mascara):
    """Sesgo, RMSE, ancho medio 95 % y cobertura sobre (muestra, trayectoria) en la máscara;
    error MC de la cobertura usando la variabilidad entre trayectorias."""
    m = mascara
    if not m.any():
        return dict(n=0)
    e, hh = err[m], h[m]
    dentro = (np.abs(err) <= h) & m
    cnt = m.sum(0)
    ok = cnt > 0
    cob_tray = dentro.sum(0)[ok] / cnt[ok]
    return dict(n=int(m.sum()), sesgo=e.mean(), rmse=np.sqrt((e ** 2).mean()), ancho=2 * hh.mean(),
                cobertura=np.mean(np.abs(e) <= hh), cob_se=cob_tray.std(ddof=1) / np.sqrt(ok.sum()),
                cob_p5_tray=np.percentile(cob_tray, 5), p2_5=np.percentile(e, 2.5), p97_5=np.percentile(e, 97.5),
                _cob_tray=cob_tray)


def ejecutar_lote(semillas, N=config.N_MC, verbose=True):
    t_ini = time.time()
    lote = g.sortear_lote(semillas, N)
    P = g.mascara_puerta(lote["puertas"])
    coef = cal.calibrar_lote(semillas, lote["sens"])
    uc = u_crudo()
    res = {"semillas": semillas, "N": N, "escenarios": {}, "medicion": {}, "tray": {}}
    eps = None
    for nombre, esc in ESCENARIOS.items():
        par = dict(lote["par"])
        par["Gs"] = par["Gs"] * esc["gs"]
        o = g.simular(par, lote["Te"], puerta=P, falla=config.FALLA if esc["falla"] else None)
        t = o["t"]
        M = t.size
        Ta, Tp, Tw, d = o["Ta"], o["Tp"], o["Tw"], o["d"] > 0
        # ---- métricas físicas por trayectoria
        fuera = (Tp < RANGO_PRODUCTO[0]) | (Tp > RANGO_PRODUCTO[1])
        tr = {
            "Tp_max": Tp.max(0), "Tp_min": Tp.min(0), "Ta_max": Ta.max(0),
            "t_fuera_Tp_min": fuera.sum(0) * config.TS / 60, "excursion_Tp": fuera.any(0),
            "ciclo_trabajo": (o["q"] > 0).mean(0), "energia_kWh": o["energia"] / 3.6e6,
            "n_aperturas": np.array([len(pp) for pp in lote["puertas"]]),
        }
        if esc["falla"]:
            i4, i6 = int(config.FALLA[0] / config.TS), int(config.FALLA[1] / config.TS)
            post = Ta[i6:] <= -24.0
            tr["rec_Ta_min"] = np.where(post.any(0), post.argmax(0) * config.TS / 60, np.nan)
            ref = Tp[i4]
            tr["dTp_falla"] = Tp[i4:].max(0) - ref
            tr["t_Tp_max_h"] = t[i4 + Tp[i4:].argmax(0)] / 3600
            tr["dTp_12h_vs_4h"] = Tp[-1] - ref
            for umbral in (0.5, 1.0):
                # recuperación del producto: Tp vuelve a 'umbral' °C de su valor al iniciar la falla
                ok = Tp[i6:] <= ref + umbral
                tr[f"rec_Tp_{umbral:g}C_min"] = np.where(ok.any(0), ok.argmax(0) * config.TS / 60, np.nan)
            tr["Ta_max_falla"] = Ta[i4:i6 + 1].max(0)
        res["tray"][nombre] = tr
        res["escenarios"][nombre] = {"bandas_t_h": t[::6] / 3600,
                                     "Ta_pct": np.percentile(Ta[::6], PCTL_T, axis=1),
                                     "Tp_pct": np.percentile(Tp[::6], PCTL_T, axis=1)}
        # ---- medición: lecturas crudas y calibradas
        if eps is None:
            eps = g.ruido_lote(semillas, N, M)     # mismo ruido para todos los escenarios (CRN)
        crudo = med.medir_lote(Ta, Tw, lote["sens"], eps)
        corr = {c: cal.aplicar(crudo[c], coef[c]) for c in med.CANALES}
        corr["fusion"] = I.W_RTD * corr["rtd"] + (1 - I.W_RTD) * corr["ntc"]
        # condición de cada muestra
        if esc["falla"]:
            sin_frio = (t[:, None] >= config.FALLA[0]) & (t[:, None] < config.FALLA[1])
            sin_frio = np.broadcast_to(sin_frio, Ta.shape)
        else:
            sin_frio = np.zeros_like(d)
        estable = (tiempo_desde(d | sin_frio) >= VENTANA_ESTABLE) & ~d & ~sin_frio
        conds = {"estable": estable, "perturbado": ~estable & ~sin_frio}
        if esc["falla"]:
            conds["falla_sin_frio"] = sin_frio.copy()
        res["frac_estable_" + nombre] = estable.mean()
        verdad = {"rtd": Ta, "ntc": Ta, "pared": Tw, "fusion": Ta}
        mm = {}
        for canal in ("rtd", "ntc", "fusion", "pared"):
            for metodo in ("crudo", "calibrado"):
                if canal == "fusion" and metodo == "crudo":
                    continue
                y = corr[canal] if metodo == "calibrado" else crudo[canal]
                err = y - verdad[canal]
                h = 1.96 * (u_calibrado(y, canal) if metodo == "calibrado" else np.full_like(y, uc[canal]))
                for cn, mk in conds.items():
                    mm[f"{canal}|{metodo}|{cn}"] = metricas_medicion(err, h, mk)
        # lectura de aire (fusión calibrada) usada como aproximación ingenua de Tp
        y = corr["fusion"]
        h = 1.96 * u_calibrado(y, "fusion")
        for cn, mk in conds.items():
            mm[f"aire_como_Tp|calibrado|{cn}"] = metricas_medicion(y - Tp, h, mk)
        res["medicion"][nombre] = mm
        if verbose:
            print(f"  lote {semillas[0]}..{semillas[-1]} · {nombre}: {time.time() - t_ini:.1f} s")
    res["coef"] = coef
    res["tiempo_s"] = time.time() - t_ini
    return res


def resumen_riesgo(tr, n, rng=None, B=400):
    """Probabilidad de excursión de Tp y percentiles de máximos con error Monte Carlo (primeros n)."""
    rng = rng or np.random.default_rng(0)
    out = {"N": n}
    exc = tr["excursion_Tp"][:n]
    p = exc.mean()
    out["P_exc_Tp"] = p
    out["P_exc_Tp_se"] = np.sqrt(p * (1 - p) / n)
    out["P_exc_Tp_sup95"] = 3.0 / n if exc.sum() == 0 else p + 1.96 * out["P_exc_Tp_se"]  # regla del tres
    aux = tr["Ta_max"][:n] > -15.0
    out["P_Ta_max_>-15"] = aux.mean()
    out["P_Ta_max_>-15_se"] = np.sqrt(aux.mean() * (1 - aux.mean()) / n)
    for clave in ("Tp_max", "Ta_max"):
        x = tr[clave][:n]
        xs = np.sort(x)
        for q in (95, 97.5):
            bs = np.percentile(x[rng.integers(0, n, (B, n))], q, axis=1)
            out[f"{clave}_p{q:g}"] = np.percentile(x, q)
            out[f"{clave}_p{q:g}_se"] = bs.std(ddof=1)
            # IC 95 % sin supuestos por estadísticos de orden (binomial). Con N pequeño el
            # bootstrap del percentil 97.5 es poco fiable (depende de 2–3 valores extremos);
            # si el índice superior excede N, la cota superior queda abierta (> máximo observado).
            lo, hi = _ic_orden(n, q / 100)
            out[f"{clave}_p{q:g}_ic_inf"] = xs[lo - 1] if lo >= 1 else -np.inf
            out[f"{clave}_p{q:g}_ic_sup"] = xs[hi - 1] if hi <= n else np.inf
    return out


def _ic_orden(n, q, conf=0.95):
    """Índices (1-base) j < k con P(X(j) <= ξq <= X(k)) >= conf, por la binomial(n, q)."""
    from scipy.stats import binom
    a = (1 - conf) / 2
    j = int(binom.ppf(a, n, q))          # X(j) <= ξq con prob >= 1 - a
    k = int(binom.ppf(1 - a, n, q)) + 1
    return j, k
