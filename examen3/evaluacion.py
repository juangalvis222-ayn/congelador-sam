"""Métricas sobre Tp (comparadas con la verdad, solo para evaluar) y alarmas."""
import numpy as np

RANGO = (-50.0, -15.0)


def estable(puerta_real, dt=10.0, minutos=10):
    """Operación estable: puerta cerrada al menos `minutos` (según la verdad, solo para evaluar)."""
    n = int(minutos * 60 / dt)
    cerrada = puerta_real < 0.5
    run = np.zeros(len(cerrada), int)
    c = 0
    for i, v in enumerate(cerrada):
        c = c + 1 if v else 0
        run[i] = c
    return run >= n


def metricas(est, x_verdad, puerta_real, desde=360):
    """Métricas de Tp; se descarta la primera hora (360 muestras) como transitorio de arranque."""
    tp = x_verdad[:, 1]
    sl = slice(desde, None)
    err = est.x[sl, 1] - tp[sl]
    ancho = est.hi[sl] - est.lo[sl]
    cubre = (est.lo[sl] <= tp[sl]) & (tp[sl] <= est.hi[sl])
    st = estable(puerta_real)[sl]
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "sesgo": float(np.mean(err)),
        "ancho": float(np.mean(ancho)),
        "cobertura": float(np.mean(cubre)),
        "cobertura_estable": float(np.mean(cubre[st])) if st.any() else np.nan,
        "cumple_ancho_estable": float(np.mean(ancho[st] <= 2.0)) if st.any() else np.nan,
        "us_por_muestra": est.seg_por_muestra * 1e6,
        "fallas": est.fallas,
    }


def metricas_ingenuo(z_aire, x_verdad, desde=360):
    """Lectura RTD de aire como aproximación ingenua de Tp (son magnitudes distintas)."""
    tp = x_verdad[desde:, 1]
    e = z_aire[desde:] - tp
    ok = ~np.isnan(e)
    return {"rmse": float(np.sqrt(np.mean(e[ok] ** 2))), "sesgo": float(np.mean(e[ok]))}


def clasificar(lo, hi):
    """0 dentro, 1 indeterminado, 2 fuera confirmado (separata)."""
    a, b = RANGO
    dentro = (lo >= a) & (hi <= b)
    fuera = (hi < a) | (lo > b)
    return np.where(dentro, 0, np.where(fuera, 2, 1))


def alarmas(est, x_verdad, dt=10.0):
    tp = x_verdad[:, 1]
    verdad_fuera = (tp < RANGO[0]) | (tp > RANGO[1])
    c = clasificar(est.lo, est.hi)
    alarma = c >= 1                       # indeterminado o fuera dispara revisión
    falsas = int(np.sum(alarma & ~verdad_fuera))
    omisiones = int(np.sum(~alarma & verdad_fuera))
    demora = np.nan
    if verdad_fuera.any():
        i0 = int(np.argmax(verdad_fuera))
        j = np.where(alarma[i0:])[0]
        demora = float(j[0] * dt / 60) if len(j) else np.inf
    return {"dentro": float(np.mean(c == 0)), "indet": float(np.mean(c == 1)),
            "fuera": float(np.mean(c == 2)), "falsas": falsas, "omisiones": omisiones,
            "excursion_real": bool(verdad_fuera.any()), "demora_min": demora,
            "tp_max": float(tp.max())}
