"""Presupuesto de incertidumbre de la cadena de medida (paso 4).

Función de medida y = f(θ) evaluada en una condición estable (Ta, Tw) para una unidad nominal.
θ incluye fuentes por trayectoria (sesgos, tolerancias), comunes por baño (error de referencia),
por baño y canal (ruido promediado en la calibración), por muestra (ruido, cuantización) y la
referencia de voltaje Vref COMÚN a divisor y ADC (supuesto ±1 %, solo para mostrar la cancelación).
Salidas: lecturas crudas (RTD, NTC, pared) y calibradas (RTD, NTC, pared, fusión RTD+NTC).
"""
import numpy as np

import calibracion as cal
import medicion as med

NB = cal.BANOS_CAL.size
SQ3 = np.sqrt(3.0)
# Pesos de la fusión RTD+NTC por varianza inversa del ruido por muestra (fijados con desarrollo)
W_RTD = (1 / med.SIGMA["rtd"] ** 2) / (1 / med.SIGMA["rtd"] ** 2 + 1 / med.SIGMA["ntc"] ** 2)
TOL_VREF = 0.01     # supuesto didáctico (la separata no fija tolerancia de Vref)

# nombre, distribución, semiancho (uniforme) o σ (normal), unidades, momento de sorteo, tipo, canal
FUENTES = [
    ("sesgo_rtd", "U", 0.3, "°C", "por trayectoria", "sesgo fijo", "RTD"),
    ("dR0", "U", 0.001 * med.R0N, "Ω", "por trayectoria", "sesgo fijo (tolerancia)", "RTD"),
    ("dalfa", "U", 0.005 * med.ALFAN, "1/°C", "por trayectoria", "sesgo fijo (tolerancia)", "RTD"),
    ("sesgo_ntc", "U", 0.3, "°C", "por trayectoria", "sesgo fijo", "NTC"),
    ("dR25", "U", 0.001 * med.R25N, "Ω", "por trayectoria", "sesgo fijo (tolerancia)", "NTC"),
    ("dbeta", "U", 0.005 * med.BETAN, "K", "por trayectoria", "sesgo fijo (tolerancia)", "NTC"),
    ("sesgo_pared", "U", 0.3, "°C", "por trayectoria", "sesgo fijo", "pared"),
    *[(f"eref_{int(t)}", "N", cal.SIGMA_REF, "°C", "común por baño (todos los canales)", "común (calibración)", "todos")
      for t in cal.BANOS_CAL],
    *[(f"vb_{c}_{int(t)}", "N", med.SIGMA[c] / np.sqrt(cal.M_BANO), "°C", "por baño y canal (promedio 30 muestras)",
       "aleatorio (calibración)", c.upper() if c != "pared" else "pared") for c in med.CANALES for t in cal.BANOS_CAL],
    ("v_rtd", "N", med.SIGMA["rtd"], "°C", "por muestra", "ruido", "RTD"),
    ("v_ntc", "N", med.SIGMA["ntc"], "°C", "por muestra", "ruido", "NTC"),
    ("v_pared", "N", med.SIGMA["pared"], "°C", "por muestra", "ruido", "pared"),
    ("q_rtd", "U", 0.5 * med.LSB_V, "V", "por muestra", "cuantización", "RTD"),
    ("q_ntc", "U", 0.5 * med.LSB_V, "V", "por muestra", "cuantización", "NTC"),
    ("dVref", "U", TOL_VREF * med.VREF, "V", "por unidad, común a divisor y ADC", "común (se cancela)", "RTD, NTC"),
]
NOMBRES = [f[0] for f in FUENTES]
SALIDAS = ["crudo_rtd", "crudo_ntc", "crudo_pared", "cal_rtd", "cal_ntc", "cal_pared", "fusion"]


def u_std(f):
    return f[2] / SQ3 if f[1] == "U" else f[2]


def muestrear(rng, n):
    th = {}
    for f in FUENTES:
        th[f[0]] = rng.uniform(-f[2], f[2], n) if f[1] == "U" else rng.normal(0, f[2], n)
    return th


def cadena(th, Ta=-25.0, Tw=-20.45, cuantizar=False, vref_separado=False):
    """y = f(θ). th: dict nombre -> arreglo (N,). Con cuantizar=False la cuantización entra como
    voltaje aditivo q (para el jacobiano); con True se redondea de verdad (Monte Carlo) y q se ignora.
    vref_separado=True aplica dVref solo al divisor (caso "contado dos veces", ilustrativo)."""
    R0, alfa = med.R0N + th["dR0"], med.ALFAN + th["dalfa"]
    R25, beta = med.R25N + th["dR25"], med.BETAN + th["dbeta"]
    vref = med.VREF + th["dVref"]
    vadc = med.VREF if vref_separado else vref
    qr = 0.0 if cuantizar else th["q_rtd"]
    qn = 0.0 if cuantizar else th["q_ntc"]

    def rtd(T, ruido, q=0.0, cz=cuantizar):
        return med.medir_resistivo(T, "rtd", R0=R0, alfa=alfa, sesgo=th["sesgo_rtd"], ruido=ruido,
                                   cuantizar=cz, vref_div=vref, vref_adc=vadc, e_v=q)

    def ntc(T, ruido, q=0.0, cz=cuantizar):
        return med.medir_resistivo(T, "ntc", R25=R25, beta=beta, sesgo=th["sesgo_ntc"], ruido=ruido,
                                   cuantizar=cz, vref_div=vref, vref_adc=vadc, e_v=q)

    y = {}
    y["crudo_rtd"] = rtd(Ta, th["v_rtd"], qr)
    y["crudo_ntc"] = ntc(Ta, th["v_ntc"], qn)
    y["crudo_pared"] = med.medir_pared(Tw, th["sesgo_pared"], th["v_pared"])
    # calibración de la unidad en los 4 baños (lecturas promediadas: sin redondeo, ruido promediado)
    Tref = np.array([t + th[f"eref_{int(t)}"] for t in cal.BANOS_CAL])
    xb = {
        "rtd": np.array([rtd(t, th[f"vb_rtd_{int(t)}"], cz=False) for t in cal.BANOS_CAL]),
        "ntc": np.array([ntc(t, th[f"vb_ntc_{int(t)}"], cz=False) for t in cal.BANOS_CAL]),
        "pared": np.array([med.medir_pared(t, th["sesgo_pared"], th[f"vb_pared_{int(t)}"]) for t in cal.BANOS_CAL]),
    }
    for c in med.CANALES:
        coef = (*cal.ajustar(Tref, xb[c], cal.MODOS[c]), cal.MODOS[c])
        y[f"cal_{c}"] = cal.aplicar(y[f"crudo_{c}"], coef)
    y["fusion"] = W_RTD * y["cal_rtd"] + (1 - W_RTD) * y["cal_ntc"]
    return np.array([np.broadcast_to(y[k], np.shape(th["v_rtd"])) for k in SALIDAS])


def jacobiano(Ta=-25.0, Tw=-20.45, **kw):
    """J (n_salidas × n_fuentes) por diferencias centrales alrededor de θ = 0."""
    J = np.zeros((len(SALIDAS), len(FUENTES)))
    base = {k: np.zeros(1) for k in NOMBRES}
    for i, f in enumerate(FUENTES):
        h = 1e-3 * u_std(f)
        tp = dict(base); tp[f[0]] = np.array([h])
        tm = dict(base); tm[f[0]] = np.array([-h])
        J[:, i] = (cadena(tp, Ta, Tw, **kw) - cadena(tm, Ta, Tw, **kw))[:, 0] / (2 * h)
    return J


def sigma_theta():
    return np.diag([u_std(f) ** 2 for f in FUENTES])
