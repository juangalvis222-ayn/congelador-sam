"""Cadena de medida: sensor -> divisor -> ADC 16 bits -> reconstrucción con parámetros nominales.

Canales: RTD aire, NTC aire, pared (zw = Tw + bw + vw). El sesgo por canal y el ruido por muestra
se aplican a la temperatura ANTES de la conversión eléctrica en los sensores resistivos (separata).
"""
import numpy as np

VREF = 3.3
NBITS = 16
NMAX = 2 ** NBITS - 1          # 65535
LSB_V = VREF / NMAX
RLIM = {"rtd": 100.0, "ntc": 100e3}
R0N, ALFAN = 100.0, 0.00385
R25N, BETAN = 10e3, 3950.0
T25 = 298.15
SIGMA = {"rtd": 0.15, "ntc": 0.35, "pared": 0.20}   # °C, ruido por muestra
CANALES = ("rtd", "ntc", "pared")


# ------------------------------------------------------------------ sensores
def r_rtd(T, R0=R0N, alfa=ALFAN):
    return R0 * (1.0 + alfa * T)


def r_ntc(T, R25=R25N, beta=BETAN):
    return R25 * np.exp(beta * (1.0 / (T + 273.15) - 1.0 / T25))


def t_rtd(R, R0=R0N, alfa=ALFAN):
    return (R / R0 - 1.0) / alfa


def t_ntc(R, R25=R25N, beta=BETAN):
    return 1.0 / (1.0 / T25 + np.log(R / R25) / beta) - 273.15


# ------------------------------------------------------------------ acondicionamiento y ADC
def divisor(R, Rlim, vref=VREF):
    """V = Vref·R/(Rlim+R) (sensor en la rama inferior)."""
    return vref * R / (Rlim + R)


def adc(V, vref=VREF, cuantizar=True):
    """Código n = round(NMAX·V/Vref), saturado a 0..NMAX. Sin cuantizar devuelve el valor continuo."""
    x = NMAX * V / vref
    if cuantizar:
        x = np.round(x)
    return np.clip(x, 0, NMAX)


def codigo_a_v(n, vref=VREF):
    return np.asarray(n, float) * vref / NMAX


def v_a_r(V, Rlim, vref=VREF):
    """Inversión del divisor; los extremos saturados se recortan medio LSB para evitar 0 e ∞."""
    V = np.clip(V, 0.5 * LSB_V, vref - 0.5 * LSB_V)
    return Rlim * V / (vref - V)


# ------------------------------------------------------------------ cadena completa
def medir_resistivo(T, tipo, R0=R0N, alfa=ALFAN, R25=R25N, beta=BETAN, sesgo=0.0, ruido=0.0,
                    cuantizar=True, vref_div=VREF, vref_adc=VREF, e_v=0.0, devolver_codigo=False):
    """Temperatura verdadera -> temperatura reconstruida con parámetros NOMINALES.

    sesgo y ruido en °C se suman a T antes del sensor; vref_div/vref_adc permiten estudiar
    un error de referencia común (se cancela si son iguales); e_v es un voltaje equivalente
    adicional (cuantización como fuente aditiva en la propagación lineal).
    """
    Tin = T + sesgo + ruido
    if tipo == "rtd":
        R = r_rtd(Tin, R0, alfa)
    else:
        R = r_ntc(Tin, R25, beta)
    V = divisor(R, RLIM[tipo], vref_div) + e_v
    n = adc(V, vref_adc, cuantizar)
    Vh = codigo_a_v(n)                       # el firmware usa Vref nominal
    Rh = v_a_r(Vh, RLIM[tipo])
    Th = t_rtd(Rh) if tipo == "rtd" else t_ntc(Rh)
    return (Th, n) if devolver_codigo else Th


def medir_pared(Tw, sesgo=0.0, ruido=0.0):
    return Tw + sesgo + ruido


def sensibilidad_v(T, tipo):
    """dV/dT (V/°C) del divisor nominal, analítica."""
    Rl = RLIM[tipo]
    if tipo == "rtd":
        R, dR = r_rtd(T), R0N * ALFAN
    else:
        R = r_ntc(T)
        dR = -R * BETAN / (T + 273.15) ** 2
    return VREF * Rl / (Rl + R) ** 2 * dR


def resolucion(T, tipo):
    """°C por LSB en la temperatura T."""
    return LSB_V / np.abs(sensibilidad_v(T, tipo))


def medir_lote(Ta, Tw, sens, eps):
    """Lecturas CRUDAS de los tres canales para un lote MC (la corrección se aplica con
    calibracion.aplicar, que respeta el modelo de cada canal: lineal en T o en 1/T).

    Ta, Tw: (M, N) verdaderas; sens: dict con arreglos (N,) y sesgo (N,3); eps: (3, N, M) N(0,1).
    Devuelve dict canal -> (M, N).
    """
    s = sens["sesgo"]
    return {
        "rtd": medir_resistivo(Ta, "rtd", R0=sens["R0"], alfa=sens["alfa"], sesgo=s[:, 0],
                               ruido=SIGMA["rtd"] * eps[0].T),
        "ntc": medir_resistivo(Ta, "ntc", R25=sens["R25"], beta=sens["beta"], sesgo=s[:, 1],
                               ruido=SIGMA["ntc"] * eps[1].T),
        "pared": medir_pared(Tw, s[:, 2], SIGMA["pared"] * eps[2].T),
    }
