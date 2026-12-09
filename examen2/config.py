"""Configuración común del examen 2: rutas, semillas, horizonte y estilo de figuras."""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "comun"))   # modelo.py compartido con el examen 3

try:
    sys.stdout.reconfigure(encoding="utf-8")   # consola de Windows (cp1252) y signos como −
except AttributeError:
    pass

RES = AQUI / "resultados"
RES.mkdir(exist_ok=True)

HORIZONTE = 12 * 3600.0     # s
DT = 1.0                    # s, paso de integración
TS = 10.0                   # s, periodo de muestreo
SEMILLAS_DES = (101, 102, 103, 104, 105)   # desarrollo / ajuste
SEMILLAS_PRU = (201, 202, 203, 204, 205)   # prueba (solo evaluación final)
N_MC = 800                  # trayectorias por lote (160 por semilla)
FALLA = (4 * 3600.0, 6 * 3600.0)           # falla de refrigeración 2 h desde la hora 4


ANCHO = 7.1    # in, figura a dos columnas (ancho de página del informe IEEE)
COLUMNA = 3.45  # in, figura a una columna


def estilo():
    """Estilo claro con tamaños pensados para el tamaño de impresión real (figuras de 7,1 o 3,45 in)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 250, "font.size": 8.5, "axes.titlesize": 8.5,
        "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "axes.unicode_minus": True,
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.1,
        "figure.constrained_layout.use": True,
    })
    return plt


def _fmt_coma(x, _pos=None):
    s = f"{x:.6g}"
    return s.replace(".", ",").replace("-", "−")


def guardar_fig(fig, nombre):
    """Aplica coma decimal a los ejes lineales y guarda en resultados/."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):     # solo ejes numéricos lineales (no categóricos ni log)
            if isinstance(eje.get_major_formatter(), ScalarFormatter):
                eje.set_major_formatter(FuncFormatter(_fmt_coma))
    fig.savefig(RES / nombre)
    import matplotlib.pyplot as plt
    plt.close(fig)


def coma(x, d=2):
    """Número con coma decimal y signo menos tipográfico (para leyendas y títulos)."""
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def guardar_json(nombre, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    with open(RES / nombre, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=conv)


def guardar_csv(nombre, filas, columnas):
    import csv
    with open(RES / nombre, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columnas)
        for fila in filas:
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in fila])
