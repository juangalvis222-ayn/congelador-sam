"""Decisiones de diseño SOLO con semillas de desarrollo (101-105).

Compara variante de estado (3 vs 5) y factor de inflado de Q del producto, con Kalman, y guarda
la configuración elegida en resultados/config.json (se cierra antes de evaluar prueba).
"""
import json
from pathlib import Path

import numpy as np

from evaluacion import metricas
from filtros import kalman, leer_mediciones, leer_verdad, modelo_discreto
from sintonia import inicial, sintonia

AQUI = Path(__file__).resolve().parent
DATOS, RES = AQUI / "datos", AQUI / "resultados"
RES.mkdir(exist_ok=True)
ESC = ("nominal", "puerta_oculta", "perdida", "falla")


def correr_kf(variante, alfa, escenario, semilla):
    serie = leer_mediciones(DATOS / f"{escenario}_{semilla}_mediciones.csv")
    xv, dv = leer_verdad(DATOS / f"{escenario}_{semilla}_verdad.csv")
    conocida = escenario == "nominal"
    sin = sintonia(variante, puerta_conocida=conocida)
    Q = sin["Q"].copy()
    Q[1, 1] *= alfa
    mod = modelo_discreto(variante)
    x0, P0 = inicial(serie, variante, sin["R"])
    return metricas(kalman(serie, mod, x0, P0, Q, sin["R"]), xv, dv)


if __name__ == "__main__":
    filas = []
    for variante in ("3", "5", "6"):
        for alfa in ((1,) if variante != "6" else (1, 100)):
            ms = [correr_kf(variante, alfa, e, s) for e in ESC for s in range(101, 106)]
            prom = {k: float(np.mean([m[k] for m in ms])) for k in ("rmse", "sesgo", "ancho", "cobertura", "cobertura_estable")}
            filas.append({"variante": variante, "alfa_Qp": alfa, **prom})
            print(f"variante {variante} alfa {alfa:5d}: RMSE {prom['rmse']:.3f}  sesgo {prom['sesgo']:+.3f}  "
                  f"ancho {prom['ancho']:.2f}  cobertura {prom['cobertura']:.2f} (estable {prom['cobertura_estable']:.2f})")
    json.dump(filas, open(RES / "desarrollo_barrido.json", "w"), indent=1)
