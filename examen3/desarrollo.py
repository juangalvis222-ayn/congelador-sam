"""Decisiones de diseño SOLO con semillas de desarrollo (101-105). Las de prueba no se tocan.

1. Kalman: variante de estado (3, 5, 6) y factor de inflado alfa de Q del producto.
2. Partículas sobre el modelo elegido: núcleo Liu-West (a) y dinámica artificial de los estados
   casi estáticos. Se elige la configuración con mayor cobertura media en desarrollo.
Escribe resultados/desarrollo_barrido.json, resultados/desarrollo_pf.json y cierra
resultados/config.json, que experimentos.py solo lee.
Uso:  python examen3/desarrollo.py      (≈ 3 min)
"""
import json
import sys
from pathlib import Path

import numpy as np

from evaluacion import metricas
from filtros import kalman, leer_mediciones, leer_verdad, modelo_discreto, particulas
from sintonia import inicial, sintonia

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
DATOS, RES = AQUI / "datos", AQUI / "resultados"
RES.mkdir(exist_ok=True)
ESC = ("nominal", "puerta_oculta", "perdida", "falla")
DESARROLLO = range(101, 106)
NIVELES_PF = {  # dinámica artificial por paso de 10 s
    "baja": {"sigma_sesgo_C_por_paso": 0.002, "sigma_qd_W_por_paso": 0.05, "sigma_Tp_C_por_paso": 0.001},
    "media": {"sigma_sesgo_C_por_paso": 0.003, "sigma_qd_W_por_paso": 0.1, "sigma_Tp_C_por_paso": 0.002},
    "alta": {"sigma_sesgo_C_por_paso": 0.005, "sigma_qd_W_por_paso": 0.2, "sigma_Tp_C_por_paso": 0.003},
}


def cargar(escenario, semilla):
    return (leer_mediciones(DATOS / f"{escenario}_{semilla}_mediciones.csv"),
            *leer_verdad(DATOS / f"{escenario}_{semilla}_verdad.csv"))


def q_artificial(Q, nivel):
    Qa = Q.copy()
    Qa[3, 3] = Qa[4, 4] = nivel["sigma_sesgo_C_por_paso"] ** 2
    Qa[5, 5] = nivel["sigma_qd_W_por_paso"] ** 2
    Qa[1, 1] += nivel["sigma_Tp_C_por_paso"] ** 2
    return Qa


def promedio(ms, claves=("rmse", "sesgo", "ancho", "ancho_ultima_hora", "cobertura", "cobertura_estable")):
    return {k: float(np.mean([m[k] for m in ms])) for k in claves}


if __name__ == "__main__":
    # ---------------------------------------------------------------- 1. Kalman
    filas = []
    for variante in ("3", "5", "6"):
        for alfa in (1, 100, 1000):
            ms = []
            for e in ESC:
                for s in DESARROLLO:
                    serie, xv, dv = cargar(e, s)
                    sin = sintonia(variante, puerta_conocida=(e == "nominal"))
                    Q = sin["Q"].copy()
                    Q[1, 1] *= alfa
                    x0, P0 = inicial(serie, variante, sin["R"])
                    ms.append(metricas(kalman(serie, modelo_discreto(variante), x0, P0, Q, sin["R"]), xv, dv))
            p = promedio(ms)
            filas.append({"variante": variante, "alfa_Qp": alfa, **p})
            print(f"KF variante {variante} alfa {alfa:5d}: RMSE {p['rmse']:.3f} sesgo {p['sesgo']:+.3f} "
                  f"ancho {p['ancho']:.2f} cobertura {p['cobertura']:.2f}")
    json.dump(filas, open(RES / "desarrollo_barrido.json", "w", encoding="utf-8"), indent=1)
    mejor_kf = min((f for f in filas if f["alfa_Qp"] == 1), key=lambda f: abs(f["cobertura"] - 0.95))

    # ---------------------------------------------------------------- 2. Partículas (modelo elegido)
    pf = []
    for a in (0.9, 0.95):
        for nombre, nivel in NIVELES_PF.items():
            ms = []
            for e in ESC:
                for s in DESARROLLO:
                    serie, xv, dv = cargar(e, s)
                    sin = sintonia("6", puerta_conocida=(e == "nominal"))
                    x0, P0 = inicial(serie, "6", sin["R"])
                    est = particulas(serie, modelo_discreto("6"), x0, P0, q_artificial(sin["Q"], nivel),
                                     sin["R"], N=1000, semilla=1, a_liu_west=a)
                    ms.append(metricas(est, xv, dv))
            p = promedio(ms)
            pf.append({"a_liu_west": a, "nivel": nombre, **nivel, **p})
            print(f"PF-6 a={a} dinámica {nombre:5s}: RMSE {p['rmse']:.3f} ancho {p['ancho']:.2f} "
                  f"(última h {p['ancho_ultima_hora']:.2f}) cobertura {p['cobertura']:.2f}")
    json.dump(pf, open(RES / "desarrollo_pf.json", "w", encoding="utf-8"), indent=1)
    mejor_pf = max(pf, key=lambda f: f["cobertura"])

    config = {
        "semillas_desarrollo": list(DESARROLLO), "semillas_prueba": list(range(201, 206)),
        "variante_final": mejor_kf["variante"],
        "liu_west_a": mejor_pf["a_liu_west"],
        "Q_artificial_PF6": {k: mejor_pf[k] for k in NIVELES_PF["media"]},
        "semillas_PF": [7, 8, 9], "descartar_primera_hora": True,
        "criterio": "KF: variante con cobertura más cercana a 95 % (alfa=1); PF-6: mayor cobertura en desarrollo",
    }
    json.dump(config, open(RES / "config.json", "w", encoding="utf-8"), indent=1)
    print("Configuración cerrada:", config)
