"""Experimentos del examen 3 sobre semillas de PRUEBA (201-205), con la configuración cerrada en
desarrollo (101-105). Genera resultados/tabla_metodos.csv, resultados/*.json y las figuras.

Métodos (mismas mediciones, potencia, ambiente y, solo en nominal, puerta):
  ingenuo   lectura RTD del aire como aproximación de Tp (magnitudes distintas)
  KF-3      Kalman con el modelo del enunciado (3 estados)
  PF-3/200  partículas bootstrap, mismo modelo, 200 partículas
  PF-3/1000 partículas bootstrap, mismo modelo, 1000 partículas
  KF-6      Kalman aumentado (sesgos de sensor + perturbación de calor), elegido en desarrollo
  PF-6/1000 partículas con el modelo aumentado (Liu-West + dinámica artificial), para mostrar
            la degeneración en estados estáticos
Uso:  python examen3/experimentos.py
"""
import csv
import json
import time
from pathlib import Path

import numpy as np

from evaluacion import alarmas, metricas, metricas_ingenuo
from filtros import kalman, leer_mediciones, leer_verdad, modelo_discreto, particulas
from sintonia import inicial, sintonia

AQUI = Path(__file__).resolve().parent
DATOS, RES = AQUI / "datos", AQUI / "resultados"
RES.mkdir(exist_ok=True)
ESCENARIOS = ("nominal", "puerta_oculta", "perdida", "falla")
PRUEBA = range(201, 206)
CONFIG = {
    "semillas_desarrollo": [101, 102, 103, 104, 105], "semillas_prueba": list(PRUEBA),
    "variante_final": "6", "liu_west_a": 0.95,
    "Q_artificial_PF6": {"sigma_sesgo_C_por_paso": 0.003, "sigma_qd_W_por_paso": 0.1, "sigma_Tp_C_por_paso": 0.002},
    "descartar_primera_hora": True, "semilla_PF": 7,
}


def correr(escenario, semilla, guardar=False):
    serie = leer_mediciones(DATOS / f"{escenario}_{semilla}_mediciones.csv")
    xv, dv = leer_verdad(DATOS / f"{escenario}_{semilla}_verdad.csv")   # SOLO para evaluar
    conocida = escenario == "nominal"
    out, est_guardadas = {}, {}

    out["ingenuo"] = metricas_ingenuo(serie.z[:, 0], xv)

    s3 = sintonia("3", conocida)
    m3 = modelo_discreto("3")
    x0, P0 = inicial(serie, "3", s3["R"])
    e = kalman(serie, m3, x0, P0, s3["Q"], s3["R"])
    out["KF-3"] = {**metricas(e, xv, dv), **alarmas(e, xv)}
    est_guardadas["KF-3"] = e
    for N in (200, 1000):
        e = particulas(serie, m3, x0, P0, s3["Q"], s3["R"], N=N, semilla=CONFIG["semilla_PF"])
        out[f"PF-3/{N}"] = {**metricas(e, xv, dv), **alarmas(e, xv),
                            "neff_medio": float(np.mean(e.extra["neff"])),
                            "remuestreos": int(e.extra["remuestreos"].sum())}
        est_guardadas[f"PF-3/{N}"] = e

    s6 = sintonia("6", conocida)
    m6 = modelo_discreto("6")
    x0, P0 = inicial(serie, "6", s6["R"])
    e = kalman(serie, m6, x0, P0, s6["Q"], s6["R"])
    out["KF-6"] = {**metricas(e, xv, dv), **alarmas(e, xv),
                   "nis_medio": float(np.nanmean(e.extra["nis"]))}
    est_guardadas["KF-6"] = e
    Qa = s6["Q"].copy()
    qa = CONFIG["Q_artificial_PF6"]
    Qa[3, 3] = Qa[4, 4] = qa["sigma_sesgo_C_por_paso"] ** 2
    Qa[5, 5] = qa["sigma_qd_W_por_paso"] ** 2
    Qa[1, 1] += qa["sigma_Tp_C_por_paso"] ** 2
    e = particulas(serie, m6, x0, P0, Qa, s6["R"], N=1000, semilla=CONFIG["semilla_PF"],
                   a_liu_west=CONFIG["liu_west_a"])
    out["PF-6/1000"] = {**metricas(e, xv, dv), **alarmas(e, xv),
                        "neff_medio": float(np.mean(e.extra["neff"])),
                        "remuestreos": int(e.extra["remuestreos"].sum())}
    est_guardadas["PF-6/1000"] = e
    if guardar:
        return out, est_guardadas, serie, xv, dv
    return out


if __name__ == "__main__":
    json.dump(CONFIG, open(RES / "config.json", "w"), indent=1)
    t0 = time.time()
    todo = {}
    for esc in ESCENARIOS:
        for s in PRUEBA:
            todo[f"{esc}_{s}"] = correr(esc, s)
            print(f"{esc}_{s} listo ({time.time() - t0:.0f} s)")
    json.dump(todo, open(RES / "prueba_por_semilla.json", "w"), indent=1)

    metodos = ["ingenuo", "KF-3", "PF-3/200", "PF-3/1000", "KF-6", "PF-6/1000"]
    campos = ["rmse", "sesgo", "ancho", "cobertura", "cobertura_estable", "cumple_ancho_estable",
              "us_por_muestra", "fallas", "falsas", "omisiones", "neff_medio", "remuestreos", "nis_medio"]
    filas = []
    for esc in ESCENARIOS:
        for m in metodos:
            vals = [todo[f"{esc}_{s}"][m] for s in PRUEBA]
            fila = {"escenario": esc, "metodo": m}
            for c in campos:
                v = [x[c] for x in vals if c in x and x[c] is not None and not (isinstance(x[c], float) and np.isnan(x[c]))]
                fila[c] = round(float(np.mean(v)), 4) if v else ""
            filas.append(fila)
    with open(RES / "tabla_metodos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["escenario", "metodo"] + campos)
        w.writeheader()
        w.writerows(filas)
    for f in filas:
        print(f"{f['escenario']:14s} {f['metodo']:10s} RMSE {f['rmse']!s:7} sesgo {f['sesgo']!s:8} "
              f"ancho {f['ancho']!s:7} cob {f['cobertura']!s:6} us {f['us_por_muestra']!s:8}")
    exc = {k: v["KF-6"]["excursion_real"] for k, v in todo.items()}
    print("¿Alguna excursión real de Tp fuera de [-50,-15]?", any(exc.values()),
          "| Tp máx en falla:", max(v["KF-6"]["tp_max"] for k, v in todo.items() if k.startswith("falla")))
