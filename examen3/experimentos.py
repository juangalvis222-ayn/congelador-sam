"""Evaluación final del examen 3 sobre semillas de PRUEBA (201-205).

Lee la configuración cerrada en desarrollo (resultados/config.json, escrita por desarrollo.py) y
no la modifica. Todos los métodos reciben las mismas mediciones, potencia, ambiente y, solo en el
escenario nominal, el registro de puerta.

Métodos:
  ingenuo    lectura RTD del aire como aproximación de Tp (magnitudes distintas)
  KF-3       Kalman con el modelo del enunciado (3 estados)
  PF-3/200   partículas bootstrap, mismo modelo, 200 partículas
  PF-3/1000  partículas bootstrap, mismo modelo, 1000 partículas
  KF-6       Kalman aumentado (sesgos de sensor + perturbación de calor), elegido en desarrollo
  PF-6/1000  partículas con el modelo aumentado, núcleo Liu-West y dinámica artificial elegidos
             en desarrollo
Los PF se repiten con 3 semillas aleatorias; se reporta la media y la dispersión entre semillas.

Salidas: resultados/tabla_metodos.csv, prueba_por_semilla.json, tiempos.csv (costo por muestra,
depende de la máquina) y sensibilidad_alarmas.json.
Uso:  python examen3/experimentos.py      (≈ 3 min)
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from evaluacion import alarmas, metricas, metricas_ingenuo
from filtros import kalman, leer_mediciones, leer_verdad, modelo_discreto, particulas
from sintonia import inicial, sintonia

sys.stdout.reconfigure(encoding="utf-8")
AQUI = Path(__file__).resolve().parent
DATOS, RES = AQUI / "datos", AQUI / "resultados"
ESCENARIOS = ("nominal", "puerta_oculta", "perdida", "falla")
METODOS = ["ingenuo", "KF-3", "PF-3/200", "PF-3/1000", "KF-6", "PF-6/1000"]
CONFIG = json.load(open(RES / "config.json", encoding="utf-8"))
PRUEBA = CONFIG["semillas_prueba"]
RANGO_SENSIBILIDAD = (-50.0, -23.5)   # límite superior estricto SOLO para ejercitar las alarmas


def _limpio(v):
    """JSON estándar: NaN/inf -> None."""
    if isinstance(v, dict):
        return {k: _limpio(x) for k, x in v.items()}
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _promedio_pf(lista):
    """Media de las métricas entre semillas del PF y dispersión (desv. estándar) del RMSE y la cobertura."""
    m = {k: float(np.mean([d[k] for d in lista])) for k in lista[0]
         if isinstance(lista[0][k], (int, float)) and not isinstance(lista[0][k], bool)}
    m["rmse_sd_semillas"] = float(np.std([d["rmse"] for d in lista]))
    m["cobertura_sd_semillas"] = float(np.std([d["cobertura"] for d in lista]))
    m["excursion_real"] = lista[0]["excursion_real"]
    return m


def correr(escenario, semilla, guardar=False):
    serie = leer_mediciones(DATOS / f"{escenario}_{semilla}_mediciones.csv")
    xv, dv = leer_verdad(DATOS / f"{escenario}_{semilla}_verdad.csv")   # SOLO para evaluar
    conocida = escenario == "nominal"
    out, est = {"ingenuo": metricas_ingenuo(serie.z[:, 0], xv)}, {}
    sens = {}

    s3, m3 = sintonia("3", conocida), modelo_discreto("3")
    x0, P0 = inicial(serie, "3", s3["R"])
    e = kalman(serie, m3, x0, P0, s3["Q"], s3["R"])
    out["KF-3"], est["KF-3"] = {**metricas(e, xv, dv), **alarmas(e, xv)}, e
    for N in (200, 1000):
        corridas = []
        for sp in CONFIG["semillas_PF"]:
            e = particulas(serie, m3, x0, P0, s3["Q"], s3["R"], N=N, semilla=sp)
            corridas.append({**metricas(e, xv, dv), **alarmas(e, xv),
                             "neff_medio": float(np.mean(e.extra["neff"])),
                             "remuestreos": int(e.extra["remuestreos"].sum())})
            est.setdefault(f"PF-3/{N}", e)
        out[f"PF-3/{N}"] = _promedio_pf(corridas)

    v = CONFIG["variante_final"]
    s6, m6 = sintonia(v, conocida), modelo_discreto(v)
    x0, P0 = inicial(serie, v, s6["R"])
    e = kalman(serie, m6, x0, P0, s6["Q"], s6["R"])
    out["KF-6"] = {**metricas(e, xv, dv), **alarmas(e, xv), "nis_medio": float(np.nanmean(e.extra["nis"]))}
    est["KF-6"] = e
    sens["KF-6"] = alarmas(e, xv, rango=RANGO_SENSIBILIDAD)
    qa = CONFIG["Q_artificial_PF6"]
    Qa = s6["Q"].copy()
    Qa[3, 3] = Qa[4, 4] = qa["sigma_sesgo_C_por_paso"] ** 2
    Qa[5, 5] = qa["sigma_qd_W_por_paso"] ** 2
    Qa[1, 1] += qa["sigma_Tp_C_por_paso"] ** 2
    corridas = []
    for sp in CONFIG["semillas_PF"]:
        e = particulas(serie, m6, x0, P0, Qa, s6["R"], N=1000, semilla=sp, a_liu_west=CONFIG["liu_west_a"])
        corridas.append({**metricas(e, xv, dv), **alarmas(e, xv),
                         "neff_medio": float(np.mean(e.extra["neff"])),
                         "remuestreos": int(e.extra["remuestreos"].sum())})
        est.setdefault("PF-6/1000", e)
        if "PF-6/1000" not in sens:
            sens["PF-6/1000"] = alarmas(e, xv, rango=RANGO_SENSIBILIDAD)
    out["PF-6/1000"] = _promedio_pf(corridas)
    if guardar:
        return out, est, serie, xv, dv
    return out, sens


if __name__ == "__main__":
    todo, sensibilidad = {}, {}
    for esc in ESCENARIOS:
        for s in PRUEBA:
            todo[f"{esc}_{s}"], sensibilidad[f"{esc}_{s}"] = correr(esc, s)
            print(f"{esc}_{s} listo")
    json.dump(_limpio(todo), open(RES / "prueba_por_semilla.json", "w", encoding="utf-8"), indent=1)

    campos = ["rmse", "sesgo", "ancho", "ancho_ultima_hora", "cobertura", "cobertura_estable",
              "cumple_ancho_estable", "fallas", "falsas", "omisiones", "neff_medio", "remuestreos",
              "nis_medio", "rmse_sd_semillas", "cobertura_sd_semillas"]
    filas, tiempos = [], []
    for esc in ESCENARIOS:
        for m in METODOS:
            vals = [todo[f"{esc}_{s}"][m] for s in PRUEBA]
            fila = {"escenario": esc, "metodo": m}
            for c in campos:
                v = [x[c] for x in vals if c in x and x[c] is not None and math.isfinite(x[c])]
                fila[c] = round(float(np.mean(v)), 4) if v else ""
            filas.append(fila)
            us = [x["us_por_muestra"] for x in vals if "us_por_muestra" in x]
            if us:
                tiempos.append({"escenario": esc, "metodo": m, "us_por_muestra": round(float(np.mean(us)), 1)})
    with open(RES / "tabla_metodos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["escenario", "metodo"] + campos)
        w.writeheader()
        w.writerows(filas)
    with open(RES / "tiempos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["escenario", "metodo", "us_por_muestra"])
        w.writeheader()
        w.writerows(tiempos)
    for f in filas:
        print(f"{f['escenario']:14s} {f['metodo']:10s} RMSE {f['rmse']!s:7} sesgo {f['sesgo']!s:8} "
              f"ancho {f['ancho']!s:7} últ.h {f['ancho_ultima_hora']!s:7} cob {f['cobertura']!s:6}")
    sv = [d for k, d in sensibilidad.items() if k.startswith("falla")]
    resumen = {}
    for m in ("KF-6", "PF-6/1000"):
        r = [d[m] for d in sv]
        resumen[m] = {
            "corridas_con_excursion": sum(x["excursion_real"] for x in r),
            "muestras_excursion": sum(x["muestras_excursion"] for x in r),
            "omisiones": sum(x["omisiones"] for x in r), "falsas": sum(x["falsas"] for x in r),
            "avisos_sin_excursion": sum(x["avisos_sin_excursion"] for x in r),
            "demora_media_min": float(np.mean([x["demora_min"] for x in r if x["excursion_real"]])),
            "demora_aviso_media_min": float(np.mean([x["demora_aviso_min"] for x in r if x["excursion_real"]]))}
        print(f"Sensibilidad {RANGO_SENSIBILIDAD} (falla), {m}: {resumen[m]}")
    json.dump(_limpio({"rango_sensibilidad": RANGO_SENSIBILIDAD, "resumen_falla": resumen,
                       "por_corrida": sensibilidad}),
              open(RES / "sensibilidad_alarmas.json", "w", encoding="utf-8"), indent=1)
