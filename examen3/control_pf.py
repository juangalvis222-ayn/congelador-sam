"""Pruebas de control del filtro de partículas (desarrollo, semilla 102 nominal) -> resultados/control_pf.json

1. Coherencia de implementación: con el modelo de 3 estados y ruido de proceso apreciable en todos
   los estados, PF con 5000 partículas debe reproducir al KF (caso lineal gaussiano).
2. Degeneración con estados casi estáticos: modelo de 6 estados con N = 1000 y 20 000 durante 600
   muestras (100 min), sin dinámica artificial.
Uso:  python examen3/control_pf.py
"""
import json
import sys
from pathlib import Path

import numpy as np

from filtros import Serie, kalman, leer_mediciones, modelo_discreto, particulas
from sintonia import inicial, sintonia

sys.stdout.reconfigure(encoding="utf-8")

AQUI = Path(__file__).resolve().parent
se = leer_mediciones(AQUI / "datos" / "nominal_102_mediciones.csv")
K = 600
sub = Serie(se.t[:K], se.u[:K], se.z[:K], se.puerta[:K])
out = {"semilla": 102, "escenario": "nominal", "muestras": K}

s3 = sintonia("3", True)
m3 = modelo_discreto("3")
x0, P0 = inicial(sub, "3", s3["R"])
Q = np.diag([0.06 ** 2, 0.02 ** 2, 0.01 ** 2])
kf = kalman(sub, m3, x0, P0, Q, s3["R"])
pf = particulas(sub, m3, x0, P0, Q, s3["R"], N=5000, semilla=3)
out["control_3_estados_N5000"] = [
    {"k": k, "KF_Tp": float(kf.x[k, 1]), "KF_sd": float(np.sqrt(kf.var[k, 1])),
     "PF_Tp": float(pf.x[k, 1]), "PF_sd": float(np.sqrt(pf.var[k, 1]))} for k in (100, 300, 599)]

s6 = sintonia("6", True)
m6 = modelo_discreto("6")
x0, P0 = inicial(sub, "6", s6["R"])
kf6 = kalman(sub, m6, x0, P0, s6["Q"], s6["R"])
filas = []
for N in (1000, 20000):
    pf6 = particulas(sub, m6, x0, P0, s6["Q"], s6["R"], N=N, semilla=3)
    for k in (100, 300, 599):
        filas.append({"N": N, "k": k, "KF_sd_Tp": float(np.sqrt(kf6.var[k, 1])),
                      "PF_sd_Tp": float(np.sqrt(pf6.var[k, 1])),
                      "KF_sd_qd": float(np.sqrt(kf6.var[k, 5])), "PF_sd_qd": float(np.sqrt(pf6.var[k, 5]))})
out["degeneracion_6_estados"] = filas
json.dump(out, open(AQUI / "resultados" / "control_pf.json", "w", encoding="utf-8"), indent=1)
for r in out["control_3_estados_N5000"]:
    print("control k=%d  KF %.3f±%.3f  PF %.3f±%.3f" % (r["k"], r["KF_Tp"], r["KF_sd"], r["PF_Tp"], r["PF_sd"]))
for r in filas:
    print("6 estados N=%5d k=%3d  sd Tp KF %.3f PF %.3f | sd qd KF %.2f PF %.2f" %
          (r["N"], r["k"], r["KF_sd_Tp"], r["PF_sd_Tp"], r["KF_sd_qd"], r["PF_sd_qd"]))
