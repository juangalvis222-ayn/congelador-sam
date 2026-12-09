"""Verificaciones del modelo usado por los filtros -> resultados/verificaciones.json

- Equilibrio: todas las temperaturas iguales al ambiente y qc = 0 => derivadas nulas.
- Discretización exacta (matriz aumentada) frente a 10 pasos RK4 de 1 s.
- Constantes de tiempo del modelo nominal.
- Observabilidad de los modelos de 3 y 6 estados y dirección no observable del de 6 (puerta cerrada y abierta).
Uso:  python examen3/verificaciones.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun.modelo import X0, derivada, discretizar, matrices, observabilidad, rk4  # noqa: E402
from filtros import modelo_discreto  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

AQUI = Path(__file__).resolve().parent
out = {}
x_eq = np.array([25.0, 25.0, 25.0])
out["equilibrio_max_derivada"] = float(np.max(np.abs(derivada(x_eq, np.array([0.0, 25.0])))))
A, B = matrices()
F, Bd = discretizar(A, B, 10.0)
u = np.array([250.0, 25.0])
xb = X0.copy()
for _ in range(10):
    xb = rk4(xb, u, 1.0)
out["exacta_vs_rk4_max_C"] = float(np.max(np.abs(F @ X0 + Bd @ u - xb)))
out["constantes_tiempo_h"] = sorted(float(v) for v in -1 / np.linalg.eigvals(A).real / 3600)
for v in ("3", "6"):
    m = modelo_discreto(v)
    for d in (0, 1):
        O, r, c = observabilidad(m.F[d], m.H)
        e = {"rango": r, "n": m.n, "cond": float(c)}
        if r < m.n:
            nul = np.linalg.svd(O)[2][-1]
            nul = nul / np.max(np.abs(nul))
            e["direccion_nula_[Ta,Tp,Tw,ba,bw,qd]"] = [round(float(x), 3) for x in nul]
        out[f"observabilidad_{v}_puerta_{d}"] = e
json.dump(out, open(AQUI / "resultados" / "verificaciones.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
