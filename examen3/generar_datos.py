"""Genera los datos del examen 3 con el Simulador de referencia (procedencia: ZIP del docente).

Semillas 101-105 (desarrollo) y 201-205 (prueba) en los 4 escenarios, con dt = 1 s.
Además genera la semilla 101 nominal con dt = 0.5 s para comprobar convergencia temporal.
Uso:  python examen3/generar_datos.py
"""
import contextlib
import io
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "referencia"))
from simulador_referencia_examen_3 import simulate  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

DATOS = AQUI / "datos"
ESCENARIOS = ("nominal", "puerta_oculta", "perdida", "falla")
SEMILLAS = list(range(101, 106)) + list(range(201, 206))

if __name__ == "__main__":
    for s in SEMILLAS:
        for e in ESCENARIOS:
            with contextlib.redirect_stdout(io.StringIO()):
                simulate(s, e, str(DATOS), 1.0)
    simulate(101, "nominal", str(DATOS / "dt_0p5"), 0.5)
    print("Datos generados en", DATOS)
