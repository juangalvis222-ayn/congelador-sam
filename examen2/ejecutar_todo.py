"""Punto de entrada único del examen 2: regenera todas las figuras y tablas en resultados/.

Uso (desde la raíz del repositorio o desde examen2/):
    python examen2/ejecutar_todo.py
Semillas fijas (ver README): desarrollo 101–105 (pasos 2, 3 y 5), auxiliares 1 y 7 (unidad de
ejemplo y elección NTC, paso 3) y 401–402 (paso 4); prueba 201–205 (solo paso 6).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import paso1_gemelo, paso2_operacion, paso3_medicion, paso4_incertidumbre  # noqa: E402
import paso5_experimentos, paso6_validacion  # noqa: E402


def main():
    t0 = time.time()
    tiempos = {}
    for nombre, mod in (("paso1", paso1_gemelo), ("paso2", paso2_operacion), ("paso3", paso3_medicion),
                        ("paso4", paso4_incertidumbre), ("paso5", paso5_experimentos), ("paso6", paso6_validacion)):
        t = time.time()
        print(f"\n===== {nombre} =====")
        mod.main()
        tiempos[nombre] = round(time.time() - t, 1)
    tiempos["total"] = round(time.time() - t0, 1)
    config.guardar_json("tiempos_ejecucion.json", tiempos)
    print("\nTiempos [s]:", tiempos)


if __name__ == "__main__":
    main()
