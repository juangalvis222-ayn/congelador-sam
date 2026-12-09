# Congelador de medicamentos · SAM 2026-2 (Exámenes 2 y 3)

Sistemas Avanzados de Medición · Maestría en Ingeniería Eléctrica · UTP
Autor: **Juan Diego García Galvis** (código 1193227751) · trabajo individual.

| Rama | Contenido |
|---|---|
| `examen-2` | Gemelo digital, cadena de medida, calibración, presupuesto de incertidumbre y Monte Carlo (`examen2/`) |
| `examen-3` | Kalman lineal y filtro de partículas sobre el Simulador de referencia del docente (`examen3/`) |

`comun/modelo.py` contiene el modelo térmico de la separata (balances de aire, producto y pared,
matrices A(d), B(d), discretización exacta por modo y análisis de observabilidad).

## Requisitos

Python 3.10+ con `numpy`, `scipy` y `matplotlib` (`pip install -r requirements.txt`).

## Reproducir el examen 3

Desde la raíz del repositorio (≈ 8 min en total en un portátil):

```bash
python examen3/generar_datos.py   # simulador de referencia: semillas 101-105 (desarrollo) y 201-205 (prueba), 4 escenarios  (≈10 s)
python examen3/verificaciones.py  # equilibrio, discretización vs RK4, constantes de tiempo, observabilidad
python examen3/sintonia.py        # estadística de sensores y Q empírica (solo desarrollo)
python examen3/desarrollo.py      # elección del modelo del KF y de la configuración del PF; cierra config.json  (≈3 min)
python examen3/control_pf.py      # pruebas de control del PF frente al KF (5000 y 20 000 partículas)
python examen3/experimentos.py    # evaluación final en prueba -> resultados/tabla_metodos.csv  (≈3 min)
python examen3/figuras.py         # figuras 1-4 y análisis de convergencia temporal
python examen3/informe/construir_informe.py   # informe HTML/PDF con los números de resultados/
python examen3/informe/latex/tabla_resultados.py  # Tabla II de la versión LaTeX (IEEEtran, Overleaf)
```

- Los CSV de `examen3/datos/` no se versionan: se regeneran exactamente con `generar_datos.py` (semillas fijas).
- Todas las métricas son deterministas. Solo `resultados/tiempos.csv` (µs por muestra) depende de la máquina.
- `experimentos.py` solo lee `resultados/config.json`; la configuración se decide en `desarrollo.py` con semillas de desarrollo.
- Versiones usadas: Python 3.12, numpy 2.4, scipy 1.15, matplotlib 3.10.

## Procedencia y uso de IA

`examen3/referencia/` es el *Simulador de referencia para el examen 3* entregado por el docente, sin
modificaciones. El código propio se desarrolló con apoyo de un asistente de IA (Claude) bajo mi
dirección; cada etapa se verificó con pruebas físicas, comparación con la verdad simulada en semillas
de desarrollo y una prueba de control (filtro de partículas frente a Kalman con 5000 partículas; degeneración con 20 000 en el modelo de 6 estados).
