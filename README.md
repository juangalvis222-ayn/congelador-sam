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

## Reproducir el examen 2

Desde la raíz del repositorio (1–2 min; detalle en `examen2/README.md`):

```bash
python examen2/ejecutar_todo.py                 # pasos 1-6 -> examen2/resultados/ (figuras, CSV, JSON)
python examen2/informe/latex/tablas_e2.py       # filas de las tablas del informe LaTeX (IEEEtran, Overleaf)
```

- Semillas de desarrollo 101–105; la configuración se cierra en `resultados/config_cerrada.json` antes de evaluar las de prueba 201–205.
- Todas las métricas son deterministas.

## Reproducir el examen 3

```bash
python examen3/generar_datos.py   # simulador de referencia: semillas 101-105 (desarrollo) y 201-205 (prueba), 4 escenarios
python examen3/sintonia.py        # estadística de sensores y Q empírica (solo desarrollo)
python examen3/desarrollo.py      # elección del modelo del filtro (solo desarrollo)
python examen3/experimentos.py    # evaluación final en prueba -> examen3/resultados/tabla_metodos.csv
python examen3/figuras.py         # figuras y análisis de observabilidad / convergencia temporal
```

Los CSV de `examen3/datos/` no se versionan: se regeneran exactamente con `generar_datos.py`
(semillas fijas). La configuración cerrada antes de evaluar prueba queda en `examen3/resultados/config.json`.

## Procedencia y uso de IA

`examen3/referencia/` es el *Simulador de referencia para el examen 3* entregado por el docente, sin
modificaciones. El código propio se desarrolló con apoyo de un asistente de IA (Claude) bajo mi
dirección; cada etapa se verificó con pruebas físicas, comparación con la verdad simulada en semillas
de desarrollo y una prueba de control (filtro de partículas frente a Kalman con 20 000 partículas).
