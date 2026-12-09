# Examen 2 · Gemelo digital e incertidumbre (SAM 2026-2, UTP)

Congelador de medicamentos simulado: gemelo térmico de 3 estados (aire, producto, pared), cadena de
medida (RTD, NTC, pared, divisor, ADC 16 bits), calibración/validación, propagación de
incertidumbre (lineal vs Monte Carlo) y experimentos Monte Carlo con semillas de desarrollo y prueba.

## Ejecución
```bash
pip install -r examen2/requirements.txt      # numpy, scipy, matplotlib
python examen2/ejecutar_todo.py              # regenera todo en examen2/resultados/ (~1.5–2 min)
```
Cada paso también puede ejecutarse solo (`python examen2/paso3_medicion.py`, etc.); los pasos 5 y 6
deben correr en orden (el 6 lee la configuración cerrada por el 5). Probado con Python 3.12,
numpy 2.4, scipy 1.15, matplotlib 3.10. Usa `comun/modelo.py` (compartido con el examen 3).

## Semillas
- Desarrollo (ajustes, elección de modelo de calibración, pesos de fusión, intervalos): 101–105.
- Prueba (solo evaluación final, con `resultados/config_cerrada.json` ya escrito): 201–205.
- Cada semilla s genera 160 trayectorias; corrientes: s (física, Te, sensores, puertas),
  s+10000 (ruido por muestra), s+20000 (baños de calibración). Las 800 trayectorias se intercalan
  por semilla para que los subconjuntos 100/200/400 sean representativos.
- Paso 4: 401–402; paso 3 (unidad de ejemplo y elección NTC): 1 y 7; paso 2: 101.

## Módulos
| Archivo | Contenido |
|---|---|
| `config.py` | rutas, horizonte (12 h), paso (1 s), muestreo (10 s), semillas, estilo de figuras |
| `gemelo.py` | simulador vectorizado (RK4, termostato, puerta, falla), discretización exacta de referencia, sorteos por trayectoria |
| `medicion.py` | sensores RTD/NTC, divisor, ADC 16 bits con saturación, reconstrucción, resolución |
| `calibracion.py` | baños virtuales (−40/−30/−20/−10), validación (−35/−25/−15), ajuste por canal |
| `incertidumbre.py` | fuentes, función de medida y = f(θ), jacobiano numérico |
| `montecarlo.py` | lote Monte Carlo con números aleatorios comunes, métricas de medición y de riesgo |
| `paso1_gemelo.py` | pruebas físicas con `assert` y convergencia temporal → `fig2_gemelo.png` |
| `paso2_operacion.py` | apertura manual 60 s vs cerrada, fuga por sello, aperturas aleatorias → `fig3_puerta.png` |
| `paso3_medicion.py` | cadena por etapas, resolución/saturación, calibración/validación → `fig4_cadena_medida.png` |
| `paso4_incertidumbre.py` | Σy ≈ J Σθ Jᵀ vs Monte Carlo, Vref común, rango de validez → `fig5_incertidumbre.png` |
| `paso5_experimentos.py` | (a) nominal, (b) fuga ×2, (c) fusión; falla 2 h; convergencia → `fig6_montecarlo_falla.png` |
| `paso6_validacion.py` | evaluación en semillas de prueba, meta metrológica, decisión → `fig7_validacion.png` |
| `informe/latex/` | versión LaTeX (IEEEtran) para Overleaf: `main.tex`, figuras y filas de tablas generadas con `tablas_e2.py` desde `resultados/` |
| `informe/construir_informe.py` | llena `informe/plantilla_informe_E2.html` con los números de `resultados/` y genera el PDF con Chrome |
| `ejecutar_todo.py` | punto de entrada único |

## Resultados (`resultados/`)
Figuras `fig2`–`fig7` (PNG a tamaño de impresión, 250 dpi; la Fig. 1 del informe es el diagrama de
bloques en SVG dentro de la plantilla (TikZ en la versión LaTeX); el informe usa `fig2`, `fig4`, `fig6` y `fig7` como Figs. 2–5, y
`fig3_puerta` y `fig5_incertidumbre` quedan como material de apoyo) y tablas CSV/JSON con todos los números del informe
(`paso*_*.csv/json`, `config_cerrada.json`). Los resultados son deterministas byte a byte; los
tiempos de cómputo, que varían entre corridas, se guardan aparte en `tiempos_ejecucion.json`.
No se guarda log: la salida de consola es solo informativa (`python examen2/ejecutar_todo.py > log.txt`
si se quiere conservar).

Informe: `python examen2/informe/construir_informe.py` genera `informe/informe_E2.html` y
`informe/Informe_E2_JuanDiegoGarcia.pdf` (requiere Google Chrome). Problemas encontrados durante el desarrollo en `BITACORA.md`.

## Supuestos principales
- El termostato actúa sobre la Ta verdadera (igual que el simulador de referencia del docente).
- La puerta se evalúa al inicio de cada paso de 1 s; las entradas son constantes dentro del paso.
- Los sensores no tienen dinámica (separata); sesgo y ruido se suman a la temperatura antes del sensor.
- Vref es común a divisor y ADC: su error se cancela. La tolerancia ±1 % usada en el paso 4 es un
  supuesto didáctico solo para mostrar la cancelación (la separata no la fija).
- El intervalo 95 % de cada lectura es ±1.96·u, con u del presupuesto lineal (crudo) o
  ruido + incertidumbre de la curva de calibración (calibrado).
