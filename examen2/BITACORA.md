# Bitácora de desarrollo · Examen 2 (gemelo digital e incertidumbre)

Registro honesto de los problemas encontrados y cómo se corrigieron, en el orden en que aparecieron.

## 1. Convergencia temporal en lazo cerrado (paso 1)
- **Qué pasó:** la primera prueba de convergencia comparaba punto a punto Ta con paso 1 s y 0,5 s
  y exigía una diferencia < 0,05 °C. Falló: diferencia máxima de **2,01 °C** en Ta (pero solo
  0,006 °C en Tp y 0,022 °C en Tw).
- **Causa:** el termostato se evalúa en cada paso; con 0,5 s el instante de conmutación cambia hasta
  medio paso, y tras ~128 ciclos la fase del ciclo límite se desplaza. Dos trayectorias del mismo
  ciclo desfasadas difieren en hasta toda la amplitud de la banda (2 °C). No es un error del integrador.
- **Corrección:** la convergencia se verifica (a) en lazo abierto con la misma entrada (diferencia
  < 1e-6 °C) y frente a la discretización exacta por modo, y (b) en lazo cerrado con estadísticos
  del ciclo (ciclo de trabajo, periodo, Ta media, Tp media/final) y con Tp y Tw punto a punto.

## 2. Límites de saturación del ADC (paso 3)
- **Qué pasó:** la primera versión buscaba por bisección la temperatura en la que el código llega
  a 0 o a 65535. Produjo advertencias de desbordamiento en `exp` (NTC a temperaturas extremas),
  la dirección de búsqueda quedó mal para la NTC (su código DECRECE con T) y devolvió `nan`.
  Además, la estimación a mano previa (≈ −80 °C para la NTC) estaba mal: se había usado
  Rlim = 100 Ω en vez de 100 kΩ.
- **Corrección:** se reemplazó por la inversión analítica de los umbrales del ADC:
  n = 0 ⇔ R < Rlim·0,5/(65535 − 0,5) y n = 65535 ⇔ R ≥ Rlim·(65535 − 0,5)/0.5, seguida de la
  inversión nominal del sensor. Resultado: NTC llega a fondo de escala por debajo de −128,6 °C; la
  RTD solo llega a código 0 a −259,7 °C (fuera de todo rango físico útil).

## 3. Histograma "dentado" de la RTD cruda (paso 4)
- **Qué pasó:** el histograma Monte Carlo de la RTD cruda salía en sierra.
- **Causa:** aliasing entre el ancho de clase (0,023 °C) y la resolución de la RTD (0,0144 °C/LSB):
  cada clase contenía 1 o 2 niveles cuantizados. No era un error de la cadena.
- **Corrección:** ancho de clase = 4 LSB de la RTD.

## 4. Recuperación del producto "nunca" ocurría (paso 5)
- **Qué pasó:** se definió la recuperación de Tp como volver a 0,5 °C de su valor al iniciar la falla.
  Solo 1 de 800 trayectorias lo lograba antes de las 12 h y la mediana salía `nan`.
- **Causa:** física, no de código: tras la falla el aire vuelve a la banda en ~4 min, pero el
  producto se relaja con τ = Cp/Gap ≈ 5,6 h; 1,8 °C de subida tardan más de 6 h en bajar a 0,5 °C.
- **Corrección:** se reporta la fracción recuperada (censura), un umbral adicional de 1 °C y
  ΔTp(12 h) − Tp(4 h).

## 5. Cero excursiones del producto (pasos 5 y 6)
- **Qué pasó:** P(Tp fuera de [−50, −15] °C) = 0 en todos los escenarios y tamaños; su error
  Monte Carlo binomial es 0 y no sirve para ver la convergencia.
- **Decisión:** se reporta la ausencia con la cota superior 95 % de la "regla del tres" (3/N) y se
  vigila además P(Ta máx > −15 °C) y los percentiles 95/97.5 de Tp máx y Ta máx con error por
  bootstrap. Se agregó un barrido de duración de la falla para medir el margen real.

## 6. Métricas iguales en condición estable y perturbada (paso 6)
- **Qué pasó:** sesgo, RMSE y cobertura del aire salieron casi idénticos con puerta cerrada ≥ 10 min
  y en condición perturbada.
- **Causa:** en la separata los sensores no tienen dinámica (leen Ta instantáneamente) y el error de
  medida no depende del estado. Es un resultado correcto, no un error.
- **Acción:** se añadió la métrica "lectura de aire usada como Tp" (aproximación ingenua), donde la
  condición sí importa; motiva la estimación de estado del examen 3.

## 7. Detalles menores
- `boxplot(labels=...)` está obsoleto en Matplotlib 3.10 → `tick_labels=`.
- Leyendas superpuestas a las curvas en `fig2_gemelo.png` y `fig7_validacion.png` (Figs. 2 y 5 del informe); se reubicaron.

## 8. Correcciones tras la revisión por pares (dos revisores, "aprobado con cambios menores")
- **Elección del modelo de la NTC sin tocar la validación.** La primera versión comparaba los modelos
  "lineal en T" y "lineal en 1/T" con errores que incluían los baños de validación (−35/−25/−15 °C),
  lo que contamina la validación. Ahora se decide con el residuo en los 4 baños de calibración y con
  puntos de comprobación que no son de validación (−50, −5 y 0 °C), sin ruido. Gana el ajuste en 1/T
  (residuo máx. 0,0011 vs 0,0022 °C; 0,0040 vs 0,0092 °C a 0 °C) y un `assert` comprueba que coincide
  con el modelo configurado. La decisión no cambió.
- **`medir_lote(calib=...)`** aplicaba a + b·T a todos los canales, incorrecto para la NTC (ajuste en
  1/T). No se usaba en ningún resultado, pero era una trampa: se eliminó; la corrección pasa siempre
  por `calibracion.aplicar`.
- **Barrido de duración de la falla:** las puertas se generaban solo hasta 12 h aunque el horizonte
  llegara a 14 h (sin aperturas entre 12 y 14 h). Ahora se generan sobre el horizonte extendido.
  Resultado actualizado: 0/200 excursiones con 6 h, 1,0 % con 7 h y 39,5 % con 8 h.
- **Error Monte Carlo de percentiles con N = 100:** el bootstrap del percentil 97,5 depende de 2–3
  valores extremos. Se añadió un IC 95 % por estadísticos de orden; con N = 100 su cota superior
  queda abierta (mayor que el máximo observado), lo que muestra que N = 100 no basta para ese percentil.
- Limpieza: código muerto, constantes mágicas, impresiones con listas por comprensión, nombre de
  variable engañoso en `simular_exacta`; el calor de la apertura se reporta como calor ADICIONAL (solo
  G_d). Los tiempos de cómputo salieron de los JSON de resultados (determinismo byte a byte) y se
  eliminó el archivo `.npz` y el log.
- Figuras rehechas a tamaño de impresión (fuente ≥ 7,5 pt a escala 1:1), etiquetas en español, coma
  decimal, eje de la convergencia hasta 10¹ para ver el punto de 2,01 °C, leyendas fuera de las curvas.
