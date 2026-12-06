# Informe por fases de CRISP-DM

Generado automáticamente por `src/build_report.py` con las cifras del último
`python run_pipeline.py`. Cada fase tiene su cuaderno en `notebooks/`.

## 1. Comprensión del negocio

- **Problema:** en El Espinal, Tolima el productor decide si siembra sin un pronóstico local.
- **Objetivo de datos:** predecir si el SPI-3 del mes siguiente será menor o igual a -1.
- **Horizonte:** 30 días. **Tipo:** clasificación binaria con probabilidad.
- **Criterio de éxito:** superar a la persistencia en recall y F1, con precision de al menos 40 %.

## 2. Comprensión de los datos

- 18 verificaciones de calidad, 0 con hallazgos.
  - Cobertura de la lluvia diaria: 10,463 de 10,956 días (95.5 %)
  - Meses utilizables: 344 de 360
  - Meses de origen "diaria": 340
  - Meses de origen "sin dato": 16
  - Meses de origen "oficial": 4
  - Rango válido: precipitacion_diaria: 0 valores fuera de [0, 300]

**Ventana de trabajo.** Se comparan los dos tramos de treinta años del registro:

| Comprobación | 1965–1996 | 1996–2026 | ¿Cambió? |
|---|---|---|---|
| Lluvia anual | 1,410.0 mm | 1,467.0 mm | No (p = 0.507) |
| Relación con El Niño | r = -0.276 | r = -0.531 | **Sí** (p = 0.025) |

Por eso se trabaja con los últimos 30 años: 1996-09 a 2026-08.

- Clima: 1,448 mm de lluvia al año frente a 1,781 mm de demanda del ambiente (balance -333 mm).
- Eventos: 52 meses en sequía de 320 calculables (16.2 %).

## 3. Preparación de los datos

De 19 variables candidatas: **8 entran**, 3 quedan bajo prueba y 8 se descartan.

| Variable | Decisión | Motivo |
|---|---|---|
| SPI-3 del mes actual | Entra | Paso 0: es la línea base de comparación |
| SPI-1 del mes actual | Entra | Paso 5: reduce el error +2.5 % en el año y +7.0 % en la temporada seca |
| SPI-1 del mes anterior | Entra | Paso 5: reduce el error +3.2 % en el año y +11.4 % en la temporada seca |
| Acumulado mensual (mm) | Entra | Paso 5: reduce el error +1.4 % en el año y +2.1 % en la temporada seca |
| Precipitación del mes anterior | Entra | Paso 5: reduce el error +3.7 % en el año y +5.0 % en la temporada seca |
| SPI-6 del mes actual | No entra | Paso 3: descontando el SPI-3 no queda información (parcial +0.046, p = 0.450) |
| SPI-12 del mes actual | No entra | Paso 1: dato en 76.6 % de los pares (mínimo 80 %) |
| Días con lluvia | Bajo prueba | Paso 5: sobre el núcleo no reduce el error (-0.1 % año / -0.3 % seca) · Regla (b): la exige el OE1, se prueba en el modelo no lineal |
| Días secos consecutivos | Bajo prueba | Paso 3: descontando el SPI-3 no queda información (parcial -0.091, p = 0.111) · Regla (b): la exige el OE1, se prueba en el modelo no lineal |
| Intensidad máxima diaria | Bajo prueba | Paso 5: sobre el núcleo no reduce el error (-0.1 % año / +0.0 % seca) · Regla (b): la exige el OE1, se prueba en el modelo no lineal |
| Intensidad media diaria | No entra | Paso 5: sobre el núcleo no reduce el error (-0.2 % año / -0.6 % seca) |
| Fracción de días secos | No entra | Paso 2: repite a «Días con lluvia» (r = -0.998) |
| ONI (término plano) | Entra | Regla (a): componente necesario de «ONI × temporada seca» |
| Indicador de temporada seca | Entra | Regla (a): componente necesario de «ONI × temporada seca» |
| ONI × temporada seca | Entra | Paso 4: anticipa el mes que aún no ocurre (r = -0.232, p = 0.0000) |
| Mes del año (codificación cíclica) | No entra | Paso 3: descontando el SPI-3 no queda información (parcial -0.004, p = 0.941) |
| Anomalía de temperatura máxima | No entra | Paso 1: dato en 74.0 % de los pares (mínimo 80 %) |
| Anomalía de temperatura mínima | No entra | Paso 1: dato en 51.3 % de los pares (mínimo 80 %) |
| Evapotranspiración potencial | No entra | Paso 1: dato en 45.8 % de los pares (mínimo 80 %) |

- Secuencias de 6 meses × 6 variables, 261 ejemplos.
- Evaluación: validación cruzada expansiva con 8 pliegues, 157 meses y 28 sequías.
- Escalado: media y desviación del tramo de entrenamiento de cada pliegue.

| Pliegue | Evalúa | Sequías |
|---|---|---|
| 1 | 2005-12 a 2007-06 | 3 |
| 2 | 2007-07 a 2009-01 | 2 |
| 3 | 2009-02 a 2010-08 | 6 |
| 4 | 2010-09 a 2012-03 | 3 |
| 5 | 2012-04 a 2013-10 | 8 |
| 6 | 2013-11 a 2017-02 | 3 |
| 7 | 2017-03 a 2019-06 | 0 |
| 8 | 2019-07 a 2026-01 | 3 |

## 4. Modelado

Dos formas de usar la LSTM. La **directa** predice el SPI-3 completo del mes siguiente. La de **lluvia mínima** (modelo principal) predice solo la lluvia del mes que falta, porque los otros dos meses del índice ya se conocen, y la convierte en probabilidad de sequía. La climatología y el conteo de años usan el mismo cálculo sin red.

| Modelo | RMSE | Recall | Precision | F1 | AUC | Brier | Detectadas |
|---|---|---|---|---|---|---|---|
| Persistencia | 0.85 | 46.4 % | 50.0 % | 0.481 | 0.787 |  | 13 de 28 |
| Compositiva | 0.672 | 39.3 % | 68.8 % | 0.5 | 0.838 |  | 11 de 28 |
| Regresión con todas las variables | 0.665 | 50.0 % | 36.8 % | 0.424 | 0.834 |  | 14 de 28 |
| Bosque aleatorio | 0.702 | 50.0 % | 32.6 % | 0.394 | 0.8 |  | 14 de 28 |
| LSTM directa (promedio de redes) | 0.732 | 46.4 % | 27.7 % | 0.347 | 0.787 |  | 13 de 28 |
| Climatología (lluvia mínima) |  | 60.7 % | 47.2 % | 0.531 | 0.867 | 0.1107 | 17 de 28 |
| Conteo de años (lluvia mínima) |  | 60.7 % | 58.6 % | 0.596 | 0.867 | 0.1024 | 17 de 28 |
| LSTM (lluvia mínima) |  | 60.7 % | 48.6 % | 0.54 | 0.864 | 0.1098 | 17 de 28 |

**Sensibilidad a la semilla (LSTM de lluvia mínima).** Una red parte de pesos aleatorios, así que el resultado cambia entre entrenamientos:

| Entrenamiento | Recall | Precision | F1 | Brier |
|---|---|---|---|---|
| semilla 20260912 | 60.7 % | 50.0 % | 0.548 | 0.1082 |
| semilla 7 | 57.1 % | 48.5 % | 0.525 | 0.1111 |
| semilla 123 | 60.7 % | 48.6 % | 0.54 | 0.1143 |
| semilla 2026 | 57.1 % | 48.5 % | 0.525 | 0.1082 |
| PROMEDIO de 4 redes | 60.7 % | 48.6 % | 0.54 | 0.1098 |

## 5. Evaluación

**Año completo.** Meta: superar a la persistencia (recall 46.4 %, F1 0.481) con precision de al menos 40 %. Cumplen: Climatología (lluvia mínima), Conteo de años (lluvia mínima), LSTM (lluvia mínima).

**Temporada seca (junio a septiembre).** Meta: superar a la persistencia (recall 50.0 %, F1 0.5) con precision de al menos 40 %. Cumplen: Climatología (lluvia mínima), Conteo de años (lluvia mínima), LSTM (lluvia mínima).

Temporada seca:

| Modelo | RMSE | Recall | Precision | F1 | AUC | Brier | Detectadas |
|---|---|---|---|---|---|---|---|
| Persistencia | 0.667 | 50.0 % | 50.0 % | 0.5 | 0.861 |  | 4 de 8 |
| Compositiva | 0.479 | 37.5 % | 60.0 % | 0.462 | 0.903 |  | 3 de 8 |
| Regresión con todas las variables | 0.493 | 37.5 % | 42.9 % | 0.4 | 0.908 |  | 3 de 8 |
| Bosque aleatorio | 0.54 | 62.5 % | 38.5 % | 0.476 | 0.922 |  | 5 de 8 |
| LSTM directa (promedio de redes) | 0.603 | 37.5 % | 30.0 % | 0.333 | 0.872 |  | 3 de 8 |
| Climatología (lluvia mínima) |  | 75.0 % | 46.2 % | 0.571 | 0.911 | 0.0917 | 6 de 8 |
| Conteo de años (lluvia mínima) |  | 75.0 % | 54.5 % | 0.632 | 0.917 | 0.0877 | 6 de 8 |
| LSTM (lluvia mínima) |  | 75.0 % | 46.2 % | 0.571 | 0.908 | 0.094 | 6 de 8 |

Lectura: la LSTM directa baja el error del índice pero no mejora el aviso. Dentro del cálculo de lluvia mínima, la LSTM supera a la persistencia; la mayor parte de esa mejora viene del cálculo (la climatología logra casi lo mismo), porque la lluvia del mes siguiente apenas se puede anticipar con la lluvia local y El Niño.

## 6. Despliegue

- El pronóstico mensual se genera con `notebooks/06_deployment.ipynb`.
- El reentrenamiento completo es una sola orden: `python run_pipeline.py`.
- La plataforma web (`python app/app.py`) muestra al productor la probabilidad por conteo de años y, en la sección técnica, la probabilidad de la LSTM.
