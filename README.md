# Predicción de sequías con LSTM · El Espinal, Tolima

Sistema de alerta temprana que estima, con un mes de anticipación, si el municipio
entrará en condición de sequía. Trabaja con la estación **CHICORAL (21215080)** del IDEAM
y sigue la metodología **CRISP-DM**.

**Autores:** Cristian Andrés Cruz Puentes · Diego Felipe Barreto Rubiano · Daniel David Leal Lara
Universidad Distrital Francisco José de Caldas · Ingeniería de Sistemas

---

## Qué hace

Predice si el **SPI-3 del mes siguiente** será menor o igual a −1, que es la definición
estándar de sequía meteorológica. La respuesta es un sí o un no acompañado de su
probabilidad, con 30 días de anticipación, que es el tiempo que necesita un productor
para decidir si siembra.

**Criterio de éxito:** superar a la regla más simple posible, que es suponer que el mes
siguiente será igual al actual (persistencia), en detección y en F1, con *precision* no
menor al 40 %.

## Resultado actual, en una tabla

157 meses de prueba con 28 sequías, en ocho pliegues que avanzan en el tiempo y sin mirar
el futuro. Los modelos de probabilidad avisan desde el 40 %.

| Modelo | Sequías avisadas | Avisos acertados | F1 | AUC | ¿Cumple? |
|---|---|---|---|---|---|
| **Persistencia (la meta)** | 13 de 28 | 50,0 % | **0,481** | 0,787 | |
| Compositiva | 11 de 28 | 68,8 % | 0,500 | 0,838 | No |
| Regresión con todas las variables | 14 de 28 | 36,8 % | 0,424 | 0,834 | No |
| Bosque aleatorio | 14 de 28 | 32,6 % | 0,394 | 0,800 | No |
| LSTM directa (predice el SPI-3) | 13 de 28 | 27,7 % | 0,347 | 0,787 | No |
| Lluvia mínima con climatología | 17 de 28 | 47,2 % | 0,531 | 0,867 | Sí |
| Lluvia mínima con conteo de años | 17 de 28 | 58,6 % | 0,596 | 0,867 | Sí |
| **LSTM de lluvia mínima (modelo del proyecto)** | **17 de 28** | **48,6 %** | **0,540** | **0,864** | **Sí** |

En la temporada seca (junio a septiembre) la LSTM de lluvia mínima avisa 6 de 8 sequías
frente a 4 de 8 de la persistencia (F1 0,571 frente a 0,500), y también cumple. Las cuatro
semillas cumplen el criterio por separado.

**Lectura honesta.** La LSTM que predice el índice completo no supera a la persistencia.
La que cumple es la que predice **solo la lluvia del mes que falta**, porque los otros dos
meses del SPI-3 ya se conocen. Casi toda la mejora viene de ese planteamiento: con la
climatología, sin red, el F1 ya es 0,531, y la red mejora la probabilidad apenas un 0,8 %.
Con la lluvia local y El Niño, la lluvia del mes siguiente casi no se puede anticipar más
allá de lo normal. El ONI que usan los modelos es el disponible al cierre de cada mes (el
trimestre que termina en él). Los detalles están en `notebooks/05_evaluation.ipynb`.

## Cómo correrlo

```bash
pip install -r requirements.txt
python run_pipeline.py
```

El pipeline va de los archivos originales a los resultados del modelo en unos seis
minutos. Para revisar solo la parte de datos, sin entrenar la red:

```bash
python run_pipeline.py --sin-modelo
```

Para abrir la plataforma web (prototipo del OE5) en `http://127.0.0.1:5000`:

```bash
python app/app.py
```

Para verificar que todo está bien conectado:

```bash
pytest tests/ -v
```

## Estructura

```
proyecto-sequias-lstm/
├── data/
│   ├── bronze/     datos originales, tal como se descargaron (no se modifican)
│   ├── silver/     series limpias, homologadas y recortadas a la ventana de trabajo
│   └── gold/       variables construidas y conjunto listo para el modelo
├── notebooks/      una fase de CRISP-DM por cuaderno
├── src/            el código: cada módulo es una etapa del pipeline
├── models/         escaladores y redes entrenadas
├── reports/        figuras, informes de calidad y resultados
├── app/            plataforma web: servidor, página y monitor de disponibilidad
├── logs/           registro de uso, bitácora de alertas y disponibilidad (no se versiona)
├── tests/          pruebas de la ingesta, la preparación y la plataforma
└── run_pipeline.py corre todo de principio a fin
```

### Los cuadernos, por fase de CRISP-DM

| Cuaderno | Fase | Qué responde |
|---|---|---|
| `01_business_understanding.ipynb` | Comprensión del negocio | ¿Qué problema se resuelve y cómo se sabrá si sirve? |
| `02_data_understanding.ipynb` | Comprensión de los datos | ¿Los datos alcanzan y son confiables? |
| `03_data_preparation.ipynb` | Preparación | ¿Qué variables entran y cómo se arma el conjunto? |
| `04_modeling.ipynb` | Modelado | ¿Qué modelos se entrenan y cómo se comparan? |
| `05_evaluation.ipynb` | Evaluación | ¿Cumple el criterio? ¿Dónde falla? |
| `06_deployment.ipynb` | Despliegue | ¿Cómo se opera y se vigila? |

Los cuadernos son delgados a propósito: el cálculo vive en `src/` y ellos cuentan la
historia y explican cada resultado en palabras simples.

### Los módulos de `src/`

| Módulo | Etapa |
|---|---|
| `config.py` | Rutas, constantes y decisiones de diseño |
| `data_ingestion.py` | Bronze → silver: unir, depurar y homologar |
| `data_quality.py` | Control de calidad de la capa silver |
| `window_analysis.py` | Por qué se trabaja con los últimos 30 años |
| `feature_engineering.py` | Silver → gold: SPI, evapotranspiración y variable objetivo |
| `feature_selection.py` | Qué variables entran al modelo, con reglas explícitas |
| `preprocessing.py` | Secuencias, pliegues y escalado sin mirar el futuro |
| `lstm_model.py` | Líneas base, modelos de referencia, las dos LSTM y la evaluación |
| `rainfall_threshold.py` | El cálculo de lluvia mínima y la LSTM que predice la lluvia del mes siguiente |
| `visualization.py` | Las figuras del proyecto |
| `forecast_service.py` | El pronóstico que consume la plataforma web |

### La plataforma web (`app/`)

Una página que muestra la alerta del mes entrante, las recomendaciones para productores
y para el distrito de riego, los indicadores del último mes, el histórico del SPI-3 y qué
tan confiable ha sido el modelo. Lee directamente los archivos que deja el pipeline: si
se vuelve a correr con datos nuevos, la página se actualiza sin tocar el código.

| Pieza | Qué hace |
|---|---|
| `app/app.py` | Servidor Flask con cinco servicios (`/api/estado`, `/api/historico`, `/api/metricas`, `/api/validacion`, `/api/salud`) |
| `app/static/` | La página: HTML, estilos y JavaScript, sin librerías externas |
| `app/monitor_disponibilidad.py` | Mide la disponibilidad para el criterio del 95 % |
| `logs/uso.csv` | Registro de uso del piloto (hora y página, sin datos personales) |
| `logs/alertas.csv` | Bitácora: una fila por cada mes pronosticado |

Reglas que aplica:

- **Lo que ve el productor:** la probabilidad por conteo de años, que es la de mejor
  resultado (F1 0,596), con la lluvia mínima explicada en palabras simples. Riesgo alto
  desde 40 %.
- **Lo que ve el técnico:** la probabilidad de la LSTM de lluvia mínima, la persistencia
  y la tabla de métricas.
- **Protocolo de datos faltantes:** si en los seis meses de entrada falta más del 10 % de
  los datos, la red no pronostica y la página explica por qué.
- **Red en operación:** el promedio de las cuatro LSTM de lluvia mínima del último
  pliegue. Una prueba verifica que reproduce exactamente las probabilidades evaluadas.

## Cuatro decisiones que explican el proyecto

**1. Se usan los últimos 30 años, no los sesenta disponibles.** No es por comodidad: la
relación entre El Niño y la sequía de mitad de año cambió de forma significativa entre los
dos tramos del registro (de −0,28 a −0,53; p = 0,025). Entrenar con todo le enseñaría al
modelo el promedio de dos climas distintos. La prueba está en
`notebooks/02_data_understanding.ipynb`.

**2. El índice parece tener memoria, pero no la tiene.** El SPI-3 suma tres meses en
ventana móvil, así que dos meses consecutivos comparten dos de sus tres sumandos. Eso
impone una autocorrelación por pura aritmética. Al descontarla, la memoria real del clima
es indistinguible de cero. Por eso el proyecto se compara siempre contra líneas base: sin
ellas, cualquier modelo parece bueno.

**3. Por eso la red solo predice lo que falta.** Si dos de los tres meses del SPI-3 del
mes siguiente ya se conocen, la red solo tiene que estimar la lluvia del tercero. Con ese
cambio la LSTM pasa de no cumplir el criterio (F1 0,347) a cumplirlo (F1 0,540). El
detalle está en `src/rainfall_threshold.py` y en `notebooks/04_modeling.ipynb`.

**4. De 19 variables candidatas solo 5 entran.** Y la decisión no está escrita a mano: un
embudo de reglas con umbrales fijados de antemano la calcula. El hallazgo detrás: casi
todas las variables se relacionan con el objetivo, pero **solo una anticipa el mes que
todavía no ha ocurrido** (El Niño combinado con la temporada seca). Las demás describen
los dos meses que el objetivo ya comparte con el presente.

## Datos

Todo lo de `data/bronze/` viene de fuentes públicas:

| Fuente | Qué aporta |
|---|---|
| IDEAM, portal DHIME | Lluvia diaria y mensual, temperatura máxima y mínima |
| NOAA, Climate Prediction Center | Índice ONI (El Niño) |
| DANE y Agronet (EVA) | Contexto agrícola del municipio |

Cada capa tiene su propio README con el detalle de lo que contiene y cómo se generó.

## Licencia y uso

Trabajo académico de grado. Los datos originales pertenecen a sus fuentes y se
redistribuyen solo con fines académicos, citando al IDEAM y a la NOAA.
