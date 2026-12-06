# -*- coding: utf-8 -*-
"""Segunda parte del armado de cuadernos: fases 03 a 06 de CRISP-DM."""
from build_notebooks import CABECERA, Cuaderno   # reutiliza el andamiaje de la primera parte

# =============================================================================
# 03 · PREPARACIÓN DE LOS DATOS
# =============================================================================
c = Cuaderno('03', 'Preparación de los datos', 'Data preparation', """
De la serie limpia al conjunto que entra al modelo. Tres decisiones:

1. **Qué variables construir** (índices, indicadores y señales del clima global).
2. **Cuáles entran al modelo**, con reglas fijadas de antemano.
3. **Cómo se arma el conjunto** para la red: secuencias, pliegues y escalado.
""")

c.md("""
## 1. Las variables construidas (capa gold)

De la lluvia y la temperatura salen tres grupos de variables:

| Grupo | Variables | Para qué |
|---|---|---|
| Índices de sequía | SPI a 1, 3, 6 y 12 meses | Comparar la lluvia con lo normal de cada mes |
| Cómo llovió en el mes | Días con lluvia, racha seca, intensidad media y máxima, fracción de días secos | Distinguir un mes de lluvia repartida de uno con un solo aguacero |
| Clima global y calendario | ONI (el trimestre que termina en el mes), indicador de temporada seca y su interacción | Traer información de fuera de la serie |

Y la **variable objetivo**: si el SPI-3 del mes siguiente será menor o igual a −1.
""")
c.code(CABECERA + """
from src import feature_engineering, feature_selection, preprocessing

gold = feature_engineering.construir()
print()
print('Columnas de la capa gold:')
print(', '.join(gold.columns))
gold.tail(3)
""")

c.md("""
## 2. ¿Qué variables entran al modelo?

Meter todas no es gratis: cada variable que no aporta agrega ruido, y con 52 eventos de
sequía el ruido se paga caro.

### 2.1 La trampa que hay que desactivar primero

El SPI-3 del mes siguiente suma la lluvia de tres meses: el anterior, el actual y el que
viene. **Dos de esos tres ya ocurrieron** cuando se hace el pronóstico. Una variable puede
parecer excelente prediciendo el objetivo solo porque describe esos dos meses, sin saber
nada del futuro.

Por eso, además de la correlación normal, se mide la correlación con **la lluvia del
único mes que todavía no ha ocurrido**. Esa es la prueba de fuego.

### 2.2 Las reglas

| Paso | Regla | De dónde sale el umbral |
|---|---|---|
| 0 | El SPI-3 actual entra siempre | Es la línea base de comparación |
| 1 | Dato en al menos el 80 % de los meses | El OE1 admite máximo 20 % de faltantes |
| 2 | Si dos variables tienen \\|r\\| ≥ 0,95, sale la de menor señal | A ese nivel son la misma variable |
| 3 | Debe aportar algo que el SPI-3 no diga (p < 0,05) | Significancia convencional |
| 4 | Si anticipa el mes que aún no ocurre (p < 0,05) → entra | Única prueba de información sobre el futuro |
| 5 | Si reduce el error fuera de muestra ≥ 1 % → entra | Por debajo de 1 % es ruido de la validación |
| a | Si una interacción entra, entran sus componentes | No se puede estimar sin ellos |
| b | Si el OE1 la exige y no pasa → queda bajo prueba | El OE1 pide medirla también en el modelo no lineal |
""")
c.code("""
seleccion = feature_selection.ejecutar()
""")
c.code("""
columnas = ['variable', 'cobertura_%', 'r_objetivo', 'r_mes_nuevo', 'r_parcial',
            'aporte_persistencia_%', 'aporte_nucleo_%', 'decision']
seleccion['tabla'][columnas].round(3)
""")
c.code("""
viz.senal_vs_futuro(seleccion['medidas'], seleccion['decisiones'], nombre='03_senal_vs_futuro')
plt.show()
""")
c.md("""
**El resultado central de la fase.** Muchas variables tienen barras llenas grandes:
parecen predecir bien. Pero casi todas tienen la barra rayada pegada a cero, es decir,
**no saben nada del mes que viene**. Lo que tienen es información de los dos meses que el
objetivo comparte con el presente.

La única excepción es la **interacción de El Niño con la temporada seca**.
""")
c.code("""
decisiones = seleccion['decisiones']
for estado, titulo in [('entra', 'ENTRAN AL MODELO'), ('prueba', 'BAJO PRUEBA (las exige el OE1)'),
                       ('no', 'NO ENTRAN')]:
    sub = decisiones[decisiones['decision'] == estado]
    print(f'{titulo} ({len(sub)})')
    for _, fila in sub.iterrows():
        print(f"   {fila['variable']:34s} {fila['motivo']}")
    print()
""")
c.md("""
**Por qué la temperatura queda fuera.** Dos razones, y la primera basta: solo tiene dato
en el 74 %, el 51 % y el 47 % de los meses, por debajo del 80 % exigido. La segunda es
que, aunque los tuviera, tampoco anticipa: los meses secos son calientes **porque** está
seco, así que la temperatura acompaña al déficit en lugar de precederlo. Se conserva para
calcular la evapotranspiración del balance hídrico, no como entrada del modelo.
""")
c.code("""
nucleo = list(feature_selection.NUCLEO)
etiquetas = [feature_selection.NOMBRES[c] for c in nucleo]
datos_nucleo = {n: seleccion['candidatas'][c] for n, c in zip(etiquetas, nucleo)}
viz.matriz_correlacion(pd.DataFrame(datos_nucleo).dropna(), etiquetas,
                       'Correlación entre las variables que sí entran',
                       nombre='03_correlacion_seleccionadas')
plt.show()
""")
c.md("""
**Entre las elegidas no hay repeticiones.** La matriz de la sección anterior mostraba las
diecinueve candidatas, porque ahí se necesitaba verlas todas para descartar con
argumentos. Esta muestra solo las que entran: la correlación más alta es moderada, así que
cada una aporta algo propio.
""")

c.md("""
## 3. El conjunto que entra a la red

### 3.1 Secuencias

Una LSTM no recibe un mes suelto: recibe **una ventana de meses consecutivos**. Elegir el
largo tiene un costo, porque una ventana solo sirve si todos sus meses existen y son
seguidos, y la serie tiene vacíos.
""")
c.code("""
tabla = preprocessing.tabla_modelo(gold)
preprocessing.comparar_longitudes(tabla)
""")
c.md("""
**Se eligen 6 meses.** Pasar de 1 a 12 meses de historia cuesta 80 ejemplos y 16 eventos
de sequía, y además deja fuera los años recientes. Seis meses es el punto medio: da medio
año de contexto, conserva 261 ejemplos y llega hasta 2026.

### 3.2 Cómo se va a evaluar

Con series de tiempo **no se puede repartir al azar**: si el modelo entrena con 2020 y se
evalúa con 2010, está usando el futuro para explicar el pasado. Lo natural sería apartar
los últimos años, pero en esta serie eso deja apenas tres o cuatro sequías para evaluar.

La solución es **evaluar por bloques que avanzan**: se entrena con el pasado, se evalúa el
bloque siguiente, se agranda el entrenamiento y se repite ocho veces.
""")
c.code("""
preparado = preprocessing.ejecutar()
display(preparado['resumen_pliegues'])
viz.pliegues_en_el_tiempo(preparado['resumen_pliegues'], preparado['fechas'],
                          preparado['y_binario'], preparado['pliegues'], nombre='03_pliegues')
plt.show()
""")
c.md("""
**Cómo leer la figura.** Cada fila es una ronda: en azul lo que usa para entrenar, en rojo
lo que evalúa. La parte azul crece en cada ronda, igual que pasaría en la operación real
del sistema. Sumando los ocho bloques se evalúan bastantes más eventos que con un único
bloque final, que era el problema a resolver.

### 3.3 Escalado sin mirar el futuro

Las variables están en escalas distintas y la red funciona mejor si todas quedan en un
rango parecido. La regla: **el promedio y la desviación salen solo del tramo de
entrenamiento de cada pliegue**. Los escaladores quedan guardados en
`models/preprocessors/escaladores.json`, uno por pliegue.
""")
c.code("""
import json
with open(cfg.PREPROCESADORES / 'escaladores.json', encoding='utf-8') as f:
    escaladores = json.load(f)
primero = escaladores['escaladores']['pliegue_1']
print('Escalador del primer pliegue, ajustado con datos hasta', primero['ajustado_hasta'])
display(pd.DataFrame({'variable': escaladores['variables'],
                      'media': primero['media'], 'desviacion': primero['desviacion']}))
print(json.dumps(preparado['metadata']['evaluacion'], ensure_ascii=False, indent=1))
""")
c.md("""
**Una advertencia que vale oro.** El índice SPI también se calibra con los datos. Si esa
calibración usa toda la serie, los meses de evaluación quedan estandarizados con
parámetros que ya los vieron: es otra forma de mirar el futuro, más sutil. La función
`feature_engineering.spi()` acepta el argumento `indices_ajuste` justamente para
recalcularlo dentro de cada pliegue cuando se quiera medir ese efecto.

## 4. Lo que queda listo

| Archivo | Qué contiene |
|---|---|
| `data/gold/clima_sequia_mensual.csv` | Todas las variables construidas, mes a mes |
| `data/gold/dataset_lstm_mensual.csv` | Las filas que efectivamente entran al modelo |
| `data/gold/dataset_lstm.npz` | Las secuencias listas para entrenar |
| `data/gold/train_validation_test_dates.csv` | Qué periodo cubre cada pliegue |
| `data/gold/dataset_metadata.json` | Las decisiones de esta fase, en un solo archivo |
| `models/preprocessors/escaladores.json` | Un escalador por pliegue |
""")
c.guardar('03_data_preparation.ipynb')


# =============================================================================
# 04 · MODELADO
# =============================================================================
c = Cuaderno('04', 'Modelado', 'Modeling', """
Se entrenan los modelos y se comparan **en los mismos ocho pliegues**. La pregunta es una
sola: ¿alguno avisa las sequías mejor que la regla más simple?

La LSTM se usa de dos formas. La primera es la obvia y no funciona; la segunda sale del
hallazgo de la fase 03 y es el modelo del proyecto.

| Modelo | Qué hace |
|---|---|
| Persistencia | Supone que el mes siguiente repite el actual. No aprende nada. Es la meta |
| Compositiva | Regresión sobre el índice y la lluvia de los dos últimos meses |
| Regresión con todas las variables | Añade El Niño y la temporada |
| Bosque aleatorio | Muchos árboles sobre toda la secuencia: capta relaciones no lineales |
| LSTM directa | Red con memoria que predice el SPI-3 completo del mes siguiente |
| Lluvia mínima con climatología | Calcula la lluvia que haría falta y usa lo normal del mes. Sin red |
| Lluvia mínima con conteo de años | Igual, pero cuenta en cuántos años llovió menos que eso. Sin red |
| **LSTM de lluvia mínima** | La red predice solo la lluvia del mes que falta y da una probabilidad |
""")
c.code(CABECERA + """
from src import lstm_model, preprocessing, rainfall_threshold

datos = preprocessing.cargar_dataset()
gold = pd.read_csv(cfg.GOLD / 'clima_sequia_mensual.csv', parse_dates=['fecha'])
print(f"Datos: {datos['X'].shape[0]} ejemplos · {datos['X'].shape[1]} meses de historia · "
      f"{datos['X'].shape[2]} variables")
print('Variables:', ', '.join(datos['variables']))
""")

c.md("""
## 1. Primer intento: la LSTM directa

La forma obvia de usar la red es pedirle el SPI-3 del mes siguiente. Es pequeña a
propósito: 16 neuronas de memoria, una capa de abandono (*dropout*) para que no se aprenda
los datos de memoria, y una salida. Con 160 ejemplos de entrenamiento en los primeros
pliegues, una red grande memorizaría en lugar de aprender.

Como un modelo que minimiza el error se queda cerca del promedio, casi nunca cruza el −1.
Por eso su corte de aviso se elige con el último tramo del entrenamiento, nunca con la
prueba.
""")
c.code("""
lstm_model.construir_lstm(datos['X'].shape[1], datos['X'].shape[2]).summary()
""")

c.md("""
## 2. El modelo del proyecto: la LSTM de lluvia mínima

La fase 03 mostró que **dos de los tres meses del SPI-3 del mes siguiente ya se conocen**.
Pedirle a la red el índice completo es pedirle que reconstruya algo que ya se sabe, y eso
es justamente lo que confunde a la LSTM directa.

La alternativa es quitarle a la red lo que ya se sabe:

1. Con la lluvia de los dos últimos meses se calcula **cuánta lluvia tendría que caer el
   mes siguiente para no quedar en sequía** (la *lluvia mínima*).
2. La red solo estima la lluvia de ese mes: un valor esperado y qué tan incierto es.
3. La probabilidad de sequía es la probabilidad de que llueva menos que la lluvia mínima.

Un ejemplo con un mes de la temporada seca:
""")
c.code("""
fila = int(np.flatnonzero(gold['fecha'] == '2015-07-01')[0])
rainfall_threshold.explicar(gold, fila).to_frame('valor')
""")
c.md("""
La red tiene dos salidas (media y desviación) y se entrena con la verosimilitud normal, que
premia acertar el valor y también reconocer cuándo no lo sabe. Todo lo que se ajusta (el
índice, la lluvia mínima, la escala de la lluvia) se estima **con los datos disponibles al
inicio de cada pliegue**. Los modelos que dan una probabilidad avisan desde el 40 %.
""")
c.code("""
rainfall_threshold.construir_lstm_lluvia(datos['X'].shape[1], datos['X'].shape[2]).summary()
""")

c.md("""
## 3. Entrenamiento de todos los modelos
""")
c.code("""
salida = lstm_model.entrenar_todos(datos)
""")

c.md("""
## 4. Resultados
""")
c.code("""
display(salida['tabla'])
viz.comparacion_modelos(salida['tabla'], nombre='04_comparacion_modelos')
plt.show()
""")
c.md("""
**Lectura.** Hay dos grupos muy distintos:

- **Los que predicen el índice** (persistencia, compositiva, regresión, bosque y LSTM
  directa) no superan a la persistencia en el aviso. La LSTM directa baja el error del
  índice, pero avisa las mismas 13 sequías con muchas más falsas alarmas.
- **Los de lluvia mínima** detectan 17 de las 28 sequías y cumplen el criterio. La LSTM de
  lluvia mínima llega a F1 0,540 frente a 0,481 de la persistencia, con 48,6 % de avisos
  acertados.

La diferencia no la hace la red: la hace **dejar de pedirle lo que ya se sabe**.
""")

c.md("""
## 5. ¿El resultado se repite?

Una red parte de pesos aleatorios, así que dos entrenamientos iguales no dan lo mismo. Se
repite con cuatro semillas.
""")
c.code("""
display(salida['estabilidad'])
base = salida['tabla'][salida['tabla']['modelo'] == 'Persistencia'].iloc[0]
viz.estabilidad_semillas(salida['estabilidad'], base['recall_%'], base['F1'],
                         nombre='04_estabilidad_semillas')
plt.show()
""")
c.md("""
**Las cuatro semillas cumplen el criterio por separado** (F1 entre 0,525 y 0,548, siempre
por encima de 0,481, y entre 48 % y 50 % de avisos acertados). No depende de una semilla
afortunada. Aun así, el modelo que se lleva a la evaluación es el **promedio de las cuatro
redes**.

La LSTM directa, en cambio, sí dependía de la suerte:
""")
c.code("""
display(salida['estabilidad_directa'])
""")
c.md("""
## 6. Lo que queda guardado

| Archivo | Qué contiene |
|---|---|
| `models/trained_models/lstm_lluvia_semilla*_pliegue*.keras` | LSTM de lluvia mínima: una red por semilla y pliegue |
| `models/preprocessors/ajustes_lluvia_minima.json` | Los ajustes del índice de cada pliegue |
| `models/trained_models/lstm_semilla*_pliegue*.keras` | LSTM directa (primer intento) |
| `models/trained_models/cortes_de_aviso.json` | Los cortes de aviso de la LSTM directa |
| `reports/resultados_modelos.csv` | La tabla comparativa del año completo |
| `reports/resultados_temporada_seca.csv` | La misma tabla, solo para junio a septiembre |
| `reports/estabilidad_lstm.csv` | El resultado de cada semilla |
| `reports/predicciones.npz` | Las predicciones y probabilidades de todos los modelos |
""")
c.guardar('04_modeling.ipynb')


# =============================================================================
# 05 · EVALUACIÓN
# =============================================================================
c = Cuaderno('05', 'Evaluación', 'Evaluation', """
No basta con que un modelo tenga buenos números: hay que decidir si **sirve para lo que
se necesita**, que es avisar una sequía con un mes de anticipación en un municipio que
depende del riego.

Esta fase compara los resultados con el criterio que se fijó en la fase 01, separa el año
completo de la temporada seca (como exige el OE6), revisa si las probabilidades son
creíbles y responde si se despliega.
""")
c.code(CABECERA + """
from src import lstm_model, preprocessing

datos = preprocessing.cargar_dataset()
resultados = np.load(cfg.REPORTES / 'predicciones.npz', allow_pickle=True)
tabla = pd.read_csv(cfg.REPORTES / 'resultados_modelos.csv')
seca = pd.read_csv(cfg.REPORTES / 'resultados_temporada_seca.csv')
fechas = pd.to_datetime(resultados['fechas'])
y = resultados['y_continuo']
evaluado = slice(int(datos['pliegues'][0][0]), len(y))
print(f'Se evalúan {len(y[evaluado])} meses con '
      f"{int((y[evaluado] <= cfg.UMBRAL_SEQUIA).sum())} sequías")
""")

c.md("""
## 1. ¿Se cumple el criterio?

El criterio del anteproyecto: superar a la persistencia en *recall* y F1, sobre la misma
partición, con *precision* de al menos 40 %.
""")
c.code("""
print(lstm_model.resumen_criterio(tabla))
print()
print('Temporada seca (junio a septiembre):')
print(lstm_model.resumen_criterio(seca))
""")
c.md("""
**Sí se cumple, en el año completo y en la temporada seca.**

| | Persistencia | LSTM de lluvia mínima |
|---|---|---|
| Año: sequías avisadas | 13 de 28 | **17 de 28** |
| Año: avisos acertados | 50,0 % | 48,6 % |
| Año: F1 | 0,481 | **0,540** |
| Temporada seca: sequías avisadas | 4 de 8 | **6 de 8** |
| Temporada seca: F1 | 0,500 | **0,571** |

La LSTM directa no lo cumple en ninguno de los dos.
""")
c.code("""
display(seca[['modelo', 'recall_%', 'precision_%', 'F1', 'AUC', 'Brier', 'detectadas', 'supera_persistencia']])
""")

c.md("""
## 2. ¿De dónde viene la mejora?

Esta es la pregunta que hay que responder con honestidad. La tabla tiene la respuesta: la
**lluvia mínima con climatología**, que no usa ninguna red, ya cumple el criterio.
""")
c.code("""
clave = tabla.set_index('modelo')
clima, red = clave.loc['Climatología (lluvia mínima)'], clave.loc['LSTM (lluvia mínima)']
mejora = 100 * (1 - red['Brier'] / clima['Brier'])
print(f"F1     : climatología {clima['F1']:.3f} · LSTM {red['F1']:.3f}")
print(f"Brier  : climatología {clima['Brier']:.4f} · LSTM {red['Brier']:.4f}  (mejora {mejora:+.1f} %)")
print(f"AUC    : climatología {clima['AUC']:.3f} · LSTM {red['AUC']:.3f}")
""")
c.md("""
**Casi toda la mejora viene del planteamiento, no de lo que aprende la red.** La LSTM mejora
la calidad de la probabilidad apenas un 0,8 % frente a la climatología, y la diferencia
entre semillas es mayor que eso. Es decir: con la lluvia local y El Niño, la lluvia del mes
siguiente casi no se puede anticipar más allá de lo normal para ese mes.

Esto no le quita valor al resultado, pero hay que contarlo así:

1. **El aporte metodológico** es el planteamiento: separar lo que ya se sabe (dos meses del
   índice) de lo que falta (un mes de lluvia). Sin él, la LSTM no cumple el criterio.
2. **El techo de predictibilidad** que anticipaba el anteproyecto es real: la información
   disponible no alcanza para anticipar la lluvia del mes siguiente.
3. **El conteo de años**, que no supone ninguna forma para la distribución de la lluvia, es
   el de mejor resultado (F1 0,596). Por eso es el que ve el productor en la plataforma.
""")

c.md("""
## 3. ¿Las probabilidades son creíbles?

Si el modelo dice "40 %", la sequía debería llegar más o menos 4 de cada 10 veces.
""")
c.code("""
prob = resultados['LSTM_(lluvia_mínima)'][evaluado]
real = y[evaluado] <= cfg.UMBRAL_SEQUIA
grupos = pd.cut(prob, [0, 0.1, 0.25, 0.4, 0.6, 1.0], include_lowest=True)
confiabilidad = pd.DataFrame({'grupo': grupos, 'probabilidad': prob, 'sequia': real}).groupby(
    'grupo', observed=True).agg(meses=('sequia', 'size'), probabilidad_media=('probabilidad', 'mean'),
                                frecuencia_real=('sequia', 'mean'))
display(confiabilidad.round(2))
""")
c.md("""
En los extremos las probabilidades son creíbles: por debajo de 10 % casi nunca hubo sequía,
y por encima de 60 % la hubo en unos 2 de cada 3 meses. El modelo ordena bien los meses
(AUC 0,86).

**El tramo medio es el punto débil.** Cuando la LSTM dijo entre 40 % y 60 %, la sequía
llegó solo en 2 de 12 meses: ahí exagera el riesgo, y de ahí salen buena parte de sus
falsas alarmas. Es otra razón para mostrarle al productor el conteo de años, que no supone
ninguna forma para la distribución de la lluvia. Con tan pocos meses por grupo, estas
cifras son orientativas.
""")
c.code("""
viz.probabilidad_mes_a_mes(fechas[evaluado] + pd.offsets.MonthBegin(1), prob, y[evaluado],
                           'LSTM de lluvia mínima: probabilidad emitida un mes antes',
                           nombre='05_probabilidad_mes_a_mes')
plt.show()
""")

c.md("""
## 4. ¿Se despliega?
""")
c.code("""
criterio = tabla[tabla['supera_persistencia']]
print('Modelos que cumplen el criterio:')
print(criterio[['modelo', 'recall_%', 'precision_%', 'F1']].to_string(index=False))
""")
c.md("""
**Sí.** La plataforma web (`python app/app.py`) queda así:

- Al **productor** se le muestra la probabilidad por conteo de años, que es la de mejor
  resultado, con la lluvia mínima que haría falta en palabras simples.
- En la **sección técnica** se muestra la probabilidad de la LSTM de lluvia mínima, junto
  con la persistencia y la tabla de métricas.

### Revisión del proceso

| Pregunta de CRISP-DM | Respuesta |
|---|---|
| ¿Se cumplió el objetivo del negocio? | Sí: el aviso detecta 17 de 28 sequías (6 de 8 en la temporada seca), más que la persistencia y con menos de la mitad de falsas alarmas |
| ¿Se pasó algo por alto? | La etiqueta de sequía usa el índice ajustado con toda la ventana, igual para todos los modelos; los ajustes propios de la lluvia mínima sí se hacen por pliegue |
| ¿Los datos alcanzaron? | Sí para el cálculo de lluvia mínima; no para que la red aprenda más que la climatología |
| ¿Qué se aprendió? | Que el SPI-3 del mes siguiente es dos tercios conocido, y que usar eso vale más que una red más compleja |
""")
c.guardar('05_evaluation.ipynb')


# =============================================================================
# 06 · DESPLIEGUE
# =============================================================================
c = Cuaderno('06', 'Despliegue', 'Deployment', """
Cómo se pone a funcionar lo construido: cómo se genera un pronóstico nuevo cada mes, qué
se le muestra al productor y cómo se vigila que el sistema siga sirviendo.
""")
c.code(CABECERA + """
import json
from src import preprocessing

datos = preprocessing.cargar_dataset()
with open(cfg.GOLD / 'dataset_metadata.json', encoding='utf-8') as f:
    metadata = json.load(f)
print(json.dumps(metadata['objetivo'], ensure_ascii=False, indent=1))
""")

c.md("""
## 1. Cómo se produce un pronóstico

Cada mes, el sistema repite estos cinco pasos. Los tres primeros son exactamente el mismo
código que usó el entrenamiento, para que no haya diferencias entre lo que el modelo
aprendió y lo que recibe en operación.

| Paso | Qué hace | Dónde vive |
|---|---|---|
| 1 | Descargar el mes nuevo del IDEAM y el ONI de la NOAA | `data/bronze/` |
| 2 | Unir, depurar y agregar a mensual | `src/data_ingestion.py` |
| 3 | Calcular el SPI y las demás variables | `src/feature_engineering.py` |
| 4 | Armar la secuencia de los últimos seis meses y escalarla | `src/preprocessing.py` |
| 5 | Calcular la lluvia mínima y la probabilidad de sequía | `src/rainfall_threshold.py`, `src/forecast_service.py` |
""")
c.code("""
# Ejemplo: el último pronóstico que el sistema habría emitido con datos completos
from src import forecast_service as servicio

gold = servicio.leer_gold()
k = len(datos['X']) - 1                                     # la secuencia más reciente sin vacíos
fila = int(np.flatnonzero(gold['fecha'] == datos['fechas'][k])[0])
siguiente = datos['fechas'][k] + pd.offsets.MonthBegin(1)
red = servicio.pronosticar(datos['X'][k], gold, fila)
conteo = servicio.probabilidad_sequia(gold, fila)
print(f'Mes pronosticado          : {cfg.MES[siguiente.month - 1]} de {siguiente.year}')
print(f"Lluvia mínima para evitarla: {conteo['lluvia_minima_mm']} mm")
print(f"Probabilidad (conteo)      : {100 * conteo['probabilidad']:.0f} % "
      f"({conteo['veces_por_debajo']} de {conteo['anios']} años con menos lluvia)")
print(f"Probabilidad (LSTM)        : {100 * red['probabilidad']:.0f} %  (redes: {red['por_red']})")
print(f"Aviso                      : {'SÍ' if conteo['probabilidad'] >= cfg.UMBRAL_PROBABILIDAD else 'no'}")
""")
c.md("""
**Lo que ve el usuario.** La probabilidad en grande, el nivel de riesgo y la razón en
palabras simples: *"para que septiembre no sea seco tendrían que caer más de 103 mm; en 14
de los últimos 29 años llovió menos que eso"*. Además, qué puede hacer y la lluvia de los
últimos meses frente a lo normal. Todo con el aviso de que es una estimación, no una
certeza.

## 2. Qué se le entrega a cada actor

| Actor | Entrega | Cada cuánto |
|---|---|---|
| Productor | Aviso en la plataforma web, con lenguaje simple | Mensual |
| Distrito de riego | Tabla con el pronóstico y el histórico reciente | Mensual |
| Equipo del proyecto | Registro de cada alerta emitida y lo que después ocurrió | Continuo |

## 3. Cómo se vigila que siga sirviendo

Un modelo entrenado con datos hasta 2026 puede degradarse. Tres controles:

| Control | Qué se mide | Cuándo hay que actuar |
|---|---|---|
| Bitácora de aciertos | Cada alerta frente a lo que ocurrió | Si el *recall* cae por debajo de la persistencia |
| Deriva de los datos | Que la lluvia y el ONI sigan en rangos conocidos | Si aparecen valores fuera de rango |
| Reentrenamiento | Repetir el pipeline con los meses nuevos | Cada año, o antes si el desempeño cae |

El reentrenamiento es una sola orden, porque todo el proyecto es reproducible:

```bash
python run_pipeline.py
```

## 4. Límites que hay que comunicar

Esto es tan importante como el pronóstico:

- El sistema estima **una condición climática**, no el rendimiento de un cultivo.
- Cubre **una estación**: no representa todo el municipio.
- Su capacidad de anticipación viene sobre todo de **la lluvia que ya cayó**: la lluvia
  del mes siguiente casi no se puede anticipar con los datos disponibles.
- Supera a la regla más simple en la evaluación (17 frente a 13 sequías avisadas), pero
  con 28 sequías de prueba el margen es moderado: hay que seguirlo en la bitácora.

## 5. Estado del despliegue

| Componente | Estado |
|---|---|
| Pipeline de datos reproducible | Listo |
| Modelos entrenados y guardados | Listo |
| Función de pronóstico mensual | Demostrada en este cuaderno |
| Plataforma web | Prototipo local listo: `python app/app.py`. Falta publicarla en la nube (semana 12) |
| Protocolo de datos faltantes | Implementado: suspende la red si falta más del 10 % |
| Bitácora de alertas y registro de uso | Implementados en `logs/`, arrancan con el piloto |
| Monitor de disponibilidad | Implementado: `app/monitor_disponibilidad.py` |
| Envío de alertas a productores | Pendiente: requiere definir el canal (correo o mensaje) y la política de datos |
""")
c.guardar('06_deployment.ipynb')
