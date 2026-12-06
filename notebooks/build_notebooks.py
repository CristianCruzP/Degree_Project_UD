# -*- coding: utf-8 -*-
"""Arma los cuadernos de las seis fases de CRISP-DM.

Los cuadernos son delgados a propósito: el cálculo vive en src/ y aquí se cuenta la
historia, se muestran las figuras y se explica cada resultado en palabras simples.

    python notebooks/build_notebooks.py
"""
import io
import os

import nbformat as nbf

SALIDA = os.path.dirname(os.path.abspath(__file__))
AUTORES = ('Cristian Andrés Cruz Puentes · Diego Felipe Barreto Rubiano · '
           'Daniel David Leal Lara')

CABECERA = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))    # para poder importar src/

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config as cfg
from src import visualization as viz
"""


class Cuaderno:
    def __init__(self, numero, titulo, fase, resumen):
        self.numero = numero
        self.celdas = []
        self.md(f"""
# {numero} · {titulo}

**Fase de CRISP-DM: {fase}**

Proyecto: sistema de alerta temprana de sequías con LSTM · {AUTORES}
Estación CHICORAL (21215080) del IDEAM · El Espinal, Tolima

---

{resumen.strip()}
""")

    def md(self, texto):
        self.celdas.append(nbf.v4.new_markdown_cell(texto.strip('\n')))

    def code(self, texto):
        self.celdas.append(nbf.v4.new_code_cell(texto.strip('\n')))

    def guardar(self, nombre):
        nb = nbf.v4.new_notebook()
        nb['cells'] = self.celdas
        nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                      'name': 'python3'},
                       'language_info': {'name': 'python', 'version': '3.13'}}
        ruta = os.path.join(SALIDA, nombre)
        with io.open(ruta, 'w', encoding='utf-8') as f:
            nbf.write(nb, f)
        print(f'  notebooks/{nombre}  ({len(self.celdas)} celdas)')


# =============================================================================
# 01 · COMPRENSIÓN DEL NEGOCIO
# =============================================================================
c = Cuaderno('01', 'Comprensión del negocio', 'Business understanding', """
Antes de mirar un solo dato hay que tener claro **qué problema se resuelve y para
quién**. Esta fase define el problema, a quién le sirve, qué se va a predecir y
cómo se sabrá si el resultado sirve o no.
""")

c.md("""
## 1. El problema

En El Espinal (Tolima) el **99,88 % de las unidades productivas dependen de riego**.
Cuando baja el caudal, el distrito de riego raciona los turnos de agua y el productor
tiene que decidir con semanas de anticipación si siembra, si reduce el área o si asume
la pérdida. Hoy toma esa decisión **sin un pronóstico local**: los boletines del IDEAM
son regionales y no dicen qué va a pasar en el municipio.

El costo de equivocarse es concreto. Entre 2023 y 2024, el área sembrada de arroz en el
municipio cayó de 34.349 a 15.804 hectáreas.

## 2. A quién le sirve

| Actor | Qué decide | Qué necesita |
|---|---|---|
| Productor agropecuario | Sembrar, reducir área o no sembrar | Un aviso con 30 días de anticipación |
| Distrito de riego | Cuándo empezar a racionar turnos | Saber si el trimestre entrante viene seco |
| Alcaldía y UMATA | Cuándo activar medidas de apoyo | Una señal temprana y trazable |

## 3. Del problema al objetivo de datos

| | |
|---|---|
| **Objetivo del negocio** | Que el productor sepa, con un mes de anticipación, si viene un periodo seco |
| **Objetivo de datos** | Predecir si el SPI-3 del mes siguiente será menor o igual a −1 |
| **Tipo de problema** | Clasificación binaria con probabilidad |
| **Horizonte** | 30 días, coherente con el ciclo de decisión de siembra |
| **Unidad de análisis** | Un mes de la estación CHICORAL |

**Por qué el SPI-3 y no la lluvia directamente.** El SPI compara la lluvia acumulada de
tres meses con lo normal de esos mismos meses. Un mes con 50 mm puede ser normal en julio
y muy seco en abril; el índice lo vuelve comparable. Tres meses es la escala que refleja
el déficit que alcanza a afectar un cultivo.

## 4. Cómo se sabrá si sirve

El criterio no es un número puesto a dedo, sino ganarle a la alternativa más simple
posible: **suponer que el mes siguiente será igual al actual** (persistencia).

| Criterio | Meta |
|---|---|
| Detección (*recall*) | Superar a la persistencia |
| Equilibrio (F1) | Superar a la persistencia |
| *Precision* | No menor al 40 % |
| Reporte | Pliegue a pliegue, no solo el promedio |

La *precision* mínima sale de una asimetría real: en una alerta temprana, **no avisar una
sequía cuesta más que una falsa alarma**, pero si el sistema avisa demasiado, deja de ser
creíble y nadie lo usa.

## 5. Riesgos reconocidos desde el inicio

| Riesgo | Cómo se enfrenta |
|---|---|
| Pocos eventos de sequía para aprender | Se declara el número exacto y se evalúa en varios bloques |
| Que el modelo parezca bueno sin serlo | Se compara contra dos líneas base, no contra ninguna |
| Vacíos en la serie | Se documentan y no se rellenan con datos inventados |
| El clima cambió en sesenta años | Se acota la serie a los últimos 30 años, con prueba estadística |
""")

c.md("""
## 6. El municipio, en datos

Para cerrar la fase, una mirada rápida a lo que el municipio produce. Estos datos vienen
de las Evaluaciones Agropecuarias Municipales y sirven para dimensionar a quién afecta
una sequía.
""")
c.code(CABECERA + """
eva = pd.read_csv(cfg.BRONZE / 'agricultura' / 'eva_municipal_2026.csv')
espinal = eva[eva['MUNICIPIO'].str.upper().str.contains('ESPINAL', na=False)] if 'MUNICIPIO' in eva.columns else eva
print(f'Registros del archivo EVA: {len(eva):,}')
print('Columnas:', ', '.join(eva.columns[:8]), '...')
eva.head(3)
""")
c.md("""
**Nota sobre estos datos.** Las Evaluaciones Agropecuarias sirven de contexto: dicen qué
se siembra y cuánto. No entran al modelo, porque el modelo predice una condición
climática, no un resultado agrícola. Se conservan en `data/bronze/agricultura/` para
sustentar la justificación del caso de estudio.
""")

c.md("""
## 7. Lo que sigue

| Fase | Qué responde |
|---|---|
| 02 Comprensión de los datos | ¿Los datos alcanzan y son confiables? |
| 03 Preparación | ¿Qué variables entran y cómo se arma el conjunto? |
| 04 Modelado | ¿Qué modelos se entrenan y cómo? |
| 05 Evaluación | ¿Cumple el criterio? ¿Sirve para lo que se necesita? |
| 06 Despliegue | ¿Cómo se pone a funcionar y cómo se vigila? |
""")
c.guardar('01_business_understanding.ipynb')


# =============================================================================
# 02 · COMPRENSIÓN DE LOS DATOS
# =============================================================================
c = Cuaderno('02', 'Comprensión de los datos', 'Data understanding', """
Aquí se responde si los datos alcanzan. Se revisan las fuentes, se mide la calidad, se
decide el periodo de trabajo y se explora el clima del municipio.

El código de cálculo vive en `src/`: este cuaderno lo llama y explica los resultados.
""")

c.md("""
## 1. Las fuentes

| Fuente | Qué aporta | Resolución | Cómo se obtuvo |
|---|---|---|---|
| IDEAM, portal DHIME | Lluvia | Diaria (1967–2026) | Descarga manual, tres tramos |
| IDEAM, portal DHIME | Lluvia total del mes | Mensual (1965–2026) | Descarga manual, dos tramos |
| IDEAM, portal DHIME | Temperatura máxima y mínima | Diaria (2000–2026) | Descarga manual |
| NOAA, Climate Prediction Center | Índice ONI (El Niño) | Mensual | Tabla pública |

Los archivos originales quedan intactos en `data/bronze/`. Nada de lo que hace este
proyecto los modifica: todo lo derivado se escribe en `silver/` y `gold/`.
""")
c.code(CABECERA + """
from src import data_ingestion, data_quality, window_analysis

informe = data_ingestion.ejecutar()
""")
c.md("""
**Lo que pasó al unir las fuentes.** Tres cosas que valía la pena mirar:

- Uno de los archivos de lluvia diaria traía **mezclados registros de otra estación**
  (NATAIMA - AUT). Si no se separan, se estarían sumando lluvias de dos sitios distintos.
- Los tramos descargados **se traslapan** en sus bordes. Hay filas repetidas, pero en
  ninguna fecha los dos archivos se contradicen: son la misma información bajada dos veces.
- Las dos fuentes de lluvia (la suma de los días y el total mensual oficial) **coinciden
  exactamente en los 661 meses donde ambas existen**. Eso valida combinarlas: no se están
  pegando dos series distintas.
""")

c.md("""
## 2. ¿Qué tan completos y confiables son los datos?
""")
c.code("""
calidad = data_quality.revisar()
""")
c.code("""
datos = data_quality.cargar_silver()
disponibilidad = data_quality.disponibilidad_anual(datos['diaria'], datos['temperatura_diaria'], datos['oni'])
viz.mapa_disponibilidad(disponibilidad, 'Disponibilidad anual dentro de la ventana de trabajo')
plt.show()

tramos = data_quality.vacios(datos['diaria'])
viz.vacios_en_el_tiempo(tramos)
plt.show()
display(tramos[tramos['dias'] >= 30])
""")
c.md("""
**Cómo leerlo.** La lluvia está casi completa (95,5 % de los días). La temperatura solo
existe desde el año 2000 y con vacíos, sobre todo la mínima: eso va a pesar cuando haya
que decidir qué variables usar.

Los vacíos **no están repartidos al azar**: se concentran de 2015 en adelante, y el mayor
son 122 días seguidos en 2016, justo al final del episodio de El Niño más fuerte del
registro. Perder esos meses cuesta más que perder días sueltos, y por eso se declara en
lugar de rellenarse con datos inventados.
""")

c.md("""
## 3. ¿Con cuántos años se trabaja?

El registro tiene casi sesenta años, pero un modelo debe aprender del clima en el que va
a operar. Si el clima de los años sesenta se comporta distinto al de hoy, mezclarlos le
enseña relaciones que ya no se cumplen.
""")
c.code("""
ventana = window_analysis.comparar_tramos()
viz.comparacion_tramos(ventana, nombre='02_ventana_de_trabajo')
plt.show()
""")
c.md("""
**La decisión y su evidencia.**

- **Llueve lo mismo** en los dos tramos (1.410 frente a 1.467 mm al año; p = 0,51, o sea
  que la diferencia bien puede ser azar).
- **Pero se reparte distinto**: abril pasó de 191 a 236 mm y octubre bajó de 194 a 160 mm.
- **Y la relación con El Niño cambió**: la correlación con la sequía de mitad de año pasó
  de −0,28 a −0,53, y esa diferencia **sí** es significativa (p = 0,025).

Se trabaja entonces con **septiembre de 1996 a agosto de 2026**. El costo también se
declara: quedan la mitad de los eventos de sequía para aprender.
""")

c.md("""
## 4. ¿Cómo es el clima del municipio?
""")
c.code("""
from src import feature_engineering

gold = feature_engineering.construir()
viz.balance_hidrico(gold, nombre='02_balance_hidrico')
plt.show()
""")
c.md("""
**Aquí está el argumento del caso de estudio.** El Espinal recibe unos 1.448 mm de lluvia
al año, más del doble que los municipios paperos del altiplano. Pero la demanda del
ambiente (la evapotranspiración) es de 1.781 mm y es **pareja todo el año**, mientras que
la lluvia se concentra en dos temporadas. El resultado: siete de los doce meses tienen
más demanda que lluvia.

No es un municipio con poca lluvia: es un municipio con mucha demanda y lluvia
concentrada.
""")
c.code("""
viz.serie_spi(gold, nombre='02_serie_spi3')
plt.show()

en_sequia = int((gold['spi3'] <= cfg.UMBRAL_SEQUIA).sum())
calculables = int(gold['spi3'].notna().sum())
print(f'Meses en sequía: {en_sequia} de {calculables} calculables ({100*en_sequia/calculables:.1f} %)')
print(f'Episodios independientes: {feature_engineering.episodios(gold["spi3"].values)}')
print(f'Relación entre clases: 1 mes seco por cada {(calculables-en_sequia)/en_sequia:.1f} normales')
""")
c.md("""
**El desbalance importa.** Uno de cada seis meses está en sequía. Un modelo que nunca
avise acierta el 84 % de las veces y no sirve para nada, así que más adelante no se mide
con exactitud sino con métricas de detección.
""")

c.md("""
## 5. ¿De dónde puede venir la capacidad de anticipar?

Si la lluvia pasada no anticipa la futura, la información tiene que venir de afuera. El
candidato natural es El Niño, medido con el índice ONI.

Un cuidado importante: el ONI se publica por trimestres y cada uno se nombra por su mes
central (el ONI de julio es el promedio de junio, julio y agosto). Si se usara ese valor
para pronosticar agosto, se estaría usando el océano de agosto, que todavía no ha pasado.
Por eso a cada mes se le asigna el trimestre que **termina** en él: el ONI de julio es el
de mayo, junio y julio, que es lo último que se conoce al cierre de julio.
""")
c.code("""
from scipy.stats import pearsonr

pares = gold.dropna(subset=['oni', 'objetivo_spi3'])
temporadas = {'Seca principal (jun–sep)': [6, 7, 8, 9], 'Seca secundaria (dic–feb)': [12, 1, 2],
              'Lluviosa (mar–may)': [3, 4, 5], 'Lluviosa (oct–nov)': [10, 11]}
filas = []
mes_objetivo = (pares['fecha'] + pd.offsets.MonthBegin(1)).dt.month
for nombre, meses in temporadas.items():
    sel = mes_objetivo.isin(meses)
    r, p = pearsonr(pares.loc[sel, 'oni'], pares.loc[sel, 'objetivo_spi3'])
    filas.append({'temporada': nombre, 'pares': int(sel.sum()), 'correlacion': round(r, 3),
                  'p': round(p, 4), 'significativa': p < 0.05})
r_total, p_total = pearsonr(pares['oni'], pares['objetivo_spi3'])
print(f'Sobre el año completo: r = {r_total:+.3f} (p = {p_total:.3f})')
display(pd.DataFrame(filas))
""")
c.md("""
**La señal existe, pero es estacional.** Sobre el año completo la correlación es casi
nula. Al separar por temporada aparece: en la temporada seca de mitad de año, a mayor
valor del ONI, más seco el mes siguiente. Esa es la pista que la fase de preparación va a
convertir en variable.

## 6. Conclusión de la fase

| Pregunta | Respuesta |
|---|---|
| ¿Alcanzan los datos? | Sí: 344 meses utilizables de 360, con 95,5 % de días registrados |
| ¿Son confiables? | Sí: ningún valor imposible y las dos fuentes de lluvia coinciden |
| ¿Hay suficientes eventos? | 52 meses en sequía en 26 episodios: alcanza, con cautela |
| ¿Qué periodo se usa? | Los últimos 30 años, porque el clima cambió su relación con El Niño |
| ¿De dónde saldría la anticipación? | Del ciclo de El Niño, y solo en la temporada seca |
""")
c.guardar('02_data_understanding.ipynb')
print('  (fases 03 a 06 en build_notebooks_2.py)')
