# Capa silver · datos limpios

Lo que produce `src/data_ingestion.py` a partir de `bronze/`. Aquí las series ya están
unidas, sin registros ajenos ni duplicados, y recortadas a la **ventana de trabajo**
(septiembre de 1996 a agosto de 2026).

## Qué hay

| Archivo | Contenido |
|---|---|
| `precipitacion_chicoral_diaria.csv` | Un registro por día, con su nivel de aprobación |
| `precipitacion_chicoral_mensual.csv` | Lluvia del mes, su origen y cuántos días la respaldan |
| `precipitacion_chicoral_mensual_registro_completo.csv` | Igual, pero desde 1965: solo se usa para justificar la ventana |
| `temperatura_chicoral_diaria.csv` | Máxima y mínima del día |
| `temperatura_chicoral_mensual.csv` | Promedios mensuales, solo en meses con al menos el 90 % de días |
| `oni_mensual.csv` | Índice ONI, mes a mes |
| `data_dictionary_silver.csv` | Qué significa cada columna |

## Lo que se hizo para llegar aquí

1. Se unieron los archivos de bronze en una sola tabla.
2. Se retiraron 1.599 registros de otra estación que venían mezclados.
3. Se eliminaron 364 filas repetidas, tras comprobar que ninguna se contradecía.
4. La lluvia diaria se agregó a mensual con esta regla: **suma de los días si el mes tiene
   al menos el 90 % registrado; si no, el total mensual oficial del IDEAM**.
5. Se verificó que ambas fuentes coinciden: en los 661 meses donde existen las dos, la
   diferencia máxima es de 0,0 mm.
6. Se recortó a la ventana de trabajo.

## Cómo quedó

| Indicador | Valor |
|---|---|
| Días con lluvia registrada | 10.463 de 10.956 (95,5 %) |
| Meses utilizables | 344 de 360 |
| De ellos, del registro diario | 340 |
| Del total mensual oficial | 4 |
| Sin dato por ninguna vía | 16 |

Los 16 meses sin dato **se declaran, no se rellenan**. Rellenarlos con un promedio o con
una estación vecina metería valores inventados en la serie que después define los eventos
de sequía.
