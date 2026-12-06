# Capa bronze · datos originales

Aquí está lo que se descargó, **tal como se descargó**. Ningún proceso del proyecto
escribe en esta carpeta. Si un archivo se corrige, se reemplaza completo y se anota en el
manifiesto.

## Qué hay

| Carpeta | Contenido | Fuente |
|---|---|---|
| `precipitacion/` | Lluvia diaria (3 tramos, 1967–2026) y total mensual (2 tramos, 1965–2026) de CHICORAL | IDEAM, portal DHIME |
| `precipitacion_vecinas/` | Lluvia de NATAIMA y AEROPUERTO FARCA | IDEAM, portal DHIME |
| `temperatura/` | Temperatura máxima y mínima diaria (2000–2026) | IDEAM, portal DHIME |
| `enso/` | Índice ONI, que mide El Niño | NOAA, Climate Prediction Center |
| `agricultura/` | Evaluaciones Agropecuarias Municipales y ficha del municipio | Agronet (MADR) y DANE |

El detalle de cada archivo está en `manifest_sources.csv`.

## Cosas que hay que saber antes de usarlos

1. **Un archivo trae dos estaciones.** `precipitacion_diaria_2000_2026.csv` incluye 1.599
   registros de NATAIMA - AUT mezclados con los de CHICORAL. El pipeline los separa.
2. **Los tramos se traslapan.** Los archivos que terminan y empiezan en 1980 comparten
   meses. Son 364 filas repetidas, sin contradicciones entre ellas.
3. **La temperatura arranca en 2000** y buena parte no está en nivel definitivo: la
   máxima no tiene ningún registro definitivo.
4. **Las estaciones vecinas no se usan para rellenar vacíos.** Se evaluaron y ninguna
   alcanzó la correlación necesaria; además ninguna registra dato después de noviembre de
   2010. Se conservan porque sustentan esa decisión.

## Columnas de los archivos del IDEAM

| Columna | Significado |
|---|---|
| `CodigoEstacion`, `NombreEstacion` | Identificación de la estación |
| `Variable`, `Parametro` | Qué se midió |
| `Fecha` | Día o mes de la medición |
| `Valor`, `Unidad` | La medición |
| `NivelAprobacion` | Qué tan revisado está: Definitivo, Preliminar o En revisión |
