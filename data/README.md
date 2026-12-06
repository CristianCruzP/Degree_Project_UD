# Datos del proyecto

Los datos se organizan en tres capas. La regla es simple: **cada capa se genera a partir
de la anterior y nunca se edita a mano**. Si algo hay que corregir, se corrige en el
código que la produce y se vuelve a correr el pipeline.

```
bronze/   lo que se descargó, sin tocar
   ↓      src/data_ingestion.py
silver/   limpio, homologado y recortado a la ventana de trabajo
   ↓      src/feature_engineering.py y src/preprocessing.py
gold/     variables construidas y conjunto listo para el modelo
```

| Capa | Qué contiene | Se edita a mano | Se versiona |
|---|---|---|---|
| `bronze/` | Archivos originales del IDEAM y la NOAA | Nunca | Sí (7 MB) |
| `silver/` | Series limpias, sin duplicados ni registros ajenos | No | Sí |
| `gold/` | Índices, variables del modelo y secuencias | No | Sí |

## Cómo se regenera todo

```bash
python run_pipeline.py --sin-modelo
```

Toma unos siete segundos y deja `silver/` y `gold/` reconstruidos desde `bronze/`.

## Trazabilidad

- `bronze/manifest_sources.csv` dice de dónde salió cada archivo original.
- `silver/data_dictionary_silver.csv` define cada columna de la capa limpia.
- `gold/dataset_metadata.json` registra las decisiones con las que se armó el conjunto
  final: ventana de trabajo, definición del objetivo, variables y esquema de evaluación.
- `reports/data_quality/quality_report.csv` guarda el resultado de las verificaciones.
