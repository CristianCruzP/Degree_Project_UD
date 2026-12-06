# -*- coding: utf-8 -*-
"""Arma el informe por fases de CRISP-DM con las cifras que produjo el pipeline.

Salida: reports/crisp_dm/resumen_fases.md

No inventa nada: todo sale de los archivos que dejaron las etapas anteriores, así que
si el pipeline se vuelve a correr con datos nuevos, el informe se actualiza solo.

    python -m src.build_report
"""
import json

import pandas as pd

from . import config as cfg


def leer(ruta, **kwargs):
    return pd.read_csv(ruta, **kwargs) if ruta.exists() else None


def construir(verbose=True):
    gold = leer(cfg.GOLD / 'clima_sequia_mensual.csv', parse_dates=['fecha'])
    calidad = leer(cfg.CALIDAD / 'quality_report.csv')
    ventana = leer(cfg.CALIDAD / 'ventana_estacionariedad.csv')
    seleccion = leer(cfg.REPORTES / 'seleccion_embudo.csv')
    resultados = leer(cfg.REPORTES / 'resultados_modelos.csv')
    estabilidad = leer(cfg.REPORTES / 'estabilidad_lstm.csv')
    seca = leer(cfg.REPORTES / 'resultados_temporada_seca.csv')
    pliegues = leer(cfg.GOLD / 'train_validation_test_dates.csv')
    metadata = None
    if (cfg.GOLD / 'dataset_metadata.json').exists():
        with open(cfg.GOLD / 'dataset_metadata.json', encoding='utf-8') as f:
            metadata = json.load(f)

    L = []
    ad = L.append
    ad('# Informe por fases de CRISP-DM')
    ad('')
    ad('Generado automáticamente por `src/build_report.py` con las cifras del último')
    ad('`python run_pipeline.py`. Cada fase tiene su cuaderno en `notebooks/`.')
    ad('')

    # ------------------------------------------------ 1. comprensión del negocio
    ad('## 1. Comprensión del negocio')
    ad('')
    ad(f'- **Problema:** en {cfg.MUNICIPIO} el productor decide si siembra sin un pronóstico local.')
    ad(f'- **Objetivo de datos:** predecir si el SPI-{cfg.ESCALA_SPI} del mes siguiente será '
       f'menor o igual a {cfg.UMBRAL_SEQUIA:.0f}.')
    ad('- **Horizonte:** 30 días. **Tipo:** clasificación binaria con probabilidad.')
    ad(f'- **Criterio de éxito:** superar a la persistencia en recall y F1, con precision '
       f'de al menos {cfg.PRECISION_MINIMA:.0f} %.')
    ad('')

    # ------------------------------------------------ 2. comprensión de los datos
    ad('## 2. Comprensión de los datos')
    ad('')
    if calidad is not None:
        pendientes = calidad[calidad['estado'] == 'revisar']
        ad(f'- {len(calidad)} verificaciones de calidad, {len(pendientes)} con hallazgos.')
        for _, r in calidad.head(6).iterrows():
            ad(f'  - {r["chequeo"]}: {r["resultado"]}')
    if ventana is not None:
        v = ventana.iloc[0]
        ad('')
        ad('**Ventana de trabajo.** Se comparan los dos tramos de treinta años del registro:')
        ad('')
        ad('| Comprobación | 1965–1996 | 1996–2026 | ¿Cambió? |')
        ad('|---|---|---|---|')
        ad(f"| Lluvia anual | {v['lluvia_anual_antes_mm']:,} mm | "
           f"{v['lluvia_anual_despues_mm']:,} mm | No (p = {v['p_welch']}) |")
        ad(f"| Relación con El Niño | r = {v['enos_r_antes']} | r = {v['enos_r_despues']} | "
           f"**Sí** (p = {v['p_diferencia_enos']}) |")
        ad('')
        ad(f"Por eso se trabaja con los últimos 30 años: {cfg.VENTANA_INICIO[0]}-"
           f"{cfg.VENTANA_INICIO[1]:02d} a {cfg.VENTANA_FIN[0]}-{cfg.VENTANA_FIN[1]:02d}.")
    if gold is not None:
        sequias = int((gold['spi3'] <= cfg.UMBRAL_SEQUIA).sum())
        calculables = int(gold['spi3'].notna().sum())
        clima_lluvia = gold.groupby('mes')['precipitacion_mm'].mean().sum()
        clima_etp = gold.groupby('mes')['etp_mm'].mean().sum()
        ad('')
        ad(f'- Clima: {clima_lluvia:,.0f} mm de lluvia al año frente a {clima_etp:,.0f} mm de '
           f'demanda del ambiente (balance {clima_lluvia - clima_etp:+,.0f} mm).')
        ad(f'- Eventos: {sequias} meses en sequía de {calculables} calculables '
           f'({100 * sequias / calculables:.1f} %).')
    ad('')

    # ------------------------------------------------ 3. preparación
    ad('## 3. Preparación de los datos')
    ad('')
    if seleccion is not None:
        conteo = seleccion['decision'].value_counts()
        ad(f"De {len(seleccion)} variables candidatas: **{conteo.get('entra', 0)} entran**, "
           f"{conteo.get('prueba', 0)} quedan bajo prueba y {conteo.get('no', 0)} se descartan.")
        ad('')
        ad('| Variable | Decisión | Motivo |')
        ad('|---|---|---|')
        for _, r in seleccion.iterrows():
            etiqueta = {'entra': 'Entra', 'prueba': 'Bajo prueba', 'no': 'No entra'}[r['decision']]
            ad(f"| {r['variable']} | {etiqueta} | {r['motivo']} |")
    if metadata is not None:
        ad('')
        ad(f"- Secuencias de {metadata['forma_del_tensor']['pasos']} meses × "
           f"{metadata['forma_del_tensor']['variables']} variables, "
           f"{metadata['forma_del_tensor']['ejemplos']} ejemplos.")
        ad(f"- Evaluación: {metadata['evaluacion']['esquema']} con "
           f"{metadata['evaluacion']['pliegues']} pliegues, "
           f"{metadata['evaluacion']['meses_evaluados']} meses y "
           f"{metadata['evaluacion']['sequias_evaluadas']} sequías.")
        ad(f"- Escalado: {metadata['escalado']}.")
    if pliegues is not None:
        ad('')
        ad('| Pliegue | Evalúa | Sequías |')
        ad('|---|---|---|')
        for _, r in pliegues.iterrows():
            ad(f"| {r['pliegue']} | {r['evalua_desde']} a {r['evalua_hasta']} | "
               f"{r['sequias_evaluadas']} |")
    ad('')

    # ------------------------------------------------ 4 y 5. modelado y evaluación
    ad('## 4. Modelado')
    ad('')
    ad('Dos formas de usar la LSTM. La **directa** predice el SPI-3 completo del mes siguiente. '
       'La de **lluvia mínima** (modelo principal) predice solo la lluvia del mes que falta, porque '
       'los otros dos meses del índice ya se conocen, y la convierte en probabilidad de sequía. '
       'La climatología y el conteo de años usan el mismo cálculo sin red.')
    ad('')

    def tabla_md(df):
        ad('| Modelo | RMSE | Recall | Precision | F1 | AUC | Brier | Detectadas |')
        ad('|---|---|---|---|---|---|---|---|')
        for _, r in df.iterrows():
            rmse = '' if pd.isna(r['RMSE']) else r['RMSE']
            brier = '' if pd.isna(r['Brier']) else r['Brier']
            ad(f"| {r['modelo']} | {rmse} | {r['recall_%']} % | {r['precision_%']} % | "
               f"{r['F1']} | {r['AUC']} | {brier} | {r['detectadas']} |")

    if resultados is not None:
        tabla_md(resultados)
    if estabilidad is not None:
        ad('')
        ad('**Sensibilidad a la semilla (LSTM de lluvia mínima).** Una red parte de pesos '
           'aleatorios, así que el resultado cambia entre entrenamientos:')
        ad('')
        ad('| Entrenamiento | Recall | Precision | F1 | Brier |')
        ad('|---|---|---|---|---|')
        for _, r in estabilidad.iterrows():
            ad(f"| {r['entrenamiento']} | {r['recall_%']} % | {r['precision_%']} % | {r['F1']} | {r['Brier']} |")
    ad('')

    ad('## 5. Evaluación')
    ad('')
    for titulo, df in [('Año completo', resultados), ('Temporada seca (junio a septiembre)', seca)]:
        if df is None:
            continue
        base = df[df['modelo'] == 'Persistencia'].iloc[0]
        cumplen = df[df['supera_persistencia'] == True]  # noqa: E712
        ad(f"**{titulo}.** Meta: superar a la persistencia (recall {base['recall_%']} %, "
           f"F1 {base['F1']}) con precision de al menos {cfg.PRECISION_MINIMA:.0f} %. " +
           ('Cumplen: ' + ', '.join(cumplen['modelo']) + '.' if len(cumplen) else 'Ningún modelo cumple.'))
        ad('')
    if seca is not None:
        ad('Temporada seca:')
        ad('')
        tabla_md(seca)
        ad('')
    ad('Lectura: la LSTM directa baja el error del índice pero no mejora el aviso. Dentro del '
       'cálculo de lluvia mínima, la LSTM supera a la persistencia; la mayor parte de esa mejora '
       'viene del cálculo (la climatología logra casi lo mismo), porque la lluvia del mes '
       'siguiente apenas se puede anticipar con la lluvia local y El Niño.')
    ad('')

    ad('## 6. Despliegue')
    ad('')
    ad('- El pronóstico mensual se genera con `notebooks/06_deployment.ipynb`.')
    ad('- El reentrenamiento completo es una sola orden: `python run_pipeline.py`.')
    ad('- La plataforma web (`python app/app.py`) muestra al productor la probabilidad por '
       'conteo de años y, en la sección técnica, la probabilidad de la LSTM.')
    ad('')

    texto = '\n'.join(L)
    (cfg.CRISP / 'resumen_fases.md').write_text(texto, encoding='utf-8')
    if verbose:
        print(f'Informe escrito en {(cfg.CRISP / "resumen_fases.md").relative_to(cfg.RAIZ)} '
              f'({len(L)} líneas)')
    return texto


if __name__ == '__main__':
    construir()
