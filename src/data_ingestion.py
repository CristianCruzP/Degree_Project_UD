# -*- coding: utf-8 -*-
"""Capa bronze a silver: unir, depurar y homologar.

Entrada : data/bronze/  (archivos tal como se descargaron del IDEAM y la NOAA)
Salida  : data/silver/  (series limpias, en formato largo y mensual)

Lo que hace, en orden:
  1. Lee cada archivo y lo lleva a un formato común.
  2. Quita los registros de otras estaciones que venían mezclados.
  3. Elimina filas repetidas por el traslape de los tramos descargados.
  4. Agrega la lluvia diaria a mensual, completando con el total oficial del IDEAM.
  5. Recorta a la ventana de trabajo y guarda.
"""
import calendar

import numpy as np
import pandas as pd

from . import config as cfg

COLUMNAS = ['fecha', 'codigo_estacion', 'nombre_estacion', 'variable', 'valor',
            'unidad', 'nivel_aprobacion', 'archivo']

NOMBRES = {
    'Día pluviométrico (convencional)': 'precipitacion_diaria',
    'Precipitación total mensual': 'precipitacion_mensual',
    'Temperatura máxima diaria': 'temperatura_maxima',
    'Temperatura mínima diaria': 'temperatura_minima',
}


def leer_dhime(ruta):
    """Lee un CSV descargado del portal DHIME del IDEAM y lo homologa."""
    df = pd.read_csv(ruta)
    df.columns = [c.strip() for c in df.columns]
    df['fecha'] = pd.to_datetime(df['Fecha'], errors='coerce')
    df['valor'] = pd.to_numeric(df['Valor'], errors='coerce')
    df['variable'] = df['Parametro'].map(NOMBRES).fillna(df['Parametro'])
    df = df.rename(columns={'CodigoEstacion': 'codigo_estacion',
                            'NombreEstacion': 'nombre_estacion',
                            'Unidad': 'unidad',
                            'NivelAprobacion': 'nivel_aprobacion'})
    df['archivo'] = ruta.name
    return df[COLUMNAS]


def leer_oni(ruta):
    """Índice ONI del Climate Prediction Center (NOAA)."""
    df = pd.read_csv(ruta)
    return pd.DataFrame({
        'fecha': pd.to_datetime(df['mes_central'] + '-01'),
        'codigo_estacion': 'NOAA-CPC',
        'nombre_estacion': 'Niño 3.4 (ONI)',
        'variable': 'oni',
        'valor': df['anomalia_oni'],
        'unidad': '°C',
        'nivel_aprobacion': 'Publicado',
        'archivo': ruta.name,
    })


def cargar_bronze():
    """Une todos los archivos de bronze en una sola tabla larga."""
    partes = [leer_dhime(r) for r in sorted((cfg.BRONZE / 'precipitacion').glob('*.csv'))]
    partes += [leer_dhime(r) for r in sorted((cfg.BRONZE / 'temperatura').glob('*.csv'))]
    partes.append(leer_oni(cfg.BRONZE / 'enso' / 'oni.csv'))
    return pd.concat(partes, ignore_index=True).sort_values(['variable', 'fecha'])


def depurar(df):
    """Quita otras estaciones y filas repetidas. Devuelve la tabla y un informe."""
    informe = {'registros_iniciales': len(df)}

    ajenos = df[(df['codigo_estacion'] != cfg.ESTACION) & (df['variable'] != 'oni')]
    informe['registros_otras_estaciones'] = len(ajenos)
    informe['otras_estaciones'] = ', '.join(sorted(ajenos['nombre_estacion'].dropna().unique()))
    df = df[(df['codigo_estacion'] == cfg.ESTACION) | (df['variable'] == 'oni')].copy()

    repetidas = df.duplicated(['variable', 'fecha'], keep=False)
    conflictos = df[repetidas].groupby(['variable', 'fecha'])['valor'].nunique()
    informe['filas_repetidas'] = int(repetidas.sum())
    informe['fechas_en_conflicto'] = int((conflictos > 1).sum())
    df = df.drop_duplicates(['variable', 'fecha'], keep='first').reset_index(drop=True)

    informe['registros_finales'] = len(df)
    return df, informe


def serie_mensual_precipitacion(df):
    """Agrega la lluvia diaria a mensual y completa con el total oficial del IDEAM.

    Regla: manda el agregado diario cuando el mes tiene al menos el 90 % de sus días;
    si no llega, se usa el total mensual oficial de la misma estación.
    """
    diaria = df[df['variable'] == 'precipitacion_diaria'].copy()
    diaria['anio'], diaria['mes'] = diaria['fecha'].dt.year, diaria['fecha'].dt.month
    agregado = (diaria.groupby(['anio', 'mes'])
                .agg(suma=('valor', 'sum'), dias_registrados=('valor', 'size'))
                .reset_index())
    agregado['dias_del_mes'] = [calendar.monthrange(a, m)[1]
                                for a, m in zip(agregado['anio'], agregado['mes'])]
    agregado['completo'] = agregado['dias_registrados'] >= cfg.COBERTURA_MES * agregado['dias_del_mes']

    oficial = df[df['variable'] == 'precipitacion_mensual'].copy()
    oficial['anio'], oficial['mes'] = oficial['fecha'].dt.year, oficial['fecha'].dt.month
    oficial = oficial[['anio', 'mes', 'valor']].rename(columns={'valor': 'oficial'})

    eje = pd.DataFrame(cfg.eje_mensual((1965, 1), (2026, 8)), columns=['anio', 'mes'])
    m = eje.merge(agregado, on=['anio', 'mes'], how='left').merge(oficial, on=['anio', 'mes'], how='left')
    usa_diaria = m['completo'].fillna(False)
    m['precipitacion_mm'] = np.where(usa_diaria, m['suma'].round(1), m['oficial'])
    m['origen'] = np.where(usa_diaria, 'diaria', np.where(m['oficial'].notna(), 'oficial', 'sin dato'))
    m['dias_registrados'] = m['dias_registrados'].fillna(0).astype(int)
    m['dias_del_mes'] = [calendar.monthrange(a, mm)[1] for a, mm in zip(m['anio'], m['mes'])]
    m['fecha'] = pd.to_datetime(dict(year=m['anio'], month=m['mes'], day=1))
    return m[['fecha', 'anio', 'mes', 'precipitacion_mm', 'origen',
              'dias_registrados', 'dias_del_mes']]


def verificar_fuentes(df):
    """Compara el agregado diario con el total mensual oficial donde ambos existen.

    Se hace sobre todo el registro, no solo la ventana: mientras más meses se
    comparen, más fuerte es la prueba de que ambas fuentes dicen lo mismo.
    """
    diaria = df[df['variable'] == 'precipitacion_diaria'].copy()
    diaria['anio'], diaria['mes'] = diaria['fecha'].dt.year, diaria['fecha'].dt.month
    agregado = (diaria.groupby(['anio', 'mes'])
                .agg(suma=('valor', 'sum'), dias=('valor', 'size')).reset_index())
    agregado['dias_mes'] = [calendar.monthrange(a, m)[1] for a, m in zip(agregado['anio'], agregado['mes'])]
    agregado = agregado[agregado['dias'] >= cfg.COBERTURA_MES * agregado['dias_mes']]

    oficial = df[df['variable'] == 'precipitacion_mensual'].copy()
    oficial['anio'], oficial['mes'] = oficial['fecha'].dt.year, oficial['fecha'].dt.month
    comun = agregado.merge(oficial[['anio', 'mes', 'valor']], on=['anio', 'mes'])
    comun['diferencia'] = (comun['suma'].round(1) - comun['valor']).abs()
    return {'meses_comparables': len(comun),
            'meses_identicos': int((comun['diferencia'] < 0.05).sum()),
            'diferencia_maxima_mm': round(float(comun['diferencia'].max()), 3)}


def serie_diaria_temperatura(df):
    tx = df[df['variable'] == 'temperatura_maxima'].set_index('fecha')['valor']
    tn = df[df['variable'] == 'temperatura_minima'].set_index('fecha')['valor']
    return pd.DataFrame({'tmax': tx, 'tmin': tn}).sort_index().rename_axis('fecha').reset_index()


def media_mensual(serie_fecha_valor, columna):
    """Promedio mensual de una serie diaria, solo en meses con al menos el 90 % de días."""
    s = serie_fecha_valor.dropna(subset=[columna])
    g = (pd.DataFrame({'anio': s['fecha'].dt.year, 'mes': s['fecha'].dt.month, 'v': s[columna]})
         .groupby(['anio', 'mes'])['v'].agg(['mean', 'size']).reset_index())
    g['dias_del_mes'] = [calendar.monthrange(a, m)[1] for a, m in zip(g['anio'], g['mes'])]
    g = g[g['size'] >= cfg.COBERTURA_MES * g['dias_del_mes']]
    return g.rename(columns={'mean': columna})[['anio', 'mes', columna]]


DICCIONARIO = [
    ('precipitacion_chicoral_diaria.csv', 'fecha', 'fecha', 'Día calendario'),
    ('precipitacion_chicoral_diaria.csv', 'precipitacion_mm', 'mm', 'Lluvia acumulada del día'),
    ('precipitacion_chicoral_diaria.csv', 'nivel_aprobacion', 'texto', 'Revisión del IDEAM: Definitivo, Preliminar o En revisión'),
    ('precipitacion_chicoral_mensual.csv', 'fecha', 'fecha', 'Primer día del mes'),
    ('precipitacion_chicoral_mensual.csv', 'precipitacion_mm', 'mm', 'Lluvia del mes: suma diaria o total oficial'),
    ('precipitacion_chicoral_mensual.csv', 'origen', 'texto', 'diaria, oficial o sin dato'),
    ('precipitacion_chicoral_mensual.csv', 'dias_registrados', 'días', 'Días con dato usados en la suma'),
    ('temperatura_chicoral_diaria.csv', 'tmax', '°C', 'Temperatura máxima del día'),
    ('temperatura_chicoral_diaria.csv', 'tmin', '°C', 'Temperatura mínima del día'),
    ('temperatura_chicoral_mensual.csv', 'tmax_media', '°C', 'Promedio mensual de la máxima diaria'),
    ('temperatura_chicoral_mensual.csv', 'tmin_media', '°C', 'Promedio mensual de la mínima diaria'),
    ('oni_mensual.csv', 'oni', '°C', 'Anomalía de temperatura del Pacífico (Niño 3.4)'),
    ('precipitacion_chicoral_mensual_registro_completo.csv', 'precipitacion_mm', 'mm',
     'Igual que la mensual, pero desde 1965: solo se usa para justificar la ventana de trabajo'),
]


def ejecutar(verbose=True):
    """Corre toda la capa bronze → silver y guarda los archivos."""
    bronze = cargar_bronze()
    limpio, informe = depurar(bronze)
    informe.update(verificar_fuentes(limpio))

    mensual = serie_mensual_precipitacion(limpio)
    mensual_ventana = mensual[[cfg.en_ventana(a, m) for a, m in zip(mensual['anio'], mensual['mes'])]]

    diaria = limpio[limpio['variable'] == 'precipitacion_diaria'][['fecha', 'valor', 'nivel_aprobacion']]
    diaria = diaria.rename(columns={'valor': 'precipitacion_mm'})
    diaria = diaria[[cfg.en_ventana(f.year, f.month) for f in diaria['fecha']]]

    temp_diaria = serie_diaria_temperatura(limpio)
    temp_mensual = (media_mensual(temp_diaria.rename(columns={'tmax': 'tmax_media'}), 'tmax_media')
                    .merge(media_mensual(temp_diaria.rename(columns={'tmin': 'tmin_media'}), 'tmin_media'),
                           on=['anio', 'mes'], how='outer').sort_values(['anio', 'mes']))
    temp_mensual['fecha'] = pd.to_datetime(dict(year=temp_mensual['anio'], month=temp_mensual['mes'], day=1))

    oni = limpio[limpio['variable'] == 'oni'][['fecha', 'valor']].rename(columns={'valor': 'oni'})
    oni['anio'], oni['mes'] = oni['fecha'].dt.year, oni['fecha'].dt.month

    diaria.to_csv(cfg.SILVER / 'precipitacion_chicoral_diaria.csv', index=False)
    mensual.to_csv(cfg.SILVER / 'precipitacion_chicoral_mensual_registro_completo.csv', index=False)
    mensual_ventana.to_csv(cfg.SILVER / 'precipitacion_chicoral_mensual.csv', index=False)
    temp_diaria.to_csv(cfg.SILVER / 'temperatura_chicoral_diaria.csv', index=False)
    temp_mensual[['fecha', 'anio', 'mes', 'tmax_media', 'tmin_media']].to_csv(
        cfg.SILVER / 'temperatura_chicoral_mensual.csv', index=False)
    oni[['fecha', 'anio', 'mes', 'oni']].to_csv(cfg.SILVER / 'oni_mensual.csv', index=False)
    pd.DataFrame(DICCIONARIO, columns=['archivo', 'columna', 'unidad', 'descripcion']).to_csv(
        cfg.SILVER / 'data_dictionary_silver.csv', index=False)

    informe['meses_ventana'] = len(mensual_ventana)
    informe['meses_utilizables'] = int(mensual_ventana['precipitacion_mm'].notna().sum())
    informe['dias_ventana'] = len(diaria)

    if verbose:
        print(f"Bronze: {informe['registros_iniciales']:,} registros")
        print(f"  se retiran {informe['registros_otras_estaciones']:,} de otras estaciones "
              f"({informe['otras_estaciones']})")
        print(f"  se retiran {informe['filas_repetidas']} filas repetidas "
              f"({informe['fechas_en_conflicto']} en conflicto)")
        print(f"  las dos fuentes de lluvia coinciden en {informe['meses_identicos']} de "
              f"{informe['meses_comparables']} meses (diferencia máxima "
              f"{informe['diferencia_maxima_mm']} mm)")
        print(f"Silver: {informe['meses_utilizables']} de {informe['meses_ventana']} meses "
              f"utilizables y {informe['dias_ventana']:,} días en la ventana de trabajo")
    return informe


if __name__ == '__main__':
    ejecutar()
