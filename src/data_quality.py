# -*- coding: utf-8 -*-
"""Control de calidad sobre la capa silver.

Genera reports/data_quality/quality_report.csv con una fila por verificación, y
funciones auxiliares que los cuadernos usan para las figuras de calidad.
"""
import calendar

import numpy as np
import pandas as pd

from . import config as cfg


def cargar_silver():
    leer = lambda n: pd.read_csv(cfg.SILVER / n, parse_dates=['fecha'])
    return {'diaria': leer('precipitacion_chicoral_diaria.csv'),
            'mensual': leer('precipitacion_chicoral_mensual.csv'),
            'temperatura_diaria': leer('temperatura_chicoral_diaria.csv'),
            'temperatura_mensual': leer('temperatura_chicoral_mensual.csv'),
            'oni': leer('oni_mensual.csv')}


def disponibilidad_anual(diaria, temperatura, oni):
    """Porcentaje de días (o meses) con dato por año y variable. Para el mapa de calor."""
    filas = {}
    dias_anio = lambda y: 366 if calendar.isleap(y) else 365
    conteo = diaria['fecha'].dt.year.value_counts()
    filas['Lluvia diaria'] = {y: min(100, 100 * n / dias_anio(y)) for y, n in conteo.items()}
    for col, nombre in [('tmax', 'Temperatura máxima'), ('tmin', 'Temperatura mínima')]:
        sub = temperatura.dropna(subset=[col])
        conteo = sub['fecha'].dt.year.value_counts()
        filas[nombre] = {y: min(100, 100 * n / dias_anio(y)) for y, n in conteo.items()}
    conteo = oni['fecha'].dt.year.value_counts()
    filas['ONI'] = {y: min(100, 100 * n / 12) for y, n in conteo.items()}
    return pd.DataFrame(filas).T.sort_index(axis=1)


def vacios(diaria):
    """Tramos continuos sin dato en la serie diaria."""
    fechas = pd.DatetimeIndex(diaria['fecha'])
    todos = pd.date_range(fechas.min(), fechas.max(), freq='D')
    faltan = todos.difference(fechas)
    bloques = []
    if len(faltan):
        ini = prev = faltan[0]
        for f in faltan[1:]:
            if (f - prev).days > 1:
                bloques.append((ini, prev))
                ini = f
            prev = f
        bloques.append((ini, prev))
    return pd.DataFrame([{'inicio': a.date(), 'fin': b.date(), 'dias': (b - a).days + 1}
                         for a, b in bloques]).sort_values('dias', ascending=False)


def fuera_de_rango(serie, nombre):
    lo, hi = cfg.RANGOS_VALIDOS[nombre]
    v = serie.dropna()
    return {'variable': nombre, 'regla': f'[{lo}, {hi}]', 'n': len(v),
            'minimo': round(float(v.min()), 2) if len(v) else None,
            'maximo': round(float(v.max()), 2) if len(v) else None,
            'fuera_de_rango': int(((v < lo) | (v > hi)).sum())}


def revisar(datos=None, guardar=True, verbose=True):
    """Corre todas las verificaciones y devuelve el informe como DataFrame."""
    d = datos or cargar_silver()
    dia, mes = d['diaria'], d['mensual']
    temp, oni = d['temperatura_diaria'], d['oni']

    filas = []
    add = lambda chequeo, resultado, ok, detalle='': filas.append(
        {'chequeo': chequeo, 'resultado': resultado, 'estado': 'ok' if ok else 'revisar',
         'detalle': detalle})

    # --- cobertura
    dias_posibles = (dia['fecha'].max() - dia['fecha'].min()).days + 1
    cobertura = 100 * len(dia) / dias_posibles
    add('Cobertura de la lluvia diaria', f'{len(dia):,} de {dias_posibles:,} días ({cobertura:.1f} %)',
        cobertura >= 90, 'Se espera al menos 90 %')
    utilizables = int(mes['precipitacion_mm'].notna().sum())
    add('Meses utilizables', f'{utilizables} de {len(mes)}', utilizables / len(mes) >= 0.9,
        'Meses con lluvia por registro diario o total oficial')
    for origen, n in mes['origen'].value_counts().items():
        add(f'Meses de origen "{origen}"', str(n), True)

    # --- rangos y consistencia
    for serie, nombre in [(dia['precipitacion_mm'], 'precipitacion_diaria'),
                          (mes['precipitacion_mm'], 'precipitacion_mensual'),
                          (temp['tmax'], 'temperatura_maxima'),
                          (temp['tmin'], 'temperatura_minima'),
                          (oni['oni'], 'oni')]:
        r = fuera_de_rango(serie, nombre)
        add(f'Rango válido: {nombre}', f"{r['fuera_de_rango']} valores fuera de {r['regla']}",
            r['fuera_de_rango'] == 0, f"Observado entre {r['minimo']} y {r['maximo']}")
    ambas = temp.dropna(subset=['tmax', 'tmin'])
    invertidos = int((ambas['tmax'] <= ambas['tmin']).sum())
    add('Coherencia de la temperatura', f'{invertidos} días con máxima ≤ mínima', invertidos == 0,
        f'Sobre {len(ambas):,} días con ambas medidas')

    # --- duplicados
    for nombre, tabla, clave in [('lluvia diaria', dia, 'fecha'), ('lluvia mensual', mes, 'fecha'),
                                 ('temperatura', temp, 'fecha'), ('ONI', oni, 'fecha')]:
        dup = int(tabla.duplicated(clave).sum())
        add(f'Fechas repetidas en {nombre}', str(dup), dup == 0)

    # --- vacíos
    tramos = vacios(dia)
    largos = tramos[tramos['dias'] >= 30]
    add('Días sin dato en la ventana', f'{dias_posibles - len(dia):,}', True,
        f'{len(largos)} tramos de 30 días o más')
    if len(largos):
        peor = largos.iloc[0]
        add('Vacío más largo', f"{peor['dias']} días", peor['dias'] < 200,
            f"De {peor['inicio']} a {peor['fin']}")

    # --- valores extremos (se informan, no se corrigen)
    p99 = dia['precipitacion_mm'].quantile(0.99)
    extremos = dia[dia['precipitacion_mm'] > p99]
    add('Días de lluvia extrema', f'{len(extremos)} por encima del P99 ({p99:.1f} mm)', True,
        f"Máximo observado {dia['precipitacion_mm'].max():.1f} mm, se conservan por ser plausibles")

    informe = pd.DataFrame(filas)
    if guardar:
        informe.to_csv(cfg.CALIDAD / 'quality_report.csv', index=False)
        tramos.to_csv(cfg.CALIDAD / 'vacios_serie_diaria.csv', index=False)
    if verbose:
        revisar_texto(informe)
    return informe


def revisar_texto(informe):
    pendientes = informe[informe['estado'] == 'revisar']
    print(f'{len(informe)} verificaciones · {len(pendientes)} requieren revisión')
    for _, r in informe.iterrows():
        marca = ' ' if r['estado'] == 'ok' else '!'
        print(f"  {marca} {r['chequeo']:38s} {r['resultado']}")


if __name__ == '__main__':
    revisar()
