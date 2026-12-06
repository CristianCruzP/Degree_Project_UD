# -*- coding: utf-8 -*-
"""Capa silver a gold: construir el índice de sequía y las variables del modelo.

Entrada : data/silver/
Salida  : data/gold/clima_sequia_mensual.csv

Contiene, para cada mes de la ventana de trabajo:
  - la lluvia y los índices SPI a cuatro escalas,
  - la evapotranspiración potencial y el balance hídrico,
  - los indicadores de cómo llovió dentro del mes,
  - el ONI y su interacción con la temporada seca,
  - la variable objetivo: si el mes siguiente estará en sequía.
"""
import calendar
import math

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm

from . import config as cfg
from .data_quality import cargar_silver


# ------------------------------------------------------------------- índices
def spi(precipitacion, eje, escala, indices_ajuste=None):
    """Índice Estandarizado de Precipitación (McKee et al., 1993).

    Compara la lluvia acumulada de `escala` meses con la distribución histórica de
    ese mismo mes calendario. Si se pasa `indices_ajuste`, la distribución se estima
    solo con esos meses, que es como se evita mirar el futuro al evaluar un modelo.
    """
    n = len(eje)
    acumulado = np.full(n, np.nan)
    for i in range(escala - 1, n):
        ventana = precipitacion[i - escala + 1:i + 1]
        if not np.isnan(ventana).any():
            acumulado[i] = ventana.sum()

    z = np.full(n, np.nan)
    for mes in range(1, 13):
        todos = [i for i in range(n) if eje[i][1] == mes and not np.isnan(acumulado[i])]
        ajuste = todos if indices_ajuste is None else [i for i in todos if i in indices_ajuste]
        if len(ajuste) < 10:
            continue
        x = acumulado[ajuste]
        positivos = x[x > 0]
        if len(positivos) < 8:
            continue
        prob_cero = (len(x) - len(positivos)) / len(x)
        forma, _, escala_gamma = gamma.fit(positivos, floc=0)
        for i in todos:
            if acumulado[i] <= 0:
                p = prob_cero
            else:
                p = prob_cero + (1 - prob_cero) * gamma.cdf(acumulado[i], forma, loc=0, scale=escala_gamma)
            z[i] = norm.ppf(min(max(p, 1e-6), 1 - 1e-6))
    return z


def etp_hargreaves(fecha, tmax, tmin, latitud=cfg.LATITUD):
    """Evapotranspiración potencial diaria (Hargreaves-Samani, 1985), en mm."""
    if not (np.isfinite(tmax) and np.isfinite(tmin)) or tmax <= tmin:
        return np.nan
    lat = math.radians(latitud)
    dia_juliano = fecha.timetuple().tm_yday
    distancia = 1 + 0.033 * math.cos(2 * math.pi * dia_juliano / 365)
    declinacion = 0.409 * math.sin(2 * math.pi * dia_juliano / 365 - 1.39)
    angulo = math.acos(max(-1, min(1, -math.tan(lat) * math.tan(declinacion))))
    radiacion = (24 * 60 / math.pi) * 0.0820 * distancia * (
        angulo * math.sin(lat) * math.sin(declinacion)
        + math.cos(lat) * math.cos(declinacion) * math.sin(angulo)) * 0.408
    return 0.0023 * radiacion * ((tmax + tmin) / 2 + 17.8) * math.sqrt(tmax - tmin)


def indicadores_intramensuales(diaria):
    """Cómo se repartió la lluvia dentro de cada mes (los predictores del OE1)."""
    d = diaria.copy()
    d['anio'], d['mes'] = d['fecha'].dt.year, d['fecha'].dt.month
    filas = []
    for (anio, mes), grupo in d.groupby(['anio', 'mes']):
        valores = grupo.sort_values('fecha')['precipitacion_mm'].values
        dias_mes = calendar.monthrange(anio, mes)[1]
        if len(valores) < cfg.COBERTURA_MES * dias_mes:
            continue
        con_lluvia = valores[valores >= cfg.UMBRAL_LLUVIA]
        racha = maxima = 0
        for v in valores:
            racha = racha + 1 if v < cfg.UMBRAL_LLUVIA else 0
            maxima = max(maxima, racha)
        filas.append({'anio': anio, 'mes': mes,
                      'dias_con_lluvia': len(con_lluvia),
                      'dias_secos_consecutivos': maxima,
                      'intensidad_media': float(con_lluvia.mean()) if len(con_lluvia) else 0.0,
                      'intensidad_maxima': float(valores.max()),
                      'fraccion_dias_secos': float((valores < cfg.UMBRAL_LLUVIA).mean())})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------- gold
def construir(verbose=True):
    d = cargar_silver()
    eje = cfg.eje_mensual()
    tabla = pd.DataFrame(eje, columns=['anio', 'mes'])
    tabla['fecha'] = pd.to_datetime(dict(year=tabla['anio'], month=tabla['mes'], day=1))

    tabla = tabla.merge(d['mensual'][['anio', 'mes', 'precipitacion_mm', 'origen', 'dias_registrados']],
                        on=['anio', 'mes'], how='left')

    # --- evapotranspiración mensual
    temp = d['temperatura_diaria'].copy()
    temp['etp'] = [etp_hargreaves(f, a, b) for f, a, b in zip(temp['fecha'], temp['tmax'], temp['tmin'])]
    temp['anio'], temp['mes'] = temp['fecha'].dt.year, temp['fecha'].dt.month
    etp = (temp.dropna(subset=['etp']).groupby(['anio', 'mes'])['etp']
           .agg(['mean', 'size']).reset_index())
    etp['dias_del_mes'] = [calendar.monthrange(a, m)[1] for a, m in zip(etp['anio'], etp['mes'])]
    etp = etp[etp['size'] >= cfg.COBERTURA_MES * etp['dias_del_mes']]
    etp['etp_mm'] = etp['mean'] * etp['dias_del_mes']
    tabla = tabla.merge(etp[['anio', 'mes', 'etp_mm']], on=['anio', 'mes'], how='left')
    tabla = tabla.merge(d['temperatura_mensual'][['anio', 'mes', 'tmax_media', 'tmin_media']],
                        on=['anio', 'mes'], how='left')
    tabla['balance_hidrico_mm'] = tabla['precipitacion_mm'] - tabla['etp_mm']

    # --- índices SPI
    lluvia = tabla['precipitacion_mm'].values
    for escala in cfg.ESCALAS_SPI:
        tabla[f'spi{escala}'] = spi(lluvia, eje, escala)

    # --- indicadores intramensuales
    tabla = tabla.merge(indicadores_intramensuales(d['diaria']), on=['anio', 'mes'], how='left')

    # --- clima global y calendario
    # El ONI se nombra por el mes central del trimestre: el de julio es junio-julio-agosto.
    # Usarlo en julio para pronosticar agosto metería el océano de agosto. Por eso al mes t
    # se le asigna el trimestre que TERMINA en t (el centrado en t-1): lo que existe al
    # cierre del mes, sin información futura.
    oni_disponible = d['oni'].copy()
    mes_que_cierra = oni_disponible['fecha'] + pd.offsets.MonthBegin(1)
    oni_disponible['anio'], oni_disponible['mes'] = mes_que_cierra.dt.year, mes_que_cierra.dt.month
    tabla = tabla.merge(oni_disponible[['anio', 'mes', 'oni']], on=['anio', 'mes'], how='left')
    mes_siguiente = tabla['fecha'] + pd.offsets.MonthBegin(1)
    tabla['temporada_seca'] = mes_siguiente.dt.month.isin(cfg.MESES_SECA).astype(float)
    tabla['oni_x_seca'] = tabla['oni'] * tabla['temporada_seca']
    tabla['spi1_anterior'] = tabla['spi1'].shift(1)

    # --- variable objetivo: la condición del MES SIGUIENTE
    tabla['objetivo_spi3'] = tabla[f'spi{cfg.ESCALA_SPI}'].shift(-1)
    tabla['objetivo_sequia'] = np.where(tabla['objetivo_spi3'].isna(), np.nan,
                                        (tabla['objetivo_spi3'] <= cfg.UMBRAL_SEQUIA).astype(float))

    orden = ['fecha', 'anio', 'mes', 'precipitacion_mm', 'origen', 'dias_registrados',
             'tmax_media', 'tmin_media', 'etp_mm', 'balance_hidrico_mm',
             'spi1', 'spi3', 'spi6', 'spi12', 'spi1_anterior',
             'dias_con_lluvia', 'dias_secos_consecutivos', 'intensidad_media',
             'intensidad_maxima', 'fraccion_dias_secos',
             'oni', 'temporada_seca', 'oni_x_seca', 'objetivo_spi3', 'objetivo_sequia']
    tabla = tabla[orden]
    tabla.to_csv(cfg.GOLD / 'clima_sequia_mensual.csv', index=False)

    if verbose:
        calculables = int(tabla['spi3'].notna().sum())
        sequias = int((tabla['spi3'] <= cfg.UMBRAL_SEQUIA).sum())
        print(f'Gold: {len(tabla)} meses · SPI-3 calculable en {calculables} · '
              f'{sequias} meses en sequía ({100*sequias/calculables:.1f} %)')
        clima_lluvia = tabla.groupby('mes')['precipitacion_mm'].mean().sum()
        clima_etp = tabla.groupby('mes')['etp_mm'].mean().sum()
        print(f'  climatología: lluvia {clima_lluvia:,.0f} mm/año · ETP {clima_etp:,.0f} mm/año · '
              f'balance {clima_lluvia - clima_etp:+,.0f} mm')
        print(f'  guardado en {cfg.GOLD / "clima_sequia_mensual.csv"}')
    return tabla


def episodios(serie_spi, umbral=cfg.UMBRAL_SEQUIA):
    """Cuenta los episodios independientes de sequía (rachas de meses seguidos)."""
    total, dentro = 0, False
    for v in serie_spi:
        seco = (not np.isnan(v)) and v <= umbral
        if seco and not dentro:
            total += 1
        dentro = seco
    return total


if __name__ == '__main__':
    construir()
