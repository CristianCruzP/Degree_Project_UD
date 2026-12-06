# -*- coding: utf-8 -*-
"""Pruebas de la capa bronze → silver.

Verifican lo que el proyecto afirma en el documento: que la depuración deja una sola
estación, que no quedan fechas repetidas, que las dos fuentes de lluvia coinciden y
que la serie queda dentro de la ventana de trabajo.

    pytest tests/ -v
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg
from src import data_ingestion


@pytest.fixture(scope='module')
def silver():
    if not (cfg.SILVER / 'precipitacion_chicoral_mensual.csv').exists():
        data_ingestion.ejecutar(verbose=False)
    leer = lambda n: pd.read_csv(cfg.SILVER / n, parse_dates=['fecha'])
    return {'diaria': leer('precipitacion_chicoral_diaria.csv'),
            'mensual': leer('precipitacion_chicoral_mensual.csv'),
            'temperatura': leer('temperatura_chicoral_diaria.csv'),
            'oni': leer('oni_mensual.csv')}


def test_existen_los_archivos_de_silver():
    esperados = ['precipitacion_chicoral_diaria.csv', 'precipitacion_chicoral_mensual.csv',
                 'temperatura_chicoral_diaria.csv', 'temperatura_chicoral_mensual.csv',
                 'oni_mensual.csv', 'data_dictionary_silver.csv']
    faltan = [n for n in esperados if not (cfg.SILVER / n).exists()]
    assert not faltan, f'faltan archivos en silver: {faltan}'


def test_solo_queda_la_estacion_de_estudio():
    bronze = data_ingestion.cargar_bronze()
    limpio, informe = data_ingestion.depurar(bronze)
    estaciones = set(limpio.loc[limpio['variable'] != 'oni', 'codigo_estacion'].unique())
    assert estaciones == {cfg.ESTACION}
    assert informe['registros_otras_estaciones'] > 0, 'la prueba pierde sentido si no había ajenos'


def test_no_quedan_fechas_repetidas(silver):
    for nombre, tabla in silver.items():
        assert not tabla['fecha'].duplicated().any(), f'hay fechas repetidas en {nombre}'


def test_las_dos_fuentes_de_lluvia_coinciden():
    bronze = data_ingestion.cargar_bronze()
    limpio, _ = data_ingestion.depurar(bronze)
    verificacion = data_ingestion.verificar_fuentes(limpio)
    assert verificacion['meses_comparables'] > 500
    assert verificacion['meses_identicos'] == verificacion['meses_comparables']
    assert verificacion['diferencia_maxima_mm'] < 0.05


def test_la_serie_queda_dentro_de_la_ventana(silver):
    for nombre in ('diaria', 'mensual'):
        tabla = silver[nombre]
        primeras = (tabla['fecha'].dt.year * 100 + tabla['fecha'].dt.month)
        assert primeras.min() >= cfg.VENTANA_INICIO[0] * 100 + cfg.VENTANA_INICIO[1]
        assert primeras.max() <= cfg.VENTANA_FIN[0] * 100 + cfg.VENTANA_FIN[1]


def test_la_ventana_tiene_los_meses_esperados(silver):
    mensual = silver['mensual']
    assert len(mensual) == len(cfg.eje_mensual()), 'el eje mensual debe cubrir los 360 meses'
    utilizables = int(mensual['precipitacion_mm'].notna().sum())
    assert utilizables >= 0.9 * len(mensual), f'solo {utilizables} meses utilizables'


def test_los_valores_estan_en_rangos_posibles(silver):
    lo, hi = cfg.RANGOS_VALIDOS['precipitacion_diaria']
    v = silver['diaria']['precipitacion_mm'].dropna()
    assert v.between(lo, hi).all()
    ambas = silver['temperatura'].dropna(subset=['tmax', 'tmin'])
    assert (ambas['tmax'] > ambas['tmin']).all(), 'hay días con máxima menor o igual a la mínima'


def test_los_meses_completos_vienen_del_registro_diario(silver):
    mensual = silver['mensual']
    diarios = mensual[mensual['origen'] == 'diaria']
    proporcion = diarios['dias_registrados'] / diarios['dias_del_mes']
    assert (proporcion >= cfg.COBERTURA_MES).all(), \
        'un mes marcado como "diaria" no alcanza el 90 % de días'
