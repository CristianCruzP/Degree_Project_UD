# -*- coding: utf-8 -*-
"""Pruebas de la plataforma web (OE5).

Verifican tres cosas: que los servicios responden, que el protocolo de datos faltantes
se cumple y que la red que usa la página es la misma que se evaluó.

    pytest tests/test_plataforma.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / 'app'))
from src import config as cfg
from src import forecast_service as servicio


@pytest.fixture(autouse=True)
def registros_temporales(tmp_path, monkeypatch):
    """Las pruebas no deben ensuciar el registro de uso ni la bitácora del piloto."""
    monkeypatch.setattr(servicio, 'REGISTROS', tmp_path)


@pytest.fixture(scope='module')
def cliente():
    from app import app
    app.config['TESTING'] = True
    return app.test_client()


@pytest.mark.parametrize('ruta', ['/', '/api/estado', '/api/historico', '/api/metricas',
                                  '/api/validacion', '/api/salud'])
def test_los_servicios_responden(cliente, ruta):
    assert cliente.get(ruta).status_code == 200


def test_la_salud_no_carga_la_red(cliente):
    servicio.redes.cache_clear()
    datos = cliente.get('/api/salud').get_json()
    assert datos['estado'] == 'ok' and datos['redes_disponibles'] == 4
    assert servicio.redes.cache_info().currsize == 0


def test_se_suspende_si_faltan_mas_del_10_por_ciento():
    gold = servicio.leer_gold()
    _, _, faltantes = servicio.ventana_de_entrada(gold)
    estado = servicio.estado_actual(registrar=False)
    assert (estado['modelo']['estado'] == 'suspendido') == (faltantes > servicio.MAXIMO_FALTANTES)


def test_con_datos_completos_la_red_pronostica(monkeypatch):
    gold = servicio.leer_gold()
    completo = gold[gold['fecha'] <= '2026-01-01'].copy()      # ventana ago 2025 a ene 2026, sin vacíos
    monkeypatch.setattr(servicio, 'leer_gold', lambda: completo)
    estado = servicio.estado_actual(registrar=False)
    assert estado['modelo']['estado'] in ('aviso', 'sin_aviso')
    assert estado['mes_pronosticado'] == '2026-02'


def test_la_red_de_la_plataforma_es_la_evaluada():
    """La probabilidad en vivo debe reproducir la guardada del último pliegue."""
    d = np.load(cfg.GOLD / 'dataset_lstm.npz', allow_pickle=True)
    p = np.load(cfg.REPORTES / 'predicciones.npz', allow_pickle=True)
    gold = servicio.leer_gold()
    ultimo = len(d['X']) - 1
    fila = int(np.flatnonzero(gold['fecha'] == pd.Timestamp(d['fechas'][ultimo]))[0])
    en_vivo = servicio.pronosticar(d['X'][ultimo], gold, fila)['probabilidad']
    assert en_vivo == pytest.approx(p['LSTM_(lluvia_mínima)'][ultimo], abs=2e-3)


def test_la_validacion_coincide_con_la_tabla_de_resultados():
    filas = pd.DataFrame(servicio.validacion())
    tabla = pd.read_csv(cfg.REPORTES / 'resultados_modelos.csv').set_index('modelo')
    sequias = filas['sequia_real']
    for aviso, modelo in [('aviso_red', 'LSTM (lluvia mínima)'), ('aviso_probabilidad', 'Conteo de años (lluvia mínima)')]:
        recall = 100 * (filas[aviso] & sequias).sum() / sequias.sum()
        assert round(recall, 1) == tabla.loc[modelo, 'recall_%']
    assert len(filas) == 157 and sequias.sum() == 28


def test_la_bitacora_no_repite_el_mismo_mes():
    servicio.estado_actual(registrar=True)
    servicio.estado_actual(registrar=True)
    bitacora = pd.read_csv(servicio.REGISTROS / 'alertas.csv')
    assert len(bitacora) == 1


def test_la_lluvia_minima_es_el_limite_de_la_sequia():
    """Con un poco menos de la lluvia mínima el SPI-3 cae en sequía; con un poco más, no."""
    from src.feature_engineering import spi
    gold = servicio.leer_gold()
    prob = servicio.probabilidad_sequia(gold, len(gold) - 1)
    assert 0 <= prob['probabilidad'] <= 1
    siguiente = gold['fecha'].iloc[-1] + pd.offsets.MonthBegin(1)
    for margen, en_sequia in [(-10, True), (10, False)]:
        lluvia = np.append(gold['precipitacion_mm'].to_numpy(), prob['lluvia_minima_mm'] + margen)
        fechas = list(gold['fecha']) + [siguiente]
        z = spi(lluvia, [(f.year, f.month) for f in fechas], 3)
        assert (z[-1] <= cfg.UMBRAL_SEQUIA) == en_sequia


@pytest.mark.parametrize('archivo', ['resultados_modelos.csv', 'resultados_temporada_seca.csv'])
def test_la_lstm_de_lluvia_minima_cumple_el_criterio(archivo):
    """OE6: superar a la persistencia en recall y F1 con precision >= 40 %, en el año y en la temporada seca."""
    tabla = pd.read_csv(cfg.REPORTES / archivo).set_index('modelo')
    assert tabla.loc['LSTM (lluvia mínima)', 'supera_persistencia']


def test_el_conteo_del_pipeline_es_el_de_la_pagina():
    """El conteo guardado por el pipeline es exactamente el que calcula la plataforma."""
    p = np.load(cfg.REPORTES / 'predicciones.npz', allow_pickle=True)
    d = np.load(cfg.GOLD / 'dataset_lstm.npz', allow_pickle=True)
    gold = servicio.leer_gold()
    for k in (int(d['pliegue_inicio'][0]), len(d['X']) - 1):
        fila = int(np.flatnonzero(gold['fecha'] == pd.Timestamp(d['fechas'][k]))[0])
        esperado = servicio.probabilidad_sequia(gold, fila, solo_pasado=True)['probabilidad']
        assert p['Conteo_de_años_(lluvia_mínima)'][k] == pytest.approx(esperado)


def test_la_validacion_de_la_probabilidad_solo_usa_el_pasado():
    gold = servicio.leer_gold()
    i = 150
    completa = servicio.probabilidad_sequia(gold, i, solo_pasado=True)
    recortada = servicio.probabilidad_sequia(gold.iloc[:i + 1].copy(), i, solo_pasado=True)
    assert completa['anios'] == recortada['anios']
    assert completa['veces_por_debajo'] == recortada['veces_por_debajo']
