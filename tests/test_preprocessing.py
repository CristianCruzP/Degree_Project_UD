# -*- coding: utf-8 -*-
"""Pruebas de la preparación de datos.

Casi todas verifican lo mismo desde ángulos distintos: **que el modelo no pueda ver
el futuro**. Es el error más fácil de cometer y el más difícil de detectar a ojo.

    pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg
from src import feature_engineering as fe
from src import preprocessing as pp


@pytest.fixture(scope='module')
def gold():
    if not (cfg.GOLD / 'clima_sequia_mensual.csv').exists():
        fe.construir(verbose=False)
    return pp.cargar_gold()


@pytest.fixture(scope='module')
def preparado(gold):
    tabla = pp.tabla_modelo(gold)
    X, y_cont, y_bin, fechas = pp.construir_secuencias(tabla)
    return {'tabla': tabla, 'X': X, 'y_continuo': y_cont, 'y_binario': y_bin, 'fechas': fechas,
            'pliegues': pp.pliegues_expansivos(len(X))}


def test_el_objetivo_corresponde_al_mes_siguiente(gold):
    """objetivo_spi3 del mes t debe ser el spi3 del mes t+1."""
    esperado = gold['spi3'].shift(-1)
    comparables = gold['objetivo_spi3'].notna() & esperado.notna()
    assert np.allclose(gold.loc[comparables, 'objetivo_spi3'], esperado[comparables])


def test_el_oni_no_incluye_el_mes_que_se_pronostica(gold):
    """El ONI del mes t debe ser el trimestre que termina en t (centrado en t-1).

    El ONI centrado en t incluye el mes t+1, que es justo el que se quiere pronosticar.
    """
    oni = pd.read_csv(cfg.SILVER / 'oni_mensual.csv', parse_dates=['fecha']).set_index('fecha')['oni']
    esperado = oni.reindex(gold['fecha'] - pd.offsets.MonthBegin(1)).values
    comparables = gold['oni'].notna().values & ~np.isnan(esperado)
    assert comparables.sum() > 300
    assert np.allclose(gold['oni'].values[comparables], esperado[comparables])


def test_la_etiqueta_binaria_usa_el_umbral(gold):
    con_dato = gold['objetivo_spi3'].notna()
    esperado = (gold.loc[con_dato, 'objetivo_spi3'] <= cfg.UMBRAL_SEQUIA).astype(float)
    assert (gold.loc[con_dato, 'objetivo_sequia'] == esperado).all()


def test_las_secuencias_son_de_meses_consecutivos(preparado):
    """Una ventana con un vacío adentro no debe entrar al conjunto."""
    tabla = preparado['tabla'].set_index('fecha')
    for fecha in preparado['fechas'][:50]:
        esperadas = pd.date_range(end=fecha, periods=cfg.PASOS, freq='MS')
        assert all(f in tabla.index for f in esperadas), f'secuencia con vacío en {fecha}'


def test_la_ultima_fila_de_la_secuencia_es_el_mes_base(preparado, gold):
    """X[i, -1] debe ser el mes al que corresponde la fecha i."""
    indice = gold.set_index('fecha')
    for k in (0, 10, len(preparado['fechas']) - 1):
        fecha = preparado['fechas'][k]
        for j, variable in enumerate(cfg.VARIABLES_MODELO):
            assert np.isclose(preparado['X'][k, -1, j], indice.loc[fecha, variable])


def test_los_pliegues_avanzan_y_no_se_traslapan(preparado):
    bloques = preparado['pliegues']
    assert len(bloques) == cfg.PLIEGUES
    for (a1, b1), (a2, b2) in zip(bloques, bloques[1:]):
        assert b1 == a2, 'los bloques de evaluación deben ser contiguos'
        assert a1 < b1 <= a2 < b2
    assert bloques[0][0] >= int(len(preparado['X']) * cfg.INICIO_EVALUACION) - 1
    assert bloques[-1][1] == len(preparado['X'])


def test_el_escalado_solo_usa_el_pasado(preparado):
    """La media y la desviación deben salir del tramo de entrenamiento, no de todo."""
    X = preparado['X']
    corte = preparado['pliegues'][0][0]
    escalado, media, desviacion = pp.escalar(X, corte)
    entrenamiento = escalado[:corte].reshape(-1, X.shape[2])
    assert np.allclose(entrenamiento.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(entrenamiento.std(axis=0), 1, atol=1e-8)
    # y con todo el conjunto el resultado sería distinto: si fueran iguales, habría fuga
    _, media_total, _ = pp.escalar(X, len(X))
    assert not np.allclose(media, media_total), 'el escalado parece estar usando todo el conjunto'


def test_el_indice_calibrado_solo_con_el_pasado_es_distinto(gold):
    """Calibrar el SPI con toda la serie cambia los valores del tramo de evaluación."""
    eje = cfg.eje_mensual()
    lluvia = gold['precipitacion_mm'].values
    completo = fe.spi(lluvia, eje, 3)
    hasta = int(len(eje) * 0.6)
    solo_pasado = fe.spi(lluvia, eje, 3, indices_ajuste=set(range(hasta)))
    comparables = ~np.isnan(completo) & ~np.isnan(solo_pasado)
    evaluacion = comparables.copy()
    evaluacion[:hasta] = False
    assert evaluacion.sum() > 0
    assert not np.allclose(completo[evaluacion], solo_pasado[evaluacion]), \
        'calibrar con todo o solo con el pasado debería dar resultados distintos'


def test_no_hay_valores_faltantes_en_el_conjunto_final(preparado):
    assert not np.isnan(preparado['X']).any()
    assert not np.isnan(preparado['y_continuo']).any()


def test_hay_eventos_suficientes_para_evaluar(preparado):
    inicio = preparado['pliegues'][0][0]
    evaluados = preparado['y_binario'][inicio:]
    assert evaluados.sum() >= 20, f'solo {int(evaluados.sum())} sequías para evaluar'
