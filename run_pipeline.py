# -*- coding: utf-8 -*-
"""Corre el proyecto completo, de los datos crudos a los resultados del modelo.

    python run_pipeline.py                  # todo
    python run_pipeline.py --hasta datos    # solo bronze → silver → gold
    python run_pipeline.py --sin-modelo     # todo menos entrenar la red

Cada etapa deja sus salidas en data/, models/ y reports/, así que se puede repetir
cualquiera por separado sin rehacer las anteriores.
"""
import argparse
import sys
import time

import pandas as pd

from src import config as cfg

ETAPAS = ('datos', 'calidad', 'ventana', 'variables', 'seleccion', 'preparacion', 'modelo')


def titulo(texto):
    print()
    print('=' * 78)
    print(texto)
    print('=' * 78)


def main(hasta='modelo', sin_modelo=False, figuras=True):
    inicio = time.time()
    orden = list(ETAPAS[:ETAPAS.index(hasta) + 1])
    if sin_modelo and 'modelo' in orden:
        orden.remove('modelo')

    if 'datos' in orden:
        titulo('1/6 · Bronze a silver: unir, depurar y homologar')
        from src import build_manifest, data_ingestion
        build_manifest.construir(verbose=False)
        data_ingestion.ejecutar()

    if 'calidad' in orden:
        titulo('2/6 · Control de calidad de la capa silver')
        from src import data_quality
        data_quality.revisar()

    if 'ventana' in orden:
        titulo('3/6 · Ventana de trabajo: ¿por qué los últimos 30 años?')
        from src import window_analysis
        resultado = window_analysis.comparar_tramos()
        if figuras:
            from src import visualization as viz
            viz.comparacion_tramos(resultado, nombre='02_ventana_de_trabajo')

    if 'variables' in orden:
        titulo('4/6 · Silver a gold: índices, balance hídrico y variable objetivo')
        from src import feature_engineering
        gold = feature_engineering.construir()
        if figuras:
            from src import visualization as viz
            viz.balance_hidrico(gold, nombre='02_balance_hidrico')
            viz.serie_spi(gold, nombre='02_serie_spi3')

    if 'seleccion' in orden:
        titulo('5/6 · Selección de características')
        from src import feature_selection
        seleccion = feature_selection.ejecutar()
        if figuras:
            from src import visualization as viz
            viz.senal_vs_futuro(seleccion['medidas'], seleccion['decisiones'],
                                nombre='03_senal_vs_futuro')

    if 'preparacion' in orden:
        titulo('6/6 · Preparación del conjunto para el modelo')
        from src import preprocessing
        preparado = preprocessing.ejecutar()
        if figuras:
            from src import visualization as viz
            viz.pliegues_en_el_tiempo(preparado['resumen_pliegues'], preparado['fechas'],
                                      preparado['y_binario'], preparado['pliegues'],
                                      nombre='03_pliegues')

    if 'modelo' in orden:
        titulo('Entrenamiento y evaluación (puede tardar varios minutos)')
        from src import lstm_model
        salida = lstm_model.entrenar_todos()
        print()
        print(salida['tabla'].to_string(index=False))
        print()
        print(salida['estabilidad'].to_string(index=False))
        print()
        print(lstm_model.resumen_criterio(salida['tabla']))
        print()
        print('Temporada seca (junio a septiembre):')
        print(lstm_model.resumen_criterio(salida['tabla_seca']))
        if figuras:
            from src import visualization as viz
            datos = salida['datos']
            viz.comparacion_modelos(salida['tabla'], nombre='05_comparacion_modelos')
            base = salida['tabla'][salida['tabla']['modelo'] == 'Persistencia'].iloc[0]
            viz.estabilidad_semillas(salida['estabilidad'], base['recall_%'], base['F1'],
                                     nombre='05_estabilidad_semillas')
            ev = salida['evaluado']
            principal = 'LSTM (lluvia mínima)'
            viz.probabilidad_mes_a_mes(datos['fechas'][ev] + pd.offsets.MonthBegin(1),
                                       salida['resultados'][principal]['probabilidad'][ev],
                                       datos['y_continuo'][ev],
                                       f'{principal}: probabilidad emitida un mes antes',
                                       nombre='05_probabilidad_mes_a_mes')

    from src import build_report
    build_report.construir()

    titulo(f'Listo en {time.time() - inicio:.0f} segundos')
    print(f'  datos      : {cfg.DATA.relative_to(cfg.RAIZ)}')
    print(f'  modelos    : {cfg.MODELOS.relative_to(cfg.RAIZ)}')
    print(f'  reportes   : {cfg.REPORTES.relative_to(cfg.RAIZ)}')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hasta', choices=ETAPAS, default='modelo',
                        help='última etapa que se corre')
    parser.add_argument('--sin-modelo', action='store_true',
                        help='no entrena la red (útil para revisar solo los datos)')
    parser.add_argument('--sin-figuras', action='store_true', help='no genera las figuras')
    args = parser.parse_args()
    sys.exit(main(hasta=args.hasta, sin_modelo=args.sin_modelo, figuras=not args.sin_figuras))
