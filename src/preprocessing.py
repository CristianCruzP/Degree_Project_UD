# -*- coding: utf-8 -*-
"""De la tabla gold al conjunto que entra al modelo.

Tres decisiones viven aquí, y las tres son para no mirar el futuro:

1. **Secuencias:** la LSTM recibe ventanas de meses consecutivos. Una ventana solo
   se usa si todos sus meses existen y son seguidos.
2. **Pliegues que avanzan:** se entrena con el pasado y se evalúa con el tramo
   siguiente, ocho veces. Un único bloque final dejaría muy pocas sequías.
3. **Escalado dentro de cada pliegue:** el promedio y la desviación salen solo del
   tramo de entrenamiento.

Salidas: data/gold/dataset_lstm_mensual.csv, dataset_metadata.json,
train_validation_test_dates.csv y models/preprocessors/escaladores.json
"""
import json

import numpy as np
import pandas as pd

from . import config as cfg


def cargar_gold():
    return pd.read_csv(cfg.GOLD / 'clima_sequia_mensual.csv', parse_dates=['fecha'])


def tabla_modelo(gold=None, variables=None):
    """Filas con todas las variables de entrada y el objetivo disponibles."""
    gold = cargar_gold() if gold is None else gold
    variables = variables or cfg.VARIABLES_MODELO
    columnas = ['fecha', 'anio', 'mes'] + list(variables) + ['objetivo_spi3', 'objetivo_sequia']
    return gold[columnas].dropna(subset=list(variables) + ['objetivo_spi3']).reset_index(drop=True)


def construir_secuencias(tabla, pasos=cfg.PASOS, variables=None):
    """Convierte la tabla mensual en bloques de `pasos` meses consecutivos."""
    variables = variables or cfg.VARIABLES_MODELO
    X, y_cont, y_bin, fechas = [], [], [], []
    for i in range(pasos - 1, len(tabla)):
        bloque = tabla.iloc[i - pasos + 1:i + 1]
        meses = bloque['fecha'].dt.year * 12 + bloque['fecha'].dt.month
        if meses.iloc[-1] - meses.iloc[0] != pasos - 1:      # hay un vacío dentro de la ventana
            continue
        X.append(bloque[list(variables)].values)
        y_cont.append(tabla['objetivo_spi3'].iloc[i])
        y_bin.append(tabla['objetivo_sequia'].iloc[i])
        fechas.append(tabla['fecha'].iloc[i])
    return (np.array(X, dtype=float), np.array(y_cont, dtype=float),
            np.array(y_bin, dtype=float), pd.to_datetime(fechas))


def comparar_longitudes(tabla, opciones=(1, 3, 6, 9, 12)):
    """Cuánto cuesta alargar la ventana de entrada, en ejemplos y en eventos."""
    filas = []
    for pasos in opciones:
        _, _, yb, f = construir_secuencias(tabla, pasos)
        filas.append({'meses_de_historia': pasos, 'ejemplos': len(yb),
                      'meses_en_sequia': int(yb.sum()),
                      'ultimo_ejemplo': f.max().strftime('%Y-%m')})
    return pd.DataFrame(filas)


def pliegues_expansivos(n, pliegues=cfg.PLIEGUES, inicio=cfg.INICIO_EVALUACION):
    """Bloques (ini, fin) de evaluación; todo lo anterior a `ini` es entrenamiento."""
    primero = int(n * inicio)
    paso = (n - primero) // pliegues
    bloques = []
    for k in range(pliegues):
        a = primero + k * paso
        b = a + paso if k < pliegues - 1 else n
        bloques.append((a, b))
    return bloques


def escalar(X, hasta):
    """Estandariza con la media y la desviación de los primeros `hasta` ejemplos."""
    plano = X[:hasta].reshape(-1, X.shape[2])
    media, desviacion = plano.mean(axis=0), plano.std(axis=0)
    desviacion[desviacion == 0] = 1.0
    return (X - media) / desviacion, media, desviacion


def resumen_pliegues(bloques, fechas, y_bin):
    filas = []
    for k, (a, b) in enumerate(bloques, start=1):
        filas.append({'pliegue': k,
                      'entrena_hasta': fechas[a - 1].strftime('%Y-%m'),
                      'evalua_desde': fechas[a].strftime('%Y-%m'),
                      'evalua_hasta': fechas[b - 1].strftime('%Y-%m'),
                      'meses_entrenamiento': int(a),
                      'meses_evaluados': int(b - a),
                      'sequias_evaluadas': int(y_bin[a:b].sum())})
    return pd.DataFrame(filas)


def ejecutar(pasos=cfg.PASOS, verbose=True):
    gold = cargar_gold()
    tabla = tabla_modelo(gold)
    X, y_cont, y_bin, fechas = construir_secuencias(tabla, pasos)
    bloques = pliegues_expansivos(len(X))
    pliegues = resumen_pliegues(bloques, fechas, y_bin)

    # --- conjunto plano, para poder abrirlo en cualquier herramienta
    plano = tabla.copy()
    plano['usado_en_secuencias'] = plano['fecha'].isin(fechas)
    plano.to_csv(cfg.GOLD / 'dataset_lstm_mensual.csv', index=False)
    pliegues.to_csv(cfg.GOLD / 'train_validation_test_dates.csv', index=False)

    # --- escaladores: uno por pliegue, ajustados solo con su tramo de entrenamiento
    escaladores = {}
    for k, (a, _) in enumerate(bloques, start=1):
        _, media, desviacion = escalar(X, a)
        escaladores[f'pliegue_{k}'] = {'ajustado_hasta': fechas[a - 1].strftime('%Y-%m'),
                                       'media': media.round(6).tolist(),
                                       'desviacion': desviacion.round(6).tolist()}
    with open(cfg.PREPROCESADORES / 'escaladores.json', 'w', encoding='utf-8') as f:
        json.dump({'variables': cfg.VARIABLES_MODELO, 'escaladores': escaladores}, f,
                  ensure_ascii=False, indent=1)

    # --- arreglos listos para entrenar
    np.savez_compressed(cfg.GOLD / 'dataset_lstm.npz', X=X, y_continuo=y_cont, y_binario=y_bin,
                        fechas=fechas.values.astype('datetime64[D]'),
                        variables=np.array(cfg.VARIABLES_MODELO),
                        pliegue_inicio=np.array([a for a, _ in bloques]),
                        pliegue_fin=np.array([b for _, b in bloques]))

    metadata = {
        'estacion': {'codigo': cfg.ESTACION, 'nombre': cfg.NOMBRE_ESTACION,
                     'municipio': cfg.MUNICIPIO, 'latitud': cfg.LATITUD},
        'ventana_de_trabajo': {'inicio': f'{cfg.VENTANA_INICIO[0]}-{cfg.VENTANA_INICIO[1]:02d}',
                               'fin': f'{cfg.VENTANA_FIN[0]}-{cfg.VENTANA_FIN[1]:02d}',
                               'razon': ('La relación entre El Niño y la sequía de mitad de año '
                                         'cambió de forma significativa (p = 0,025) entre los dos '
                                         'tramos de treinta años del registro')},
        'objetivo': {'definicion': f'SPI-{cfg.ESCALA_SPI} del mes siguiente <= {cfg.UMBRAL_SEQUIA}',
                     'horizonte': '1 mes', 'tipo': 'binario con probabilidad',
                     'meses_con_objetivo': int(len(y_bin)),
                     'meses_en_sequia': int(y_bin.sum()),
                     'proporcion_sequia': round(float(y_bin.mean()), 3)},
        'variables_de_entrada': cfg.VARIABLES_MODELO,
        'forma_del_tensor': {'ejemplos': int(X.shape[0]), 'pasos': int(X.shape[1]),
                             'variables': int(X.shape[2])},
        'evaluacion': {'esquema': 'validación cruzada expansiva',
                       'pliegues': cfg.PLIEGUES,
                       'primer_tramo_solo_entrenamiento': cfg.INICIO_EVALUACION,
                       'meses_evaluados': int(len(y_bin) - bloques[0][0]),
                       'sequias_evaluadas': int(y_bin[bloques[0][0]:].sum())},
        'escalado': 'media y desviación del tramo de entrenamiento de cada pliegue',
        'archivos': ['dataset_lstm_mensual.csv', 'dataset_lstm.npz',
                     'train_validation_test_dates.csv'],
    }
    with open(cfg.GOLD / 'dataset_metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=1)

    if verbose:
        print(f'Secuencias: {X.shape[0]} ejemplos de {X.shape[1]} meses × {X.shape[2]} variables')
        print(f'  {int(y_bin.sum())} en sequía ({100*y_bin.mean():.1f} %) · '
              f'periodo {fechas.min():%Y-%m} a {fechas.max():%Y-%m}')
        print(f'  evaluación: {metadata["evaluacion"]["meses_evaluados"]} meses con '
              f'{metadata["evaluacion"]["sequias_evaluadas"]} sequías en {cfg.PLIEGUES} pliegues')
    return {'X': X, 'y_continuo': y_cont, 'y_binario': y_bin, 'fechas': fechas,
            'pliegues': bloques, 'resumen_pliegues': pliegues, 'metadata': metadata}


def cargar_dataset():
    """Lee lo que dejó `ejecutar()`, para no recalcularlo en cada cuaderno."""
    d = np.load(cfg.GOLD / 'dataset_lstm.npz', allow_pickle=True)
    return {'X': d['X'], 'y_continuo': d['y_continuo'], 'y_binario': d['y_binario'],
            'fechas': pd.to_datetime(d['fechas']), 'variables': list(d['variables']),
            'pliegues': list(zip(d['pliegue_inicio'], d['pliegue_fin']))}


if __name__ == '__main__':
    ejecutar()
