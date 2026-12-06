# -*- coding: utf-8 -*-
"""Modelos y evaluación.

Incluye las dos líneas base, los modelos de referencia y dos formas de usar la LSTM:

- **LSTM directa** (primer intento): predice el SPI-3 del mes siguiente completo. Baja el
  error del índice, pero no mejora el aviso.
- **LSTM (lluvia mínima)** (modelo principal): predice solo la lluvia del mes siguiente,
  que es lo único que no se conoce, y la convierte en probabilidad de sequía con el
  cálculo de `rainfall_threshold.py`. Se compara con la climatología y el conteo de años,
  que usan el mismo cálculo sin red.

Todos se evalúan con el mismo procedimiento: ocho pliegues que avanzan en el tiempo y
ajustes hechos solo con el pasado. Los modelos que predicen el índice eligen su corte de
aviso con datos de entrenamiento; los que dan una probabilidad avisan desde el 40 %.

El criterio de aceptación del proyecto es superar a la persistencia en recall y F1,
con precision no inferior al 40 %.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd

from . import config as cfg
from .preprocessing import cargar_dataset, escalar

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
warnings.filterwarnings('ignore')


# ------------------------------------------------------------------ métricas
def metricas(prediccion, real, aviso=None, umbral=cfg.UMBRAL_SEQUIA):
    """RMSE y métricas de detección. `aviso` permite un corte distinto del umbral."""
    aviso = (prediccion <= umbral) if aviso is None else aviso
    seco = real <= umbral
    vp = int((aviso & seco).sum())
    fp = int((aviso & ~seco).sum())
    fn = int((~aviso & seco).sum())
    recall = vp / (vp + fn) if vp + fn else np.nan
    precision = vp / (vp + fp) if vp + fp else np.nan
    f1 = 2 * recall * precision / (recall + precision) if (vp and recall + precision) else 0.0
    return {'RMSE': round(float(np.sqrt(((real - prediccion) ** 2).mean())), 3),
            'recall_%': round(100 * recall, 1) if vp + fn else np.nan,
            'precision_%': round(100 * precision, 1) if vp + fp else np.nan,
            'F1': round(f1, 3), 'avisos': vp + fp, 'detectadas': f'{vp} de {vp + fn}'}


def f1_simple(aviso, seco):
    vp = int((aviso & seco).sum())
    if vp == 0:
        return 0.0
    fp = int((aviso & ~seco).sum())
    fn = int((~aviso & seco).sum())
    recall, precision = vp / (vp + fn), vp / (vp + fp)
    return 2 * recall * precision / (recall + precision)


def calibrar_corte(prediccion_cal, real_cal, umbral=cfg.UMBRAL_SEQUIA):
    """Elige el corte de aviso que mejor detecta en el tramo de calibración.

    Un modelo que minimiza el error se queda cerca del promedio y rara vez cruza el
    umbral, así que exigirle el −1 exacto lo deja mudo. El corte se elige con datos
    de entrenamiento, nunca con los de evaluación.
    """
    candidatos = np.quantile(prediccion_cal, np.linspace(0.05, 0.6, 60))
    seco = real_cal <= umbral
    puntajes = [f1_simple(prediccion_cal <= c, seco) for c in candidatos]
    return float(candidatos[int(np.argmax(puntajes))]) if max(puntajes) > 0 else umbral


# -------------------------------------------------------------------- modelos
def ajustar_lineal(X, y, columnas=None):
    from sklearn.linear_model import LinearRegression
    ultimo = X[:, -1, :] if columnas is None else X[:, -1, columnas]
    modelo = LinearRegression().fit(ultimo, y)
    return lambda Z: modelo.predict(Z[:, -1, :] if columnas is None else Z[:, -1, columnas])


def ajustar_bosque(X, y):
    from sklearn.ensemble import RandomForestRegressor
    aplanar = lambda Z: Z.reshape(len(Z), -1)
    modelo = RandomForestRegressor(n_estimators=400, min_samples_leaf=4,
                                   random_state=cfg.SEMILLA, n_jobs=-1).fit(aplanar(X), y)
    return lambda Z: modelo.predict(aplanar(Z))


def construir_lstm(pasos, n_variables, clasificacion=False, unidades=16):
    from tensorflow import keras
    modelo = keras.Sequential([
        keras.layers.Input((pasos, n_variables)),
        keras.layers.LSTM(unidades),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation='sigmoid' if clasificacion else None),
    ], name='lstm_sequias')
    modelo.compile(optimizer=keras.optimizers.Adam(0.01),
                   loss='binary_crossentropy' if clasificacion else 'mse')
    return modelo


def ajustar_lstm(X, y, semilla=cfg.SEMILLA, clasificacion=False, pesos=None, guardar_en=None):
    from tensorflow import keras
    keras.utils.set_random_seed(semilla)
    modelo = construir_lstm(X.shape[1], X.shape[2], clasificacion)
    parada = keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True,
                                           monitor='val_loss')
    modelo.fit(X, y, epochs=300, batch_size=16, verbose=0, validation_split=0.2,
               class_weight=pesos, callbacks=[parada], shuffle=False)
    if guardar_en is not None:
        modelo.save(guardar_en)
    return lambda Z: modelo.predict(Z, verbose=0).ravel()


# ------------------------------------------------------- evaluación por pliegues
def evaluar_por_pliegues(ajustar, datos, nombre='modelo', guardar_modelos=False):
    """Entrena y predice dentro de cada pliegue. Devuelve predicción, aviso y cortes."""
    X, y = datos['X'], datos['y_continuo']
    prediccion = np.full(len(y), np.nan)
    aviso = np.zeros(len(y), dtype=bool)
    cortes = []
    for k, (ini, fin) in enumerate(datos['pliegues'], start=1):
        # 1) el último tramo del entrenamiento sirve para elegir el corte de aviso
        corte_cal = ini - max(24, int(0.2 * ini))
        X_cal, _, _ = escalar(X, corte_cal)           # escalado con el tramo anterior al corte
        predictor_cal = ajustar(X_cal[:corte_cal], y[:corte_cal])
        cortes.append(calibrar_corte(predictor_cal(X_cal[corte_cal:ini]), y[corte_cal:ini]))

        # 2) el modelo definitivo usa todo el pasado disponible
        X_escalado, media, desviacion = escalar(X, ini)
        ruta = (cfg.MODELOS_ENTRENADOS / f'{nombre}_pliegue{k}.keras') if guardar_modelos else None
        predictor = ajustar(X_escalado[:ini], y[:ini]) if ruta is None else \
            ajustar(X_escalado[:ini], y[:ini], guardar_en=ruta)
        prediccion[ini:fin] = predictor(X_escalado[ini:fin])
        aviso[ini:fin] = prediccion[ini:fin] <= cortes[-1]
    return {'prediccion': prediccion, 'aviso': aviso, 'cortes': [round(c, 3) for c in cortes]}


def lineas_base(datos):
    """Persistencia y línea base compositiva, calculadas sobre los mismos pliegues."""
    X, y = datos['X'], datos['y_continuo']
    variables = datos['variables']
    i_spi3 = variables.index('spi3')
    compositivas = [variables.index(v) for v in ('spi3', 'spi1', 'spi1_anterior')]

    persistencia = np.full(len(y), np.nan)
    compositiva = np.full(len(y), np.nan)
    for ini, fin in datos['pliegues']:
        persistencia[ini:fin] = X[ini:fin, -1, i_spi3]
        A = np.column_stack([np.ones(ini)] + [X[:ini, -1, j] for j in compositivas])
        B = np.column_stack([np.ones(fin - ini)] + [X[ini:fin, -1, j] for j in compositivas])
        beta = np.linalg.lstsq(A, y[:ini], rcond=None)[0]
        compositiva[ini:fin] = B @ beta
    return {'Persistencia': {'prediccion': persistencia, 'aviso': persistencia <= cfg.UMBRAL_SEQUIA},
            'Compositiva': {'prediccion': compositiva, 'aviso': compositiva <= cfg.UMBRAL_SEQUIA}}


def fila_de_resultados(nombre, r, real):
    """Métricas de un modelo. `r` trae 'prediccion' (índice) o 'probabilidad', y 'aviso'."""
    from sklearn.metrics import roc_auc_score
    seco = real <= cfg.UMBRAL_SEQUIA
    if 'probabilidad' in r:
        m = metricas(real, real, r['aviso'])
        m['RMSE'] = np.nan
        m['AUC'] = round(float(roc_auc_score(seco, r['probabilidad'])), 3)
        m['Brier'] = round(float(((r['probabilidad'] - seco) ** 2).mean()), 4)
    else:
        m = metricas(r['prediccion'], real, r['aviso'])
        m['AUC'] = round(float(roc_auc_score(seco, -r['prediccion'])), 3)
        m['Brier'] = np.nan
    orden = ['RMSE', 'recall_%', 'precision_%', 'F1', 'AUC', 'Brier', 'avisos', 'detectadas']
    return dict(modelo=nombre, **{k: m[k] for k in orden})


def tabla_de_resultados(resultados, y, mascara):
    """Tabla comparativa sobre los meses de `mascara`, con el criterio del proyecto."""
    campos = ('prediccion', 'probabilidad', 'aviso')
    tabla = pd.DataFrame([fila_de_resultados(n, {k: v[mascara] for k, v in r.items() if k in campos},
                                             y[mascara])
                          for n, r in resultados.items()])
    base = tabla[tabla['modelo'] == 'Persistencia'].iloc[0]
    tabla['supera_persistencia'] = ((tabla['recall_%'] > base['recall_%']) &
                                    (tabla['F1'] > base['F1']) &
                                    (tabla['precision_%'] >= cfg.PRECISION_MINIMA))
    return tabla


def entrenar_todos(datos=None, semillas=cfg.SEMILLAS_CONJUNTO, verbose=True):
    """Corre las líneas base, los modelos de referencia y los dos conjuntos de redes."""
    datos = datos or cargar_dataset()
    y = datos['y_continuo']
    evaluado = slice(int(datos['pliegues'][0][0]), len(y))
    gold = pd.read_csv(cfg.GOLD / 'clima_sequia_mensual.csv', parse_dates=['fecha'])

    resultados = lineas_base(datos)
    for nombre, ajustar in [('Regresión con todas las variables', ajustar_lineal),
                            ('Bosque aleatorio', ajustar_bosque)]:
        resultados[nombre] = evaluar_por_pliegues(ajustar, datos, nombre)
        if verbose:
            print(f'{nombre}: listo')

    # --- LSTM directa (primer intento): una corrida por semilla y el promedio de todas
    def ajustador_lstm(semilla):
        def ajustar(X_, y_, guardar_en=None):
            return ajustar_lstm(X_, y_, semilla=semilla, guardar_en=guardar_en)
        return ajustar

    predicciones, cortes_semilla, filas = [], [], []
    for s in semillas:
        r = evaluar_por_pliegues(ajustador_lstm(s), datos,
                                 nombre=f'lstm_semilla{s}', guardar_modelos=True)
        predicciones.append(r['prediccion'])
        cortes_semilla.append(r['cortes'])
        filas.append(dict(entrenamiento=f'semilla {s}',
                          **metricas(r['prediccion'][evaluado], y[evaluado], r['aviso'][evaluado])))
        if verbose:
            print(f'LSTM semilla {s}: listo · cortes {r["cortes"]}')
    promedio = np.nanmean(np.vstack(predicciones), axis=0)
    cortes_promedio = np.mean(np.array(cortes_semilla), axis=0)
    aviso_promedio = np.zeros(len(y), dtype=bool)
    for (ini, fin), c in zip(datos['pliegues'], cortes_promedio):
        aviso_promedio[ini:fin] = promedio[ini:fin] <= c
    resultados['LSTM directa (promedio de redes)'] = {'prediccion': promedio, 'aviso': aviso_promedio}
    filas.append(dict(entrenamiento=f'PROMEDIO de {len(semillas)} redes',
                      **metricas(promedio[evaluado], y[evaluado], aviso_promedio[evaluado])))
    estabilidad_directa = pd.DataFrame(filas)

    # --- LSTM dentro del cálculo de lluvia mínima (modelo principal), con sus referencias
    from .rainfall_threshold import evaluar as evaluar_lluvia_minima
    lm = evaluar_lluvia_minima(datos, gold, semillas, verbose=verbose)
    for nombre, p in lm['probabilidades'].items():
        resultados[nombre] = {'probabilidad': p, 'aviso': p >= cfg.UMBRAL_PROBABILIDAD}

    def fila_red(etiqueta, p):
        r = {'probabilidad': p[evaluado], 'aviso': p[evaluado] >= cfg.UMBRAL_PROBABILIDAD}
        f = fila_de_resultados('', r, y[evaluado])
        f.pop('modelo')
        f.pop('RMSE')
        return dict(entrenamiento=etiqueta, **f)

    estabilidad = pd.DataFrame(
        [fila_red(f'semilla {s}', p) for s, p in lm['por_semilla'].items()] +
        [fila_red(f'PROMEDIO de {len(semillas)} redes', lm['probabilidades']['LSTM (lluvia mínima)'])])

    mascara = np.zeros(len(y), dtype=bool)
    mascara[evaluado] = True
    mes_objetivo = (pd.to_datetime(datos['fechas']) + pd.offsets.MonthBegin(1)).month
    tabla = tabla_de_resultados(resultados, y, mascara)
    tabla_seca = tabla_de_resultados(resultados, y, mascara & np.isin(mes_objetivo, cfg.MESES_SECA))

    tabla.to_csv(cfg.REPORTES / 'resultados_modelos.csv', index=False)
    tabla_seca.to_csv(cfg.REPORTES / 'resultados_temporada_seca.csv', index=False)
    estabilidad.to_csv(cfg.REPORTES / 'estabilidad_lstm.csv', index=False)
    estabilidad_directa.to_csv(cfg.REPORTES / 'estabilidad_lstm_directa.csv', index=False)
    np.savez_compressed(cfg.REPORTES / 'predicciones.npz',
                        **{n.replace(' ', '_'): r.get('prediccion', r.get('probabilidad'))
                           for n, r in resultados.items()},
                        y_continuo=y, fechas=datos['fechas'].values.astype('datetime64[D]'))
    with open(cfg.MODELOS_ENTRENADOS / 'cortes_de_aviso.json', 'w', encoding='utf-8') as f:
        json.dump({'semillas': list(semillas),
                   'cortes_por_semilla': cortes_semilla,
                   'cortes_promedio': [round(float(c), 3) for c in cortes_promedio]},
                  f, ensure_ascii=False, indent=1)
    return {'resultados': resultados, 'tabla': tabla, 'tabla_seca': tabla_seca,
            'estabilidad': estabilidad, 'estabilidad_directa': estabilidad_directa,
            'evaluado': evaluado, 'datos': datos}


def resumen_criterio(tabla):
    """Texto corto: quién cumple el criterio de aceptación y quién no."""
    base = tabla[tabla['modelo'] == 'Persistencia'].iloc[0]
    lineas = [f"Criterio: superar a la persistencia (recall {base['recall_%']} %, F1 {base['F1']}) "
              f"con precision de al menos {cfg.PRECISION_MINIMA} %"]
    for _, r in tabla.iterrows():
        if r['modelo'] == 'Persistencia':
            continue
        lineas.append(f"  {r['modelo']:36s} recall {r['recall_%']:5.1f} %  F1 {r['F1']:.3f}  "
                      f"precision {r['precision_%']:5.1f} %  ->  "
                      f"{'CUMPLE' if r['supera_persistencia'] else 'no cumple'}")
    return '\n'.join(lineas)


if __name__ == '__main__':
    salida = entrenar_todos()
    print()
    print(salida['tabla'].to_string(index=False))
    print()
    print(resumen_criterio(salida['tabla']))
    print()
    print('Temporada seca:')
    print(resumen_criterio(salida['tabla_seca']))
