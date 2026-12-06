# -*- coding: utf-8 -*-
"""La LSTM dentro del cálculo de lluvia mínima: el modelo principal del proyecto.

La idea sale del hallazgo central de la fase 03. El SPI-3 del mes siguiente suma la lluvia
del mes anterior, la del actual y la del que viene: **dos de los tres meses ya se conocen**.
En vez de pedirle a la red que adivine el índice completo, se le pide solo lo que falta.

Para pronosticar el mes t+1 al cierre del mes t:

1. **Total para sequía (T*)**: la lluvia de tres meses por debajo de la cual el SPI-3 del
   mes t+1 queda en −1 o menos. Sale del mismo ajuste que define el índice.
2. **Lluvia mínima (r*)**: lo que tendría que llover en t+1 para no quedar en sequía,
   r* = T* − lluvia(t) − lluvia(t−1).
3. **Probabilidad**: la probabilidad de que en t+1 llueva menos que r*. Se calcula de tres
   formas, que se comparan en la evaluación:
     - *climatología*: con la distribución normal de ese mes (la red "sin aprender nada");
     - *conteo de años*: la fracción de años en que ese mes llovió menos que r*;
     - *LSTM*: la red estima el SPI-1 del mes siguiente (un valor esperado y su
       incertidumbre) a partir de los seis meses previos, y con eso la probabilidad.

Todo lo que se ajusta (el índice, T*, la escala de la lluvia) se estima con los datos
disponibles al inicio de cada pliegue, así que la evaluación no mira el futuro.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm

from . import config as cfg
from .preprocessing import escalar

META = float(norm.cdf(cfg.UMBRAL_SEQUIA))        # percentil que corresponde a SPI = −1


# --------------------------------------------------------------- ajustes del índice
def ajustar_mixta(valores):
    """Gamma con probabilidad de ceros, como el SPI (McKee et al., 1993)."""
    valores = np.asarray(valores, dtype=float)
    valores = valores[~np.isnan(valores)]
    positivos = valores[valores > 0]
    forma, _, escala = gamma.fit(positivos, floc=0)
    return {'prob_cero': float(1 - len(positivos) / len(valores)), 'forma': float(forma),
            'escala': float(escala)}


def cdf_mixta(x, ajuste):
    if x <= 0:
        return ajuste['prob_cero']
    return ajuste['prob_cero'] + (1 - ajuste['prob_cero']) * gamma.cdf(x, ajuste['forma'], scale=ajuste['escala'])


def ajustes_hasta(gold, hasta=None, meses=range(1, 13)):
    """Ajuste por mes calendario de la lluvia de un mes y de tres meses, con datos hasta `hasta`."""
    lluvia = gold['precipitacion_mm']
    trimestral = lluvia.rolling(3).sum()                       # NaN si falta algún mes
    mes = gold['fecha'].dt.month
    dentro = gold['fecha'] <= hasta if hasta is not None else pd.Series(True, index=gold.index)
    return {'hasta': None if hasta is None else pd.Timestamp(hasta).strftime('%Y-%m'),
            'mensual': {m: ajustar_mixta(lluvia[dentro & (mes == m)]) for m in meses},
            'trimestral': {m: ajustar_mixta(trimestral[dentro & (mes == m)]) for m in meses}}


def total_para_sequia(ajuste_trimestral):
    """T*: el total de tres meses cuyo percentil es el de un SPI de −1."""
    a = ajuste_trimestral
    if a['prob_cero'] >= META:
        return 0.0
    return float(gamma.ppf((META - a['prob_cero']) / (1 - a['prob_cero']), a['forma'], scale=a['escala']))


def lluvia_a_spi1(lluvia, ajuste_mensual):
    return float(norm.ppf(np.clip(cdf_mixta(lluvia, ajuste_mensual), 1e-6, 1 - 1e-6)))


def lluvia_minima(gold, i, ajustes):
    """r*: lluvia que haría falta en el mes i+1 para no terminar en sequía (NaN si faltan datos)."""
    lluvia = gold['precipitacion_mm']
    if i < 1:
        return np.nan
    conocida = lluvia.iloc[i] + lluvia.iloc[i - 1]
    mes_obj = (gold['fecha'].iloc[i] + pd.offsets.MonthBegin(1)).month
    return total_para_sequia(ajustes['trimestral'][mes_obj]) - conocida


def umbral_spi1(gold, i, ajustes):
    """z*: la lluvia mínima llevada a la escala del SPI-1 del mes siguiente."""
    r = lluvia_minima(gold, i, ajustes)
    if np.isnan(r):
        return np.nan
    if r <= 0:
        return -np.inf                                          # no puede haber sequía
    mes_obj = (gold['fecha'].iloc[i] + pd.offsets.MonthBegin(1)).month
    return lluvia_a_spi1(r, ajustes['mensual'][mes_obj])


# --------------------------------------------------------------- conteo de años
def probabilidad_conteo(gold, i, solo_pasado=False):
    """Fracción de años en que el mes i+1 llovió menos que la lluvia mínima.

    Con `solo_pasado=True` se usan solo los datos anteriores al mes pronosticado, tanto
    para el ajuste como para contar (así se valida sin mirar el futuro).
    """
    base = gold['fecha'].iloc[i]
    fecha_obj = base + pd.offsets.MonthBegin(1)
    ajustes = ajustes_hasta(gold, base if solo_pasado else None, meses=[fecha_obj.month])
    minima = lluvia_minima(gold, i, ajustes)
    if np.isnan(minima):
        return None
    historia = gold[(gold['fecha'].dt.month == fecha_obj.month) & gold['precipitacion_mm'].notna()]
    if solo_pasado:
        historia = historia[historia['fecha'] < fecha_obj]
    if len(historia) < 5:
        return None
    por_debajo = int((historia['precipitacion_mm'] <= minima).sum())
    return {'probabilidad': round(por_debajo / len(historia), 3),
            'lluvia_minima_mm': round(max(minima, 0.0)), 'anios': len(historia),
            'veces_por_debajo': por_debajo}


# --------------------------------------------------------------- la red
def perdida_gaussiana(y_real, salida):
    """Error de una predicción con media y desviación (log-verosimilitud normal negativa)."""
    import tensorflow as tf
    media, log_desv = salida[:, 0], salida[:, 1]
    return tf.reduce_mean(log_desv + 0.5 * tf.square((y_real[:, 0] - media) / tf.exp(log_desv)))


def construir_lstm_lluvia(pasos, n_variables, unidades=16):
    """Igual de pequeña que la red directa, pero con dos salidas: media y log-desviación."""
    from tensorflow import keras
    modelo = keras.Sequential([
        keras.layers.Input((pasos, n_variables)),
        keras.layers.LSTM(unidades),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(2),
    ], name='lstm_lluvia_minima')
    modelo.compile(optimizer=keras.optimizers.Adam(0.01), loss=perdida_gaussiana)
    return modelo


def ajustar_lstm_lluvia(X, y, semilla=cfg.SEMILLA, guardar_en=None):
    from tensorflow import keras
    keras.utils.set_random_seed(semilla)
    modelo = construir_lstm_lluvia(X.shape[1], X.shape[2])
    parada = keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True, monitor='val_loss')
    modelo.fit(X, y[:, None], epochs=300, batch_size=16, verbose=0, validation_split=0.2,
               callbacks=[parada], shuffle=False)
    if guardar_en is not None:
        modelo.save(guardar_en)
    return lambda Z: modelo.predict(Z, verbose=0)


def probabilidad_desde_salida(salida, z_umbral):
    """P(SPI-1 del mes siguiente <= z*) con la media y la desviación que estima la red."""
    return norm.cdf((z_umbral - salida[:, 0]) / np.exp(salida[:, 1]))


# --------------------------------------------------------------- evaluación
def evaluar(datos, gold, semillas=cfg.SEMILLAS_CONJUNTO, guardar=True, verbose=True):
    """Probabilidades de sequía por pliegue para la climatología, el conteo y la LSTM."""
    fechas = pd.to_datetime(datos['fechas'])
    posicion = {f: i for i, f in enumerate(gold['fecha'])}
    filas_gold = np.array([posicion[f] for f in fechas])
    X, n = datos['X'], len(fechas)
    lluvia = gold['precipitacion_mm'].to_numpy()

    prob = {'Climatología (lluvia mínima)': np.full(n, np.nan),
            'Conteo de años (lluvia mínima)': np.full(n, np.nan),
            'LSTM (lluvia mínima)': np.full(n, np.nan)}
    por_semilla = {s: np.full(n, np.nan) for s in semillas}
    ajustes_guardados = {}
    for k, (ini, fin) in enumerate(datos['pliegues'], start=1):
        ajustes = ajustes_hasta(gold, fechas[ini])            # lo que se sabe al emitir el primer pronóstico
        ajustes_guardados[f'pliegue_{k}'] = ajustes
        # etiqueta de entrenamiento: SPI-1 del mes siguiente en la escala del pliegue
        y1 = np.array([lluvia_a_spi1(lluvia[i + 1], ajustes['mensual'][int(gold['fecha'].iloc[i + 1].month)])
                       for i in filas_gold[:ini]])
        z = np.array([umbral_spi1(gold, i, ajustes) for i in filas_gold[ini:fin]])
        prob['Climatología (lluvia mínima)'][ini:fin] = norm.cdf(z)
        prob['Conteo de años (lluvia mínima)'][ini:fin] = [
            probabilidad_conteo(gold, i, solo_pasado=True)['probabilidad'] for i in filas_gold[ini:fin]]

        Xe, _, _ = escalar(X, ini)
        redes = []
        for s in semillas:
            ruta = cfg.MODELOS_ENTRENADOS / f'lstm_lluvia_semilla{s}_pliegue{k}.keras' if guardar else None
            predictor = ajustar_lstm_lluvia(Xe[:ini], y1, semilla=s, guardar_en=ruta)
            p = probabilidad_desde_salida(predictor(Xe[ini:fin]), z)
            por_semilla[s][ini:fin] = p
            redes.append(p)
        prob['LSTM (lluvia mínima)'][ini:fin] = np.mean(redes, axis=0)
        if verbose:
            print(f'  lluvia mínima · pliegue {k} listo', flush=True)

    if guardar:
        with open(cfg.PREPROCESADORES / 'ajustes_lluvia_minima.json', 'w', encoding='utf-8') as f:
            json.dump({'semillas': list(semillas), 'umbral_aviso': cfg.UMBRAL_PROBABILIDAD,
                       'pliegues': {k: {'hasta': a['hasta'],
                                        'mensual': {str(m): v for m, v in a['mensual'].items()},
                                        'trimestral': {str(m): v for m, v in a['trimestral'].items()}}
                                    for k, a in ajustes_guardados.items()}},
                      f, ensure_ascii=False, indent=1)
    return {'probabilidades': prob, 'por_semilla': por_semilla}


def cargar_ajustes(pliegue):
    with open(cfg.PREPROCESADORES / 'ajustes_lluvia_minima.json', encoding='utf-8') as f:
        a = json.load(f)['pliegues'][f'pliegue_{pliegue}']
    return {'hasta': a['hasta'], 'mensual': {int(m): v for m, v in a['mensual'].items()},
            'trimestral': {int(m): v for m, v in a['trimestral'].items()}}


def explicar(gold, i, ajustes=None):
    """Los pasos del cálculo para un mes, en una tabla corta (para los cuadernos)."""
    ajustes = ajustes or ajustes_hasta(gold)
    base = gold['fecha'].iloc[i]
    objetivo = base + pd.offsets.MonthBegin(1)
    lluvia = gold['precipitacion_mm']
    t_star = total_para_sequia(ajustes['trimestral'][objetivo.month])
    conteo = probabilidad_conteo(gold, i)
    return pd.Series({
        'mes que se pronostica': objetivo.strftime('%Y-%m'),
        f'lluvia de {(base - pd.offsets.MonthBegin(1)).strftime("%Y-%m")} (mm)': lluvia.iloc[i - 1],
        f'lluvia de {base.strftime("%Y-%m")} (mm)': lluvia.iloc[i],
        'total de 3 meses para quedar en sequía (mm)': round(t_star, 1),
        'lluvia mínima para evitarla (mm)': round(t_star - lluvia.iloc[i] - lluvia.iloc[i - 1], 1),
        'años con menos que eso': f"{conteo['veces_por_debajo']} de {conteo['anios']}" if conteo else 'sin dato',
        'probabilidad por conteo': conteo['probabilidad'] if conteo else np.nan,
        'probabilidad climatológica': round(float(norm.cdf(umbral_spi1(gold, i, ajustes))), 3),
    })
