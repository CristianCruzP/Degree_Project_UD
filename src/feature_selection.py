# -*- coding: utf-8 -*-
"""Selección de características: qué variables entran al modelo y por qué.

La decisión **no se escribe a mano, se calcula**. Cada candidata pasa por un embudo
de reglas con umbrales fijados de antemano:

  Paso 0  El SPI-3 del mes actual entra siempre: es la línea base de comparación.
  Paso 1  Disponibilidad: dato en al menos el 80 % de los pares (lo que admite el OE1).
  Paso 2  Redundancia: si dos variables tienen |r| >= 0,95, sale la de menor señal.
  Paso 3  Información nueva: correlación parcial con el objetivo, descontando el
          SPI-3 actual, significativa (p < 0,05).
  Paso 4  Anticipación: correlación significativa con el SPI-1 del mes siguiente, que
          es el único tramo del objetivo que todavía no ha ocurrido. Si la pasa, entra.
  Paso 5  Aporte fuera de muestra: reducción del RMSE de al menos 1 %.

Reglas complementarias:
  (a) si una interacción entra, entran sus componentes, porque no se puede estimar sin ellos;
  (b) si una variable exigida por el objetivo específico 1 no pasa, queda bajo prueba
      en lugar de descartarse, porque el OE1 pide medirla también en el modelo no lineal.
"""
import math
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as t_student

from . import config as cfg
from .preprocessing import cargar_gold, pliegues_expansivos

UMBRALES = {'cobertura': 80.0, 'redundancia': 0.95, 'p': 0.05, 'aporte': 1.0}
OE1 = ('dias_con_lluvia', 'dias_secos_consecutivos', 'intensidad_maxima')
LLUVIA_MENSUAL = ('spi1', 'spi1_anterior', 'precipitacion_mm', 'precipitacion_anterior')
INTERACCION = {'oni_x_seca': ('oni', 'temporada_seca')}
NUCLEO = ('spi3', 'spi1', 'spi1_anterior', 'oni', 'temporada_seca', 'oni_x_seca')

NOMBRES = {
    'spi3': 'SPI-3 del mes actual', 'spi1': 'SPI-1 del mes actual',
    'spi1_anterior': 'SPI-1 del mes anterior',
    'precipitacion_mm': 'Acumulado mensual (mm)',
    'precipitacion_anterior': 'Precipitación del mes anterior',
    'spi6': 'SPI-6 del mes actual', 'spi12': 'SPI-12 del mes actual',
    'dias_con_lluvia': 'Días con lluvia', 'dias_secos_consecutivos': 'Días secos consecutivos',
    'intensidad_maxima': 'Intensidad máxima diaria', 'intensidad_media': 'Intensidad media diaria',
    'fraccion_dias_secos': 'Fracción de días secos', 'oni': 'ONI (término plano)',
    'temporada_seca': 'Indicador de temporada seca', 'oni_x_seca': 'ONI × temporada seca',
    'mes_ciclico': 'Mes del año (codificación cíclica)',
    'tmax_media': 'Anomalía de temperatura máxima', 'tmin_media': 'Anomalía de temperatura mínima',
    'etp_mm': 'Evapotranspiración potencial',
}
FAMILIAS = {**{k: 'Precipitación' for k in ('spi3', 'spi1', 'spi1_anterior', 'precipitacion_mm',
                                            'precipitacion_anterior', 'spi6', 'spi12')},
            **{k: 'Intramensual' for k in ('dias_con_lluvia', 'dias_secos_consecutivos',
                                           'intensidad_maxima', 'intensidad_media',
                                           'fraccion_dias_secos')},
            **{k: 'Exógena' for k in ('oni', 'oni_x_seca')},
            **{k: 'Calendario' for k in ('temporada_seca', 'mes_ciclico')},
            **{k: 'Temperatura' for k in ('tmax_media', 'tmin_media', 'etp_mm')}}


def anomalia_mensual(tabla, columna):
    """Resta el promedio del mismo mes calendario: la temperatura cruda solo trae el ciclo anual."""
    return tabla[columna] - tabla.groupby('mes')[columna].transform('mean')


def construir_candidatas(gold=None):
    """Arma las 18 variables candidatas y los dos objetivos."""
    gold = cargar_gold() if gold is None else gold
    t = gold.copy()
    t['precipitacion_anterior'] = t['precipitacion_mm'].shift(1)
    t['mes_ciclico'] = np.cos(2 * np.pi * ((t['fecha'] + pd.offsets.MonthBegin(1)).dt.month - 1) / 12)
    for col in ('tmax_media', 'tmin_media'):
        t[col] = anomalia_mensual(t, col)

    claves = ['spi3', 'spi1', 'spi1_anterior', 'precipitacion_mm', 'precipitacion_anterior',
              'spi6', 'spi12', 'dias_con_lluvia', 'dias_secos_consecutivos', 'intensidad_maxima',
              'intensidad_media', 'fraccion_dias_secos', 'oni', 'temporada_seca', 'oni_x_seca',
              'mes_ciclico', 'tmax_media', 'tmin_media', 'etp_mm']
    candidatas = OrderedDict((c, t[c].values.astype(float)) for c in claves)
    objetivo = t['objetivo_spi3'].values.astype(float)
    mes_nuevo = t['spi1'].shift(-1).values.astype(float)   # el único tramo que aún no ocurrió
    base = ~np.isnan(objetivo) & ~np.isnan(t['spi3'].values.astype(float))
    return candidatas, objetivo, mes_nuevo, base, t


# ------------------------------------------------------------------ medidas
def correlacion_parcial(x, y, control):
    """Correlación entre x e y después de descontar `control`."""
    A = np.column_stack([np.ones(len(control)), control])
    resid = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    r = float(np.corrcoef(resid(x), resid(y))[0, 1])
    gl = len(x) - 3
    t_obs = r * math.sqrt(gl / max(1e-12, 1 - r * r))
    return r, float(2 * (1 - t_student.cdf(abs(t_obs), gl)))


def rmse_validacion(X, y, mascara=None, pliegues=cfg.PLIEGUES):
    """RMSE fuera de muestra de una regresión lineal, con pliegues que avanzan."""
    X = np.atleast_2d(X.T).T if X.ndim == 1 else X
    sse = n = 0.0
    for ini, fin in pliegues_expansivos(len(y), pliegues):
        A = np.column_stack([np.ones(ini), X[:ini]])
        beta = np.linalg.lstsq(A, y[:ini], rcond=None)[0]
        Xte, yte = X[ini:fin], y[ini:fin]
        if mascara is not None:
            sel = mascara[ini:fin] == 1
            Xte, yte = Xte[sel], yte[sel]
        if len(yte) == 0:
            continue
        sse += float(((yte - np.column_stack([np.ones(len(Xte)), Xte]) @ beta) ** 2).sum())
        n += len(yte)
    return math.sqrt(sse / n)


def aporte(candidatas, objetivo, base, columnas, referencia, seca=None):
    """Cuánto baja el RMSE al pasar de `referencia` a `columnas` (en % sobre el año y la seca)."""
    ok = base.copy()
    for c in set(columnas) | set(referencia):
        ok &= ~np.isnan(candidatas[c])
    X1 = np.column_stack([candidatas[c][ok] for c in columnas])
    X0 = np.column_stack([candidatas[c][ok] for c in referencia])
    y = objetivo[ok]
    s = None if seca is None else seca[ok]
    a0, a1 = rmse_validacion(X0, y), rmse_validacion(X1, y)
    if s is None:
        return 100 * (a0 - a1) / a0, np.nan
    b0, b1 = rmse_validacion(X0, y, s), rmse_validacion(X1, y, s)
    return 100 * (a0 - a1) / a0, 100 * (b0 - b1) / b0


def tabla_medidas(candidatas, objetivo, mes_nuevo, base, seca):
    filas = []
    for clave, valores in candidatas.items():
        ok = base & ~np.isnan(valores)
        x, y = valores[ok], objetivo[ok]
        fila = {'clave': clave, 'variable': NOMBRES[clave], 'familia': FAMILIAS[clave],
                'cobertura_%': round(100 * ok.sum() / base.sum(), 1), 'n': int(ok.sum())}
        if np.std(x) > 0:
            r, p = pearsonr(x, y)
            rho, _ = spearmanr(x, y)
            nuevo = mes_nuevo[ok]
            con_dato = ~np.isnan(nuevo)
            rn, pn = pearsonr(x[con_dato], nuevo[con_dato])
            fila.update({'r_objetivo': round(float(r), 3), 'p_objetivo': float(p),
                         'spearman': round(float(rho), 3),
                         'r_mes_nuevo': round(float(rn), 3), 'p_mes_nuevo': float(pn)})
            if clave != 'spi3':
                rp, pp = correlacion_parcial(x, y, candidatas['spi3'][ok])
                fila.update({'r_parcial': round(rp, 3), 'p_parcial': pp})
                anual, temporada = aporte(candidatas, objetivo, base, ['spi3', clave], ['spi3'], seca)
                fila.update({'aporte_persistencia_%': round(anual, 2),
                             'aporte_persistencia_seca_%': round(temporada, 2)})
            if clave not in NUCLEO:
                anual, temporada = aporte(candidatas, objetivo, base,
                                          list(NUCLEO) + [clave], list(NUCLEO), seca)
                fila.update({'aporte_nucleo_%': round(anual, 2),
                             'aporte_nucleo_seca_%': round(temporada, 2)})
        filas.append(fila)
    return pd.DataFrame(filas).set_index('clave')


# -------------------------------------------------------------------- embudo
def embudo(candidatas, medidas, base):
    """Aplica las reglas y devuelve la decisión de cada variable con su motivo."""
    decision, motivo, traza = {}, {}, {c: {} for c in candidatas}
    SI, NO = 'si', 'no'

    def correlacion(a, b):
        ok = ~np.isnan(candidatas[a]) & ~np.isnan(candidatas[b])
        return float(np.corrcoef(candidatas[a][ok], candidatas[b][ok])[0, 1])

    traza['spi3']['0 referencia'] = f'{SI}: línea base'
    decision['spi3'], motivo['spi3'] = 'entra', 'Paso 0: es la línea base de comparación'
    vivas = [c for c in candidatas if c != 'spi3']

    for c in list(vivas):                                    # paso 1
        cob = medidas.loc[c, 'cobertura_%']
        ok = cob >= UMBRALES['cobertura']
        traza[c]['1 disponibilidad'] = f'{SI if ok else NO}: {cob:.1f} %'
        if not ok:
            decision[c] = 'no'
            motivo[c] = f'Paso 1: dato en {cob:.1f} % de los pares (mínimo 80 %)'
            vivas.remove(c)

    for c in list(vivas):                                    # paso 2
        repite = [(d, correlacion(c, d)) for d in vivas
                  if d != c and abs(correlacion(c, d)) >= UMBRALES['redundancia']
                  and abs(medidas.loc[d, 'r_objetivo']) > abs(medidas.loc[c, 'r_objetivo'])]
        traza[c]['2 redundancia'] = (f'{NO}: r = {repite[0][1]:+.3f} con {NOMBRES[repite[0][0]]}'
                                     if repite else f'{SI}: no repite')
        if repite:
            decision[c] = 'no'
            motivo[c] = f'Paso 2: repite a «{NOMBRES[repite[0][0]]}» (r = {repite[0][1]:+.3f})'
            vivas.remove(c)

    for c in list(vivas):                                    # paso 3
        rp, pp = medidas.loc[c, 'r_parcial'], medidas.loc[c, 'p_parcial']
        ok = pp < UMBRALES['p']
        traza[c]['3 informacion nueva'] = f'{SI if ok else NO}: parcial {rp:+.3f} (p = {pp:.3f})'
        if not ok:
            decision[c] = 'no'
            motivo[c] = f'Paso 3: descontando el SPI-3 no queda información (parcial {rp:+.3f}, p = {pp:.3f})'
            vivas.remove(c)

    for c in list(vivas):                                    # paso 4
        rn, pn = medidas.loc[c, 'r_mes_nuevo'], medidas.loc[c, 'p_mes_nuevo']
        ok = pn < UMBRALES['p']
        traza[c]['4 anticipacion'] = f'{SI if ok else NO}: r = {rn:+.3f} (p = {pn:.4f})'
        if ok:
            decision[c] = 'entra'
            motivo[c] = f'Paso 4: anticipa el mes que aún no ocurre (r = {rn:+.3f}, p = {pn:.4f})'
            vivas.remove(c)

    for c in [v for v in vivas if v in LLUVIA_MENSUAL]:       # paso 5a
        anual = medidas.loc[c, 'aporte_persistencia_%']
        temporada = medidas.loc[c, 'aporte_persistencia_seca_%']
        ok = max(anual, temporada) >= UMBRALES['aporte']
        traza[c]['5 aporte'] = f'{SI if ok else NO}: {anual:+.1f} % año / {temporada:+.1f} % seca (sobre persistencia)'
        if ok:
            decision[c] = 'entra'
            motivo[c] = f'Paso 5: reduce el error {anual:+.1f} % en el año y {temporada:+.1f} % en la temporada seca'
            vivas.remove(c)

    for inter, componentes in INTERACCION.items():           # regla (a)
        if decision.get(inter) == 'entra':
            for c in componentes:
                traza[c]['regla (a)'] = f'{SI}: componente de {NOMBRES[inter]}'
                decision[c] = 'entra'
                motivo[c] = f'Regla (a): componente necesario de «{NOMBRES[inter]}»'
                if c in vivas:
                    vivas.remove(c)

    for c in list(vivas):                                    # paso 5b
        anual = medidas.loc[c, 'aporte_nucleo_%']
        temporada = medidas.loc[c, 'aporte_nucleo_seca_%']
        ok = max(anual, temporada) >= UMBRALES['aporte']
        traza[c]['5 aporte'] = f'{SI if ok else NO}: {anual:+.1f} % año / {temporada:+.1f} % seca (sobre el núcleo)'
        decision[c] = 'entra' if ok else 'no'
        motivo[c] = (f'Paso 5: reduce el error {anual:+.1f} % / {temporada:+.1f} % sobre el núcleo'
                     if ok else
                     f'Paso 5: sobre el núcleo no reduce el error ({anual:+.1f} % año / {temporada:+.1f} % seca)')
        vivas.remove(c)

    for c in OE1:                                            # regla (b)
        if decision[c] == 'no':
            decision[c] = 'prueba'
            motivo[c] += ' · Regla (b): la exige el OE1, se prueba en el modelo no lineal'

    resumen = pd.DataFrame([{'clave': c, 'variable': NOMBRES[c], 'familia': FAMILIAS[c],
                             'decision': decision[c], 'motivo': motivo[c],
                             **traza[c]} for c in candidatas])
    return resumen.set_index('clave')


def ejecutar(verbose=True, guardar=True):
    candidatas, objetivo, mes_nuevo, base, tabla = construir_candidatas()
    seca = tabla['temporada_seca'].values.astype(float)
    medidas = tabla_medidas(candidatas, objetivo, mes_nuevo, base, seca)
    decisiones = embudo(candidatas, medidas, base)
    salida = medidas.join(decisiones[['decision', 'motivo']])

    if guardar:
        salida.to_csv(cfg.REPORTES / 'seleccion_variables.csv')
        decisiones.to_csv(cfg.REPORTES / 'seleccion_embudo.csv')
    if verbose:
        conteo = decisiones['decision'].value_counts()
        print(f"Entran: {conteo.get('entra', 0)} · bajo prueba: {conteo.get('prueba', 0)} · "
              f"descartadas: {conteo.get('no', 0)}")
        for clave, fila in decisiones.iterrows():
            marca = {'entra': '+', 'prueba': '~', 'no': '-'}[fila['decision']]
            print(f"  {marca} {fila['variable']:34s} {fila['motivo']}")
    return {'medidas': medidas, 'decisiones': decisiones, 'tabla': salida,
            'candidatas': candidatas, 'objetivo': objetivo, 'mes_nuevo': mes_nuevo, 'base': base}


if __name__ == '__main__':
    ejecutar()
