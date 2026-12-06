# -*- coding: utf-8 -*-
"""¿Por qué trabajar con los últimos 30 años y no con todo el registro?

Un modelo debe aprender del clima en el que va a operar. Este módulo compara los
dos tramos de treinta años del registro (1965–1996 y 1996–2026) en tres cosas:

  1. cuánto llueve al año,
  2. cómo se reparte esa lluvia en el año,
  3. qué tan fuerte es la relación entre El Niño y la sequía de mitad de año.

La tercera es la que decide: si cambió de forma significativa, mezclar los dos
periodos le enseñaría al modelo el promedio de dos climas distintos.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, pearsonr, ttest_ind

from . import config as cfg
from .feature_engineering import spi

CORTE = (1996, 8)     # último mes del tramo antiguo


def cargar_registro_completo():
    mensual = pd.read_csv(cfg.SILVER / 'precipitacion_chicoral_mensual_registro_completo.csv',
                          parse_dates=['fecha'])
    oni = pd.read_csv(cfg.SILVER / 'oni_mensual.csv', parse_dates=['fecha'])
    return mensual, oni


def comparar_tramos(verbose=True, guardar=True):
    mensual, oni_tabla = cargar_registro_completo()
    lluvia = {(a, m): v for a, m, v in
              mensual.dropna(subset=['precipitacion_mm'])[['anio', 'mes', 'precipitacion_mm']].values}
    oni = {(a, m): v for a, m, v in oni_tabla[['anio', 'mes', 'oni']].values}

    # --- 1. totales anuales (solo años con los doce meses)
    por_anio = {}
    for (anio, mes), valor in lluvia.items():
        por_anio.setdefault(anio, []).append(valor)
    totales = {a: sum(v) for a, v in por_anio.items() if len(v) == 12}
    antes = [v for a, v in totales.items() if a <= 1995]
    despues = [v for a, v in totales.items() if a >= 1997]
    _, p_welch = ttest_ind(antes, despues, equal_var=False)
    _, p_mann = mannwhitneyu(antes, despues)

    # --- 2. climatología de cada tramo
    clima = {'antes': {}, 'despues': {}}
    for (anio, mes), valor in lluvia.items():
        clima['antes' if (anio, mes) <= CORTE else 'despues'].setdefault(mes, []).append(valor)
    climatologia = pd.DataFrame({
        'mes': cfg.MES,
        '1965_1996': [round(float(np.mean(clima['antes'][m])), 1) for m in range(1, 13)],
        '1996_2026': [round(float(np.mean(clima['despues'][m])), 1) for m in range(1, 13)],
    })

    # --- 3. relación con El Niño, con el índice calibrado sobre todo el registro
    eje = cfg.eje_mensual((1965, 1), (2026, 8))
    serie = np.array([lluvia.get(k, np.nan) for k in eje])
    spi3 = spi(serie, eje, 3)
    # Aquí se usa el ONI centrado (simultáneo a la sequía) a propósito: la comparación entre
    # tramos DESCRIBE cómo cambió la relación clima-sequía, no es un pronóstico. El modelo,
    # en cambio, usa el ONI disponible al cierre del mes (ver feature_engineering).
    oni_serie = np.array([oni.get(k, np.nan) for k in eje])

    def correlacion(desde, hasta):
        pares = [(oni_serie[i], spi3[i + 1]) for i in range(len(eje) - 1)
                 if eje[i + 1][1] in cfg.MESES_SECA and desde <= eje[i + 1] <= hasta
                 and not np.isnan(oni_serie[i]) and not np.isnan(spi3[i + 1])]
        x = np.array([p[0] for p in pares])
        y = np.array([p[1] for p in pares])
        r, p = pearsonr(x, y)
        return len(pares), float(r), float(p), x, y

    n1, r1, p1, x1, y1 = correlacion((1965, 1), CORTE)
    n2, r2, p2, x2, y2 = correlacion((1996, 9), (2026, 8))
    z = (np.arctanh(r1) - np.arctanh(r2)) / math.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    p_diferencia = float(2 * (1 - norm.cdf(abs(z))))

    resultado = {
        'lluvia_anual_antes_mm': round(float(np.mean(antes))),
        'lluvia_anual_despues_mm': round(float(np.mean(despues))),
        'anios_antes': len(antes), 'anios_despues': len(despues),
        'p_welch': round(float(p_welch), 3), 'p_mann_whitney': round(float(p_mann), 3),
        'enos_r_antes': round(r1, 3), 'enos_n_antes': n1,
        'enos_r_despues': round(r2, 3), 'enos_n_despues': n2,
        'p_diferencia_enos': round(p_diferencia, 3),
        'climatologia': climatologia,
        'series': {'antes': (x1, y1), 'despues': (x2, y2), 'totales': totales},
    }

    if guardar:
        pd.DataFrame([{k: v for k, v in resultado.items()
                       if k not in ('climatologia', 'series')}]).to_csv(
            cfg.CALIDAD / 'ventana_estacionariedad.csv', index=False)
        climatologia.to_csv(cfg.CALIDAD / 'ventana_climatologia_por_tramo.csv', index=False)
    if verbose:
        print(f"Lluvia anual  : {resultado['lluvia_anual_antes_mm']:,} mm (1965–1995) frente a "
              f"{resultado['lluvia_anual_despues_mm']:,} mm (1997–2026) · p = {resultado['p_welch']}")
        print(f"Abril         : {climatologia.loc[3, '1965_1996']} → {climatologia.loc[3, '1996_2026']} mm")
        print(f"Octubre       : {climatologia.loc[9, '1965_1996']} → {climatologia.loc[9, '1996_2026']} mm")
        print(f"El Niño y la sequía de mitad de año: r = {r1:.3f} (n = {n1}) → r = {r2:.3f} (n = {n2}) · "
              f"diferencia p = {p_diferencia:.3f}")
        veredicto = ('la relación cambió: se justifica acotar la serie'
                     if p_diferencia < 0.05 else 'no hay evidencia de cambio')
        print(f"Conclusión    : {veredicto}")
    return resultado


if __name__ == '__main__':
    comparar_tramos()
