# -*- coding: utf-8 -*-
"""Servicio de pronóstico que usa la plataforma web (fase 06 de CRISP-DM).

Reúne en un solo lugar lo que la página necesita:

- el estado actual de los indicadores,
- el pronóstico del mes siguiente, o su suspensión si faltan datos,
- el histórico del SPI-3,
- cómo le fue al modelo en los meses de evaluación.

Las probabilidades salen del cálculo de **lluvia mínima** (`rainfall_threshold.py`):
como la lluvia de los dos meses anteriores ya se conoce, se calcula cuánta tendría que
caer el mes siguiente para que el SPI-3 no baje de −1.

- Al agricultor se le muestra la probabilidad por **conteo de años**: en cuántos años ese
  mes llovió menos que eso. Es la que mejor resultó en la evaluación.
- En la sección técnica se muestra la probabilidad de la **LSTM de lluvia mínima**, el
  modelo principal del proyecto. Sigue el protocolo del anteproyecto: si en la ventana de
  entrada falta más del 10 % de los datos, no pronostica y la página lo dice. Si falta
  menos, los vacíos se llenan con 0, el valor normal de un índice estandarizado.

Las métricas que muestra la página salen de `reports/resultados_modelos.csv`, que escribe
el pipeline.

    python -m src.forecast_service      # imprime el estado actual en la consola
"""
import csv
import json
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
from . import config as cfg
from . import rainfall_threshold as lluvia_minima

MAXIMO_FALTANTES = 0.10          # protocolo de actualización del anteproyecto
UMBRAL_NINO = 0.5                # ONI >= 0,5: condiciones El Niño (NOAA)
RIESGO_ALTO = cfg.UMBRAL_PROBABILIDAD   # probabilidad desde la que se avisa
RIESGO_MEDIO = 0.20              # algo más que la frecuencia normal de sequía (16 %)
REGISTROS = cfg.RAIZ / 'logs'
MESES = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto',
         'septiembre', 'octubre', 'noviembre', 'diciembre']
NOMBRES_VARIABLES = {'spi3': 'SPI-3', 'spi1': 'SPI-1', 'spi1_anterior': 'SPI-1 del mes anterior',
                     'oni': 'ONI', 'temporada_seca': 'temporada seca', 'oni_x_seca': 'ONI × temporada seca'}

RECOMENDACIONES = {
    'alerta': {
        'productores': [
            'Si va a sembrar, pregunte primero al distrito de riego cuánta agua habrá para el ciclo.',
            'Si ya tiene cultivo, dele prioridad al riego cuando la planta está floreciendo o llenando el grano.',
            'Revise canales, mangueras y reservorios para no perder agua.',
            'Hable con su asistente técnico por si conviene cambiar la fecha de siembra o la variedad.',
        ],
        'distrito': [
            'Revise la programación de turnos de riego del mes entrante.',
            'Avise con anticipación a los usuarios sobre posibles restricciones de agua.',
            'Verifique canales y compuertas para reducir pérdidas en la conducción.',
        ],
    },
    'vigilancia': {
        'productores': [
            'Esté atento a la actualización del próximo mes antes de tomar decisiones de siembra.',
            'Revise que su sistema de riego esté en buen estado por si el mes resulta seco.',
        ],
        'distrito': [
            'Prepare un plan de turnos por si la condición empeora.',
            'Siga de cerca el caudal disponible y el comportamiento de El Niño.',
        ],
    },
    'normal': {
        'productores': ['Las condiciones no indican sequía para el mes entrante. Mantenga su programación habitual.'],
        'distrito': ['Mantenga la programación habitual de turnos.'],
    },
}


# --------------------------------------------------------------------------- utilidades
def nombre_mes(fecha):
    fecha = pd.Timestamp(fecha)
    return f'{MESES[fecha.month - 1]} de {fecha.year}'


def numero(valor, decimales=3):
    """Convierte a float de Python y deja None donde no hay dato (JSON no admite NaN)."""
    if valor is None:
        return None
    valor = float(valor)
    return None if np.isnan(valor) else round(valor, decimales)


def con_signo(valor):
    """+1,80 / −1,19: signo explícito y coma decimal, como se escribe en español."""
    return f'{valor:+.2f}'.replace('.', ',').replace('-', '−')


def fase_enso(oni):
    if oni is None:
        return 'sin dato'
    if oni >= UMBRAL_NINO:
        return 'El Niño'
    if oni <= -UMBRAL_NINO:
        return 'La Niña'
    return 'Neutral'


def leer_gold():
    """Se lee en cada consulta: si el pipeline actualiza los datos, la página los ve sin reiniciar."""
    return pd.read_csv(cfg.GOLD / 'clima_sequia_mensual.csv', parse_dates=['fecha'])


# --------------------------------------------------------------------------- modelo
@lru_cache(maxsize=1)
def modelo_operativo():
    """Las redes del último pliegue (entrenadas con más historia), su escalador y sus ajustes."""
    with open(cfg.PREPROCESADORES / 'escaladores.json', encoding='utf-8') as f:
        escaladores = json.load(f)
    with open(cfg.PREPROCESADORES / 'ajustes_lluvia_minima.json', encoding='utf-8') as f:
        info = json.load(f)
    pliegue = len(info['pliegues'])
    esc = escaladores['escaladores'][f'pliegue_{pliegue}']
    rutas = [cfg.MODELOS_ENTRENADOS / f'lstm_lluvia_semilla{s}_pliegue{pliegue}.keras'
             for s in info['semillas']]
    return {'pliegue': pliegue, 'rutas': rutas, 'variables': escaladores['variables'],
            'media': np.array(esc['media']), 'desviacion': np.array(esc['desviacion']),
            'ajustado_hasta': esc['ajustado_hasta'], 'ajustes': lluvia_minima.cargar_ajustes(pliegue),
            'umbral': info['umbral_aviso']}


@lru_cache(maxsize=1)
def redes():
    """TensorFlow tarda en cargar, así que solo se importa la primera vez que hace falta."""
    from tensorflow import keras
    return [keras.models.load_model(r, compile=False) for r in modelo_operativo()['rutas']]


def pronosticar(valores, gold, i):
    """Probabilidad de sequía del mes i+1 según la LSTM, con la ventana de 6 meses × 6 variables."""
    op = modelo_operativo()
    z = lluvia_minima.umbral_spi1(gold, i, op['ajustes'])
    if np.isnan(z):
        return None
    completa = np.where(np.isnan(valores), 0.0, valores)
    entrada = ((completa - op['media']) / op['desviacion'])[np.newaxis, ...]
    por_red = [float(lluvia_minima.probabilidad_desde_salida(r.predict(entrada, verbose=0), z)[0])
               for r in redes()]
    promedio = float(np.mean(por_red))
    return {'probabilidad': round(promedio, 3), 'por_red': [round(p, 3) for p in por_red],
            'umbral': op['umbral'], 'aviso': promedio >= op['umbral']}


# --------------------------------------------------------------------------- probabilidad
def probabilidad_sequia(gold, i, solo_pasado=False):
    """Probabilidad por conteo de años (la misma función que usa el pipeline)."""
    return lluvia_minima.probabilidad_conteo(gold, i, solo_pasado=solo_pasado)


def en_palabras(probabilidad):
    """48 % -> 'cerca de 5 de cada 10'."""
    diez = int(round(10 * probabilidad))
    if diez == 0:
        return 'menos de 1 de cada 10'
    if diez == 10:
        return 'casi 10 de cada 10'
    return f'cerca de {diez} de cada 10'


TITULARES = {
    'alerta': 'Hay riesgo alto de que {mes} sea un mes seco',
    'vigilancia': '{mes} podría ser más seco de lo normal',
    'normal': 'No se espera un mes seco en {mes}',
}


def para_el_agricultor(nivel, prob, modelo, ultimo, normal, oni, base, objetivo, mes_seco):
    """El mismo aviso, contado sin términos técnicos."""
    mes_obj, mes_base = MESES[objetivo.month - 1], MESES[base.month - 1]
    razones = []
    if prob is not None:
        if prob['lluvia_minima_mm'] <= 0:
            razones.append(f'Con lo que ha llovido, {mes_obj} no terminaría en sequía aunque llueva muy poco.')
        else:
            razones.append(f'Para que {mes_obj} no sea seco, tendrían que caer más de '
                           f'{prob["lluvia_minima_mm"]:.0f} mm. En {prob["veces_por_debajo"]} de los últimos '
                           f'{prob["anios"]} años, {mes_obj} tuvo menos lluvia que eso.')
    lluvia = ultimo['precipitacion_mm']
    if not pd.isna(lluvia) and not pd.isna(normal):
        if lluvia < 0.5 * normal:
            como = 'muy por debajo de lo normal'
        elif lluvia < 0.9 * normal:
            como = 'algo por debajo de lo normal'
        elif lluvia <= 1.1 * normal:
            como = 'cerca de lo normal'
        else:
            como = 'por encima de lo normal'
        razones.append(f'En {mes_base} llovieron {lluvia:.0f} mm, {como} (lo usual son unos {normal:.0f} mm).')
    fase = fase_enso(oni)
    if fase == 'El Niño':
        texto = 'El fenómeno de El Niño está activo.'
        if mes_seco:
            texto += ' En esta zona, cuando hay El Niño, los meses de junio a septiembre suelen ser más secos.'
        razones.append(texto)
    elif fase == 'La Niña':
        razones.append('El fenómeno de La Niña está activo; suele traer más lluvia.')

    nota = None
    if prob is None:
        nota = ('Este mes no se pudo calcular la probabilidad porque faltan registros de lluvia de los '
                'últimos dos meses. El aviso se basa en la lluvia reciente y en El Niño.')
    return {'titular': TITULARES[nivel].format(mes=mes_obj).capitalize(), 'razones': razones, 'nota': nota,
            'probabilidad': None if prob is None else prob['probabilidad'],
            'probabilidad_palabras': None if prob is None else en_palabras(prob['probabilidad'])}


# --------------------------------------------------------------------------- estado actual
def ventana_de_entrada(gold):
    """Los últimos PASOS meses de la tabla y la fracción de datos que faltan en ellos."""
    ventana = gold.tail(cfg.PASOS).reset_index(drop=True)
    valores = ventana[cfg.VARIABLES_MODELO].to_numpy(dtype=float)
    return ventana, valores, float(np.isnan(valores).mean())


def nivel_de_alerta(prob, modelo, spi3_actual, oni, mes_seco):
    """Con la probabilidad cuando existe; si no, con la red y la condición actual."""
    if prob is not None:
        if prob['probabilidad'] >= RIESGO_ALTO:
            return 'alerta'
        return 'vigilancia' if prob['probabilidad'] >= RIESGO_MEDIO else 'normal'
    en_sequia = spi3_actual is not None and spi3_actual <= cfg.UMBRAL_SEQUIA
    nino_en_seca = mes_seco and oni is not None and oni >= UMBRAL_NINO
    if modelo['estado'] == 'aviso':
        return 'alerta'
    if modelo['estado'] == 'suspendido' and en_sequia:
        return 'alerta'
    if en_sequia or nino_en_seca:
        return 'vigilancia'
    return 'normal'


def explicacion(nivel, prob, modelo, spi3_actual, oni, base, objetivo, mes_seco):
    partes = []
    if prob is not None:
        partes.append(f'Probabilidad de sequía para {nombre_mes(objetivo)}: {100 * prob["probabilidad"]:.0f} % '
                      f'({prob["veces_por_debajo"]} de {prob["anios"]} años con menos de '
                      f'{prob["lluvia_minima_mm"]:.0f} mm, la lluvia mínima para que el SPI-3 no baje de −1).')
    if spi3_actual is not None:
        estado = 'en sequía' if spi3_actual <= cfg.UMBRAL_SEQUIA else 'sin sequía'
        partes.append(f'{nombre_mes(base).capitalize()} cerró {estado} (SPI-3 {con_signo(spi3_actual)}).')
    if oni is not None:
        fase = fase_enso(oni)
        texto = f'El Pacífico está en fase {fase} (ONI {con_signo(oni)})'
        if mes_seco and fase == 'El Niño':
            texto += f', y {MESES[objetivo.month - 1]} cae en la temporada seca, cuando El Niño más reduce la lluvia'
        partes.append(texto + '.')
    if modelo['estado'] == 'suspendido':
        partes.append('La red no emite pronóstico este mes por falta de datos.')
    else:
        partes.append(f"La LSTM estima una probabilidad de sequía de {100 * modelo['probabilidad']:.0f} %.")
    return ' '.join(partes)


def estado_actual(registrar=True):
    gold = leer_gold()
    ventana, valores, faltantes = ventana_de_entrada(gold)
    ultimo = ventana.iloc[-1]
    base = ultimo['fecha']
    objetivo = base + pd.offsets.MonthBegin(1)
    mes_seco = objetivo.month in cfg.MESES_SECA
    spi3_actual, oni = numero(ultimo['spi3']), numero(ultimo['oni'], 2)

    if faltantes > MAXIMO_FALTANTES:
        faltan = [f"{NOMBRES_VARIABLES[v]} de {nombre_mes(f)}"
                  for f, fila in zip(ventana['fecha'], valores) for v, x in zip(cfg.VARIABLES_MODELO, fila)
                  if np.isnan(x)]
        sin_lluvia = [nombre_mes(f) for f, p in zip(ventana['fecha'], ventana['precipitacion_mm']) if pd.isna(p)]
        modelo = {'estado': 'suspendido', 'faltantes_pct': round(100 * faltantes, 1),
                  'maximo_pct': 100 * MAXIMO_FALTANTES, 'datos_faltantes': faltan,
                  'meses_sin_lluvia': sin_lluvia,
                  'motivo': (f'Falta el {100 * faltantes:.0f} % de los datos de los últimos {cfg.PASOS} meses '
                             f'y el máximo tolerado es {100 * MAXIMO_FALTANTES:.0f} %.')}
    else:
        red = pronosticar(valores, gold, len(gold) - 1)
        if red is None:
            modelo = {'estado': 'suspendido', 'faltantes_pct': round(100 * faltantes, 1),
                      'maximo_pct': 100 * MAXIMO_FALTANTES, 'datos_faltantes': [], 'meses_sin_lluvia': [],
                      'motivo': 'Falta la lluvia de alguno de los dos últimos meses.'}
        else:
            modelo = {'estado': 'aviso' if red['aviso'] else 'sin_aviso', 'faltantes_pct': round(100 * faltantes, 1),
                      'maximo_pct': 100 * MAXIMO_FALTANTES, **red}

    prob = probabilidad_sequia(gold, len(gold) - 1)
    nivel = nivel_de_alerta(prob, modelo, spi3_actual, oni, mes_seco)
    lluvia = numero(ultimo['precipitacion_mm'], 1)
    normal = gold[gold['fecha'].dt.month == base.month]['precipitacion_mm'].mean()
    op = modelo_operativo()
    salida = {
        'estacion': f'{cfg.NOMBRE_ESTACION} ({cfg.ESTACION})',
        'municipio': cfg.MUNICIPIO,
        'mes_base': base.strftime('%Y-%m'),
        'mes_base_nombre': nombre_mes(base),
        'mes_pronosticado': objetivo.strftime('%Y-%m'),
        'mes_pronosticado_nombre': nombre_mes(objetivo),
        'temporada_seca': mes_seco,
        'nivel': nivel,
        'probabilidad': prob,
        'agricultor': para_el_agricultor(nivel, prob, modelo, ultimo, normal, oni, base, objetivo, mes_seco),
        'explicacion': explicacion(nivel, prob, modelo, spi3_actual, oni, base, objetivo, mes_seco),
        'modelo': modelo,
        'persistencia': {'spi3': spi3_actual,
                         'aviso': spi3_actual is not None and spi3_actual <= cfg.UMBRAL_SEQUIA},
        'indicadores': {
            'lluvia_mm': lluvia, 'lluvia_normal_mm': numero(normal, 1),
            'dias_registrados': int(ultimo['dias_registrados']),
            'dias_del_mes': int(base.days_in_month),
            'spi1': numero(ultimo['spi1'], 2), 'spi3': spi3_actual,
            'oni': oni, 'fase_enso': fase_enso(oni),
        },
        'recomendaciones': RECOMENDACIONES[nivel],
        'red': {'redes': len(op['rutas']), 'entrenada_hasta': op['ajustado_hasta'], 'umbral': op['umbral']},
        'generado': datetime.now().isoformat(timespec='seconds'),
    }
    if registrar:
        registrar_alerta(salida)
    return salida


# --------------------------------------------------------------------------- consultas
def historico():
    gold = leer_gold()
    return [{'fecha': f.strftime('%Y-%m'), 'spi3': numero(s), 'lluvia_mm': numero(p, 1)}
            for f, s, p in zip(gold['fecha'], gold['spi3'], gold['precipitacion_mm'])]


def metricas():
    tabla = pd.read_csv(cfg.REPORTES / 'resultados_modelos.csv')
    return [{'modelo': r['modelo'], 'rmse': numero(r['RMSE']), 'recall': numero(r['recall_%'], 1),
             'precision': numero(r['precision_%'], 1), 'f1': numero(r['F1']), 'auc': numero(r['AUC']),
             'brier': numero(r['Brier'], 4), 'detectadas': r['detectadas'], 'avisos': int(r['avisos'])}
            for _, r in tabla.iterrows()]


def validacion():
    """Lo que habría dicho cada método en cada mes de evaluación, sin haber visto ese mes."""
    p = np.load(cfg.REPORTES / 'predicciones.npz', allow_pickle=True)
    d = np.load(cfg.GOLD / 'dataset_lstm.npz', allow_pickle=True)
    y, pers = p['y_continuo'], p['Persistencia']
    red, conteo = p['LSTM_(lluvia_mínima)'], p['Conteo_de_años_(lluvia_mínima)']
    fechas = pd.to_datetime(p['fechas'])
    filas = []
    for pliegue, (ini, fin) in enumerate(zip(d['pliegue_inicio'], d['pliegue_fin']), start=1):
        for i in range(int(ini), int(fin)):
            objetivo = fechas[i] + pd.offsets.MonthBegin(1)
            filas.append({'mes_base': fechas[i].strftime('%Y-%m'), 'mes': objetivo.strftime('%Y-%m'),
                          'mes_nombre': nombre_mes(objetivo), 'pliegue': pliegue,
                          'real': numero(y[i]), 'sequia_real': bool(y[i] <= cfg.UMBRAL_SEQUIA),
                          'red': numero(red[i]), 'aviso_red': bool(red[i] >= RIESGO_ALTO),
                          'probabilidad': numero(conteo[i]), 'aviso_probabilidad': bool(conteo[i] >= RIESGO_ALTO),
                          'persistencia': numero(pers[i]),
                          'aviso_persistencia': bool(pers[i] <= cfg.UMBRAL_SEQUIA)})
    return filas


def salud():
    """Para el monitoreo de disponibilidad del OE5: responde rápido y sin cargar la red."""
    gold = leer_gold()
    op = modelo_operativo()
    faltan = [r.name for r in op['rutas'] if not r.exists()]
    return {'estado': 'ok' if not faltan else 'degradado',
            'datos_hasta': gold['fecha'].max().strftime('%Y-%m'),
            'redes_disponibles': len(op['rutas']) - len(faltan),
            'hora': datetime.now().isoformat(timespec='seconds')}


# --------------------------------------------------------------------------- registros
def _anexar(nombre, encabezado, fila):
    REGISTROS.mkdir(exist_ok=True)
    ruta = REGISTROS / nombre
    nuevo = not ruta.exists()
    with open(ruta, 'a', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(encabezado)
        escritor.writerow(fila)


def registrar_uso(ruta):
    """Registro de uso del plan piloto: solo la hora y la página, ningún dato personal."""
    _anexar('uso.csv', ['fecha_hora', 'ruta'], [datetime.now().isoformat(timespec='seconds'), ruta])


def registrar_alerta(estado):
    """Bitácora de alertas: una fila por mes emitido (no se repite al recargar la página)."""
    ruta = REGISTROS / 'alertas.csv'
    if ruta.exists():
        emitidos = pd.read_csv(ruta, dtype=str)['mes_pronosticado'].tolist()
        if estado['mes_pronosticado'] in emitidos:
            return
    m = estado['modelo']
    _anexar('alertas.csv',
            ['emitida', 'mes_base', 'mes_pronosticado', 'nivel', 'probabilidad', 'estado_red',
             'probabilidad_red', 'spi3_actual', 'oni', 'faltantes_pct'],
            [estado['generado'], estado['mes_base'], estado['mes_pronosticado'], estado['nivel'],
             '' if estado['probabilidad'] is None else estado['probabilidad']['probabilidad'], m['estado'],
             m.get('probabilidad', ''),
             estado['persistencia']['spi3'], estado['indicadores']['oni'], m['faltantes_pct']])


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(estado_actual(registrar=False), ensure_ascii=False, indent=1))
