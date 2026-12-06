# -*- coding: utf-8 -*-
"""Rutas, constantes y decisiones de diseño del proyecto.

Todo lo que otro módulo o cuaderno necesite saber sobre "cómo se hacen las cosas
aquí" vive en este archivo, para que no haya dos versiones de la misma decisión.
"""
from pathlib import Path

# --------------------------------------------------------------------- rutas
RAIZ = Path(__file__).resolve().parents[1]

DATA = RAIZ / 'data'
BRONZE = DATA / 'bronze'
SILVER = DATA / 'silver'
GOLD = DATA / 'gold'

MODELOS = RAIZ / 'models'
PREPROCESADORES = MODELOS / 'preprocessors'
MODELOS_ENTRENADOS = MODELOS / 'trained_models'

REPORTES = RAIZ / 'reports'
FIGURAS = REPORTES / 'figures'
CALIDAD = REPORTES / 'data_quality'
CRISP = REPORTES / 'crisp_dm'

for _d in (SILVER, GOLD, PREPROCESADORES, MODELOS_ENTRENADOS, FIGURAS, CALIDAD, CRISP):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- estación
ESTACION = 21215080
NOMBRE_ESTACION = 'CHICORAL'
MUNICIPIO = 'El Espinal, Tolima'
LATITUD = 4.231528          # grados, para la evapotranspiración
ALTITUD = 432               # metros sobre el nivel del mar

# -------------------------------------------------------- ventana de trabajo
# Los 30 años más recientes. La justificación está en el cuaderno 02: la relación
# entre El Niño y la sequía de mitad de año cambió de forma significativa (p = 0,025)
# entre los dos tramos de treinta años del registro.
VENTANA_INICIO = (1996, 9)
VENTANA_FIN = (2026, 8)

# ------------------------------------------------------ reglas de los datos
COBERTURA_MES = 0.90        # % mínimo de días con dato para sumar un mes
COBERTURA_VARIABLE = 0.80   # % mínimo de meses con dato para que una variable sea candidata
UMBRAL_LLUVIA = 1.0         # mm: a partir de aquí se cuenta como día con lluvia

RANGOS_VALIDOS = {          # valores físicamente posibles en el valle del Alto Magdalena
    'precipitacion_diaria': (0, 300),
    'precipitacion_mensual': (0, 1200),
    'temperatura_maxima': (15, 45),
    'temperatura_minima': (5, 35),
    'oni': (-3.5, 3.5),
}

# -------------------------------------------------------- definición del evento
ESCALA_SPI = 3              # el SPI-3 define la sequía que afecta al cultivo
UMBRAL_SEQUIA = -1.0        # SPI-3 <= -1 es sequía (McKee et al., 1993)
ESCALAS_SPI = (1, 3, 6, 12)
MESES_SECA = (6, 7, 8, 9)   # temporada seca principal del municipio

# --------------------------------------------------------------- modelado
VARIABLES_MODELO = ['spi3', 'spi1', 'spi1_anterior', 'oni', 'temporada_seca', 'oni_x_seca']
PASOS = 6                   # meses de historia que recibe la LSTM
PLIEGUES = 8                # bloques de evaluación que avanzan en el tiempo
INICIO_EVALUACION = 0.40    # el primer 40 % de la serie solo entrena
SEMILLA = 20260912
SEMILLAS_CONJUNTO = (20260912, 7, 123, 2026)

# ----------------------------------------------------------------- criterios
# Criterio de aceptación del anteproyecto: superar la línea base de persistencia
# en recall y F1, con precision no inferior al 40 %.
PRECISION_MINIMA = 40.0
UMBRAL_PROBABILIDAD = 0.40     # aviso de sequía si la probabilidad llega a 40 %

MES = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
       'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']


def eje_mensual(inicio=VENTANA_INICIO, fin=VENTANA_FIN):
    """Lista de (año, mes) entre dos extremos, ambos incluidos."""
    salida, (anio, mes) = [], inicio
    while (anio, mes) <= fin:
        salida.append((anio, mes))
        mes += 1
        if mes == 13:
            anio, mes = anio + 1, 1
    return salida


def en_ventana(anio, mes):
    return VENTANA_INICIO <= (anio, mes) <= VENTANA_FIN
