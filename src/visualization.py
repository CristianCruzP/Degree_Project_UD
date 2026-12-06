# -*- coding: utf-8 -*-
"""Figuras del proyecto.

Cada función arma una figura y, si se le pasa `nombre`, la guarda en
reports/figures. Los cuadernos las llaman para no repetir código de graficación.
"""
import calendar

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from . import config as cfg

LLUVIA, DEMANDA, SECO, HUMEDO, GRIS = '#2E6F9E', '#C2562F', '#B5341F', '#3C7A5A', '#7A7A7A'
COLOR_DECISION = {'entra': HUMEDO, 'prueba': '#D9A441', 'no': '#B8B8B8'}


def estilo():
    plt.rcParams.update({
        'figure.figsize': (11, 4.2), 'figure.dpi': 110, 'savefig.dpi': 150,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': ':',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titlesize': 12, 'axes.titleweight': 'bold', 'font.size': 10,
    })


def dec(valor, decimales=2):
    """0.787 -> 0,787 ; -0.276 -> −0,276. Para los textos dentro de las figuras."""
    valor = round(float(valor), decimales) + 0.0          # evita el "−0,00"
    return f'{valor:.{decimales}f}'.replace('.', ',').replace('-', '−')


def _ejes_en_espanol(fig):
    """Coma decimal en las marcas de los ejes numéricos (las fechas no se tocan)."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    formato = FuncFormatter(lambda v, _: ('%g' % round(v, 6)).replace('.', ',').replace('-', '−'))
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            if isinstance(eje.get_major_formatter(), ScalarFormatter):
                eje.set_major_formatter(formato)


def guardar(fig, nombre):
    _ejes_en_espanol(fig)
    if nombre:
        ruta = cfg.FIGURAS / f'{nombre}.png'
        fig.savefig(ruta, bbox_inches='tight')
        print(f'  figura guardada: {ruta.relative_to(cfg.RAIZ)}')
    return fig


# --------------------------------------------------------------- calidad
def mapa_disponibilidad(tabla, titulo='Disponibilidad anual por variable', nombre=None):
    fig, ax = plt.subplots(figsize=(14, 3.4))
    im = ax.imshow(tabla.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
    ax.set_yticks(range(len(tabla.index)))
    ax.set_yticklabels(tabla.index)
    paso = 2 if tabla.shape[1] > 35 else 1
    ax.set_xticks(range(0, tabla.shape[1], paso))
    ax.set_xticklabels(tabla.columns[::paso], rotation=90, fontsize=8)
    ax.grid(False)
    ax.set_title(titulo)
    plt.colorbar(im, ax=ax, label='% con dato', shrink=0.8)
    fig.tight_layout()
    return guardar(fig, nombre)


def vacios_en_el_tiempo(tramos, minimo=30, nombre=None):
    largos = tramos[tramos['dias'] >= minimo]
    fig, ax = plt.subplots(figsize=(13, 2.6))
    for _, r in largos.iterrows():
        ax.barh(0, r['dias'], left=pd.Timestamp(r['inicio']), height=0.5, color=SECO, alpha=0.85)
    ax.set_yticks([])
    ax.set_title(f'Vacíos de {minimo} días o más en la lluvia diaria '
                 f'({len(largos)} tramos, {int(largos["dias"].sum())} días)')
    fig.tight_layout()
    return guardar(fig, nombre)


# ------------------------------------------------------------- clima
def balance_hidrico(gold, nombre=None):
    clima = gold.groupby('mes')[['precipitacion_mm', 'etp_mm']].mean()
    deficit = clima[clima['precipitacion_mm'] < clima['etp_mm']]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(cfg.MES, clima['precipitacion_mm'], color=LLUVIA, alpha=0.85, label='Lluvia')
    ax.plot(cfg.MES, clima['etp_mm'], 'o-', color=DEMANDA, lw=2.2,
            label='Demanda del ambiente (ETP)')
    for m in deficit.index:
        ax.annotate('', xy=(m - 1, clima.loc[m, 'etp_mm']),
                    xytext=(m - 1, clima.loc[m, 'precipitacion_mm']),
                    arrowprops=dict(arrowstyle='<->', color=SECO, lw=1, alpha=0.7))
    total_lluvia, total_etp = clima['precipitacion_mm'].sum(), clima['etp_mm'].sum()
    ax.set_ylabel('mm por mes')
    ax.legend(frameon=False)
    miles = lambda v: f'{v:,.0f}'.replace(',', '.').replace('-', '−')
    ax.set_title(f'Balance hídrico: {miles(total_lluvia)} mm de lluvia frente a {miles(total_etp)} mm '
                 f'de demanda ({miles(total_lluvia - total_etp)} mm al año)')
    fig.tight_layout()
    return guardar(fig, nombre)


def serie_spi(gold, escala=3, nombre=None):
    z = gold[f'spi{escala}'].values
    t = gold['fecha']
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.fill_between(t, z, cfg.UMBRAL_SEQUIA, where=(z <= cfg.UMBRAL_SEQUIA),
                    color=SECO, alpha=0.8, interpolate=True, label='meses en sequía')
    ax.plot(t, z, color='#333333', lw=0.9)
    ax.axhline(cfg.UMBRAL_SEQUIA, color=SECO, ls='--', lw=1.2, label=f'umbral SPI-{escala} = −1')
    ax.axhline(0, color=GRIS, lw=0.7)
    en_sequia = int((z <= cfg.UMBRAL_SEQUIA).sum())
    ax.set_ylabel(f'SPI-{escala}')
    ax.legend(frameon=False, ncol=2)
    ax.set_title(f'Índice SPI-{escala} en la ventana de trabajo: {en_sequia} meses en sequía')
    fig.tight_layout()
    return guardar(fig, nombre)


def comparacion_tramos(resultado, nombre=None):
    """Las tres pruebas que justifican la ventana de trabajo."""
    clima = resultado['climatologia']
    antes = list(resultado['series']['totales'].items())
    totales_antes = [v for a, v in antes if a <= 1995]
    totales_despues = [v for a, v in antes if a >= 1997]

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.2),
                                     gridspec_kw={'width_ratios': [0.7, 1.5, 1]})
    caja = a1.boxplot([totales_antes, totales_despues], tick_labels=['1965–1995', '1997–2026'],
                      patch_artist=True, medianprops=dict(color='black', lw=1.5))
    for c, color in zip(caja['boxes'], [GRIS, LLUVIA]):
        c.set(facecolor=color, alpha=0.5)
    a1.set_ylabel('mm por año')
    a1.set_title(f"Lluvia anual\n(p = {dec(resultado['p_welch'], 3)}: sin diferencia)")

    x = np.arange(12)
    a2.bar(x - 0.2, clima['1965_1996'], 0.4, color=GRIS, alpha=0.75, label='1965–1996')
    a2.bar(x + 0.2, clima['1996_2026'], 0.4, color=LLUVIA, alpha=0.9, label='1996–2026')
    a2.set_xticks(x)
    a2.set_xticklabels(cfg.MES)
    a2.set_ylabel('mm por mes')
    a2.legend(frameon=False)
    a2.set_title('Pero la lluvia se repartió distinto en el año')

    a3.bar(['1965–1996', '1996–2026'], [resultado['enos_r_antes'], resultado['enos_r_despues']],
           color=[GRIS, SECO], alpha=0.85, width=0.55)
    for i, (r, n) in enumerate([(resultado['enos_r_antes'], resultado['enos_n_antes']),
                                (resultado['enos_r_despues'], resultado['enos_n_despues'])]):
        a3.text(i, r / 2, f'r = {dec(r, 3)}\n(n = {n})', ha='center', va='center',
                color='white', fontweight='bold')
    a3.axhline(0, color='black', lw=0.9)
    a3.set_ylim(-0.7, 0.05)
    a3.set_ylabel('correlación ONI y SPI-3, jun–sep\n(mismo periodo, descriptiva)')
    a3.set_title(f"Y el vínculo con El Niño se intensificó\n"
                 f"(diferencia p = {dec(resultado['p_diferencia_enos'], 3)})")
    fig.tight_layout()
    return guardar(fig, nombre)


# ------------------------------------------------------ selección de variables
def senal_vs_futuro(medidas, decisiones, nombre=None):
    """Correlación con el objetivo frente a correlación con el mes que aún no ocurre."""
    orden = list(medidas.index)[::-1]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    y = np.arange(len(orden))
    h = 0.38
    ax.barh(y + h / 2, [medidas.loc[c, 'r_objetivo'] for c in orden], h,
            color=[COLOR_DECISION[decisiones.loc[c, 'decision']] for c in orden],
            edgecolor='white')
    ax.barh(y - h / 2, [medidas.loc[c, 'r_mes_nuevo'] for c in orden], h,
            color='white', edgecolor=SECO, hatch='///', lw=1)
    for i, c in enumerate(orden):
        if medidas.loc[c, 'p_mes_nuevo'] < 0.05:
            ax.annotate('única con información\ndel mes que viene',
                        (medidas.loc[c, 'r_mes_nuevo'], i - h / 2), xytext=(240, -6),
                        textcoords='offset points', fontsize=9, color=SECO, fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color=SECO))
    ax.axvline(0, color='black', lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([medidas.loc[c, 'variable'] for c in orden])
    ax.set_xlabel('correlación con la variable medida en el mes actual')
    ax.set_title('Barra llena: con el objetivo · Barra rayada: con el mes que aún no ocurre')
    ax.legend(handles=[matplotlib.patches.Patch(facecolor=COLOR_DECISION['entra'], label='entra'),
                       matplotlib.patches.Patch(facecolor=COLOR_DECISION['prueba'], label='bajo prueba'),
                       matplotlib.patches.Patch(facecolor=COLOR_DECISION['no'], label='no entra')],
              frameon=False, loc='lower right')
    fig.tight_layout()
    return guardar(fig, nombre)


def matriz_correlacion(datos, etiquetas, titulo, nombre=None):
    C = pd.DataFrame(datos).corr()
    fig, ax = plt.subplots(figsize=(1 + 0.75 * len(etiquetas), 0.9 + 0.7 * len(etiquetas)))
    im = ax.imshow(C.values, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(len(etiquetas)):
        for j in range(len(etiquetas)):
            ax.text(j, i, dec(C.values[i, j]), ha='center', va='center', fontsize=8,
                    color='white' if abs(C.values[i, j]) > 0.6 else 'black')
    ax.set_xticks(range(len(etiquetas)))
    ax.set_xticklabels(etiquetas, rotation=40, ha='right', fontsize=9)
    ax.set_yticks(range(len(etiquetas)))
    ax.set_yticklabels(etiquetas, fontsize=9)
    ax.grid(False)
    fig.suptitle(titulo, fontweight='bold', fontsize=12)
    plt.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return guardar(fig, nombre)


# --------------------------------------------------------------- modelos
def pliegues_en_el_tiempo(resumen, fechas, y_bin, pliegues, nombre=None):
    fig, ax = plt.subplots(figsize=(13, 4))
    for k, (ini, fin) in enumerate(pliegues, start=1):
        ax.barh(k, fechas[ini - 1] - fechas[0], left=fechas[0], height=0.6, color=LLUVIA, alpha=0.5)
        ax.barh(k, fechas[fin - 1] - fechas[ini], left=fechas[ini], height=0.6, color=SECO, alpha=0.9)
    sequias = fechas[y_bin == 1]
    ax.scatter(sequias, [0.3] * len(sequias), marker='v', s=26, color='black')
    ax.set_yticks(range(1, len(pliegues) + 1))
    ax.set_ylabel('pliegue')
    ax.invert_yaxis()
    ax.set_title('Azul: con qué entrena · Rojo: qué evalúa · Triángulos: meses en sequía')
    fig.tight_layout()
    return guardar(fig, nombre)


def comparacion_modelos(tabla, nombre=None):
    """AUC y detección de todos los modelos. La persistencia es la meta."""
    base = tabla[tabla['modelo'] == 'Persistencia'].iloc[0]
    principal = 'LSTM (lluvia mínima)'
    colores = [GRIS if m == 'Persistencia' else SECO if m == principal
               else (DEMANDA if 'lluvia mínima' in m else LLUVIA) for m in tabla['modelo']]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    a1.barh(tabla['modelo'], tabla['AUC'], color=colores, alpha=0.85)
    a1.axvline(base['AUC'], color='black', ls='--', lw=1.2, label='persistencia (la meta)')
    for i, v in enumerate(tabla['AUC']):
        a1.text(v + 0.005, i, dec(v, 3), va='center', fontsize=9)
    a1.set_xlim(0.5, 1.0)
    a1.set_xlabel('AUC (más alto es mejor; 0,5 es azar)')
    a1.set_title('Capacidad de separar meses secos de los demás')
    a1.legend(frameon=False, loc='upper right')
    a1.invert_yaxis()

    y = np.arange(len(tabla))
    a2.barh(y - 0.19, tabla['recall_%'], 0.38, color=SECO, alpha=0.85, label='recall')
    a2.barh(y + 0.19, 100 * tabla['F1'], 0.38, color=LLUVIA, alpha=0.85, label='F1 (×100)')
    a2.axvline(base['recall_%'], color=SECO, ls='--', lw=1.2)
    a2.axvline(100 * base['F1'], color=LLUVIA, ls=':', lw=1.2)
    a2.set_yticks(y)
    a2.set_yticklabels(tabla['modelo'])
    a2.invert_yaxis()
    a2.set_xlabel('%')
    a2.set_title('Detección de sequías (líneas: la persistencia)')
    a2.legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout()
    return guardar(fig, nombre)


def probabilidad_mes_a_mes(fechas, probabilidad, real, titulo, umbral=cfg.UMBRAL_PROBABILIDAD, nombre=None):
    """Probabilidad de sequía emitida un mes antes, frente a lo que pasó."""
    fig, ax = plt.subplots(figsize=(14, 4.4))
    seco = real <= cfg.UMBRAL_SEQUIA
    aviso = probabilidad >= umbral
    ax.vlines(fechas[seco], 0, 1, color=SECO, alpha=0.12, lw=6, label='mes que terminó en sequía')
    # la línea se corta donde hay meses sin pronóstico, para no unir tramos separados por años
    serie = pd.Series(probabilidad, index=pd.DatetimeIndex(fechas))
    serie = serie.reindex(pd.date_range(serie.index.min(), serie.index.max(), freq='MS'))
    ax.plot(serie.index, serie.values, color=LLUVIA, lw=1.4, marker='o', ms=2.5, label='probabilidad emitida')
    ax.axhline(umbral, color='black', ls='--', lw=1, label=f'aviso desde {100 * umbral:.0f} %')
    ax.scatter(fechas[seco & aviso], probabilidad[seco & aviso], s=60, facecolor='none', edgecolor=HUMEDO,
               lw=2, zorder=5, label=f'sequía avisada ({int((seco & aviso).sum())})')
    ax.scatter(fechas[seco & ~aviso], probabilidad[seco & ~aviso], s=60, marker='x', color=SECO, zorder=5,
               label=f'sequía no avisada ({int((seco & ~aviso).sum())})')
    ax.scatter(fechas[~seco & aviso], probabilidad[~seco & aviso], s=40, marker='^', color=DEMANDA, zorder=5,
               label=f'falsa alarma ({int((~seco & aviso).sum())})')
    ax.set_ylim(0, 1)
    ax.set_ylabel('probabilidad de sequía')
    ax.legend(frameon=False, ncol=6, fontsize=8.5, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax.set_title(titulo)
    fig.tight_layout()
    return guardar(fig, nombre)


def prediccion_mes_a_mes(fechas, real, prediccion, aviso, titulo, nombre=None):
    fig, ax = plt.subplots(figsize=(14, 4.6))
    ax.plot(fechas, real, color='#333333', lw=1.4, label='lo que pasó')
    ax.plot(fechas, prediccion, color=SECO, lw=1.3, ls='--', label='lo que predijo')
    ax.axhline(cfg.UMBRAL_SEQUIA, color=SECO, ls=':', lw=1)
    seco = real <= cfg.UMBRAL_SEQUIA
    ax.scatter(fechas[seco & aviso], real[seco & aviso], s=70, marker='o', facecolor='none',
               edgecolor=HUMEDO, lw=2, label=f'sequía avisada ({int((seco & aviso).sum())})', zorder=5)
    ax.scatter(fechas[seco & ~aviso], real[seco & ~aviso], s=70, marker='x', color=SECO,
               label=f'sequía no avisada ({int((seco & ~aviso).sum())})', zorder=5)
    ax.scatter(fechas[~seco & aviso], prediccion[~seco & aviso], s=45, marker='^', color=DEMANDA,
               label=f'falsa alarma ({int((~seco & aviso).sum())})', zorder=5)
    ax.set_ylabel('SPI-3 del mes siguiente')
    ax.legend(frameon=False, ncol=5, fontsize=8.5, loc='lower left')
    ax.set_title(titulo)
    fig.tight_layout()
    return guardar(fig, nombre)


def estabilidad_semillas(estabilidad, meta_recall, meta_f1, nombre=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(estabilidad))
    ax.bar(x - 0.19, estabilidad['recall_%'], 0.38, color=SECO, alpha=0.85, label='recall')
    ax.bar(x + 0.19, 100 * estabilidad['F1'], 0.38, color=LLUVIA, alpha=0.85, label='F1 (×100)')
    ax.axhline(meta_recall, color=SECO, ls='--', lw=1.2, label='meta: recall de la persistencia')
    ax.axhline(100 * meta_f1, color=LLUVIA, ls=':', lw=1.2, label='meta: F1 de la persistencia')
    ax.set_xticks(x)
    ax.set_xticklabels(estabilidad['entrenamiento'], rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('%')
    ax.set_title('Resultado de cada entrenamiento de la red frente a la meta')
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    return guardar(fig, nombre)


def lluvia_minima_ejemplo(gold, i, nombre=None):
    """La idea del modelo en una figura: cuánta lluvia hace falta y qué tan seguido ha faltado."""
    from . import rainfall_threshold as rt
    ajustes = rt.ajustes_hasta(gold)
    base = gold['fecha'].iloc[i]
    objetivo = base + pd.offsets.MonthBegin(1)
    anterior = base - pd.offsets.MonthBegin(1)
    lluvia = gold['precipitacion_mm']
    t_star = rt.total_para_sequia(ajustes['trimestral'][objetivo.month])
    conocida = [lluvia.iloc[i - 1], lluvia.iloc[i]]
    minima = t_star - sum(conocida)
    mes = lambda f: f"{cfg.MES[f.month - 1].lower()} {f.year}"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1, 1.35]})
    # 1) el total de tres meses: lo que ya cayó y lo que falta
    izquierda = 0
    for valor, etiqueta, color in [(conocida[0], mes(anterior), LLUVIA), (conocida[1], mes(base), LLUVIA)]:
        a1.barh(0, valor, left=izquierda, color=color, alpha=0.85, edgecolor='white', lw=2)
        izquierda += valor
    a1.barh(0, max(minima, 0), left=izquierda, color='none', edgecolor=SECO, lw=1.6, ls='--', hatch='//')
    a1.axvline(t_star, color=SECO, lw=1.5)
    a1.text(t_star, 0.52, f'total para no quedar en sequía: {t_star:.0f} mm', color=SECO, ha='right', fontsize=9)
    a1.text(1, -0.52, f'ya cayó: {dec(sum(conocida), 1)} mm\n({mes(anterior)} y {mes(base)})',
            ha='left', va='top', fontsize=9)
    a1.text(izquierda + max(minima, 0) / 2, 0, f'falta en\n{mes(objetivo)}:\n{minima:.0f} mm',
            ha='center', va='center', fontsize=9, fontweight='bold')
    a1.set_ylim(-1, 1)
    a1.set_yticks([])
    a1.set_xlabel('lluvia acumulada de tres meses (mm)')
    a1.set_title('1. Cuánta lluvia hace falta')

    # 2) qué tan seguido ha llovido menos que eso en ese mes
    historia = gold[(gold['fecha'].dt.month == objetivo.month) & lluvia.notna()].sort_values('precipitacion_mm')
    abajo = historia['precipitacion_mm'] <= minima
    x = np.arange(len(historia))
    a2.bar(x[abajo], historia['precipitacion_mm'][abajo], color=SECO, alpha=0.85, width=0.8,
           label=f'menos de {minima:.0f} mm: {int(abajo.sum())} años')
    a2.bar(x[~abajo], historia['precipitacion_mm'][~abajo], color=GRIS, alpha=0.6, width=0.8,
           label=f'más de {minima:.0f} mm: {int((~abajo).sum())} años')
    a2.axhline(minima, color=SECO, ls='--', lw=1.3)
    a2.set_xticks([])
    a2.set_xlabel(f'los {len(historia)} años con dato, de menos a más lluvia')
    a2.set_ylabel(f'lluvia de {cfg.MES[objetivo.month - 1].lower()} (mm)')
    a2.set_title(f'2. Probabilidad: {int(abajo.sum())} de {len(historia)} años = {100 * abajo.mean():.0f} %')
    a2.legend(frameon=False, loc='upper left', fontsize=9)
    fig.tight_layout()
    return guardar(fig, nombre)


def enso_por_mes(gold, nombre=None):
    """Correlación entre el ONI disponible al cierre del mes y el SPI-3 del mes siguiente, por mes."""
    from scipy.stats import pearsonr
    tabla = gold.dropna(subset=['oni', 'objetivo_spi3'])
    mes_obj = (tabla['fecha'] + pd.offsets.MonthBegin(1)).dt.month
    filas = []
    for m in range(1, 13):
        sub = tabla[mes_obj == m]
        r, p = pearsonr(sub['oni'], sub['objetivo_spi3'])
        filas.append((m, r, p, len(sub)))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.axvspan(min(cfg.MESES_SECA) - 1.5, max(cfg.MESES_SECA) - 0.5, color=GRIS, alpha=0.1)
    ax.text((min(cfg.MESES_SECA) + max(cfg.MESES_SECA)) / 2 - 1, 0.62, 'temporada seca de mitad de año',
            ha='center', fontsize=9, color='#444444')
    for m, r, p, n in filas:
        color = SECO if p < 0.05 / 12 else ('#E3A08F' if p < 0.05 else '#C8C8C8')
        ax.bar(m - 1, r, color=color, width=0.7)
        if p < 0.05:
            ax.text(m - 1, r + (0.03 if r > 0 else -0.03), dec(r), ha='center',
                    va='bottom' if r > 0 else 'top', fontsize=9)
    ax.axhline(0, color='black', lw=0.9)
    ax.set_xticks(range(12))
    ax.set_xticklabels(cfg.MES)
    ax.set_ylim(-0.8, 0.7)
    ax.set_ylabel('correlación ONI y SPI-3\ndel mes siguiente')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SECO, label='significativa con 12 pruebas (p < 0,004)'),
                       Patch(color='#E3A08F', label='significativa solo al 5 %'),
                       Patch(color='#C8C8C8', label='no significativa')],
              frameon=False, fontsize=8.5, loc='lower left')
    ax.set_title('El Niño y la sequía del mes siguiente, según el mes que se pronostica')
    fig.tight_layout()
    return guardar(fig, nombre)


def matriz_pearson(seleccion, entran, nombre=None):
    """Mapa de calor de Pearson: las 19 candidatas, el objetivo y la lluvia del mes siguiente.

    Se muestra solo el triángulo inferior (la matriz es simétrica). Las variables que entran
    al modelo van en negrita.
    """
    from . import feature_selection as fs
    base = seleccion['base']
    datos = {fs.NOMBRES[c]: v[base] for c, v in seleccion['candidatas'].items()}
    datos['OBJETIVO: SPI-3 del mes siguiente'] = seleccion['objetivo'][base]
    datos['Lluvia del mes siguiente (SPI-1)'] = seleccion['mes_nuevo'][base]
    C = pd.DataFrame(datos).corr(method='pearson')        # pares completos de cada combinación
    k = len(C)
    mascara = np.triu(np.ones((k, k), dtype=bool), 1)
    valores = np.where(mascara, np.nan, C.values)

    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    im = ax.imshow(valores, cmap='RdBu_r', vmin=-1, vmax=1)
    for i in range(k):
        for j in range(i + 1):
            v = C.values[i, j]
            ax.text(j, i, dec(v), ha='center', va='center', fontsize=6.3,
                    color='white' if abs(v) > 0.6 else '#222222')
    etiquetas = list(C.columns)
    ax.set_xticks(range(k))
    ax.set_xticklabels(etiquetas, rotation=55, ha='right', fontsize=8.5)
    ax.set_yticks(range(k))
    ax.set_yticklabels(etiquetas, fontsize=8.5)
    nombres_entran = {fs.NOMBRES[c] for c in entran}
    for lista in (ax.get_xticklabels(), ax.get_yticklabels()):
        for etiqueta in lista:
            texto = etiqueta.get_text()
            if texto in nombres_entran:
                etiqueta.set_fontweight('bold')
            if texto.startswith('OBJETIVO') or texto.startswith('Lluvia del mes siguiente'):
                etiqueta.set_color(SECO)
                etiqueta.set_fontweight('bold')
    for borde in (k - 2.5,):
        ax.axhline(borde, color='black', lw=1.2)
    ax.grid(False)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    ax.set_title('Correlación de Pearson entre las variables candidatas, el objetivo y la lluvia del mes '
                 'siguiente (en negrita, las que entran al modelo)', fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.6, label='coeficiente de Pearson (r)')
    fig.tight_layout()
    return guardar(fig, nombre)


def datos_faltantes(diaria, temperatura, oni, tramos, minimo=30, nombre=None):
    """Qué tan completa está cada variable en la ventana de trabajo y dónde están los vacíos."""
    inicio = pd.Timestamp(*cfg.VENTANA_INICIO, 1)
    fin = pd.Timestamp(*cfg.VENTANA_FIN, 1) + pd.offsets.MonthEnd(0)
    dias = pd.date_range(inicio, fin, freq='D')
    anios = list(range(inicio.year, fin.year + 1))
    por_anio = pd.Series(1, index=dias).groupby(dias.year).size()
    dentro = lambda f: (f >= inicio) & (f <= fin)

    def porcentaje(fechas, base):
        conteo = fechas[dentro(fechas)].dt.year.value_counts()
        return [100 * conteo.get(a, 0) / base[a] for a in anios]

    meses = pd.date_range(inicio, fin, freq='MS')
    meses_anio = pd.Series(1, index=meses).groupby(meses.year).size()
    filas = {
        'Lluvia diaria': porcentaje(diaria['fecha'], por_anio),
        'Temperatura máxima': porcentaje(temperatura.dropna(subset=['tmax'])['fecha'], por_anio),
        'Temperatura mínima': porcentaje(temperatura.dropna(subset=['tmin'])['fecha'], por_anio),
        'ONI (El Niño)': porcentaje(oni['fecha'], meses_anio),
    }
    tabla = pd.DataFrame(filas, index=anios).T

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 4.6), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1]})
    im = a1.imshow(tabla.values, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100,
                   extent=[anios[0] - 0.5, anios[-1] + 0.5, len(tabla) - 0.5, -0.5])
    a1.set_yticks(range(len(tabla)))
    a1.set_yticklabels(tabla.index)
    a1.grid(False)
    a1.set_title('Porcentaje de días (o meses) con dato por año, ventana 1996-2026')
    fig.colorbar(im, ax=[a1, a2], label='% con dato', shrink=0.8, pad=0.01)

    largos = tramos[tramos['dias'] >= minimo]
    fraccion = lambda f: f.year + (f.dayofyear - 1) / (366 if f.is_leap_year else 365)
    for _, r in largos.iterrows():
        a, b = pd.Timestamp(r['inicio']), pd.Timestamp(r['fin'])
        a2.barh(0, fraccion(b) - fraccion(a), left=fraccion(a), height=0.6, color=SECO)
    a2.set_yticks([0])
    a2.set_yticklabels([f'vacíos de lluvia\n≥ {minimo} días'])
    a2.set_ylim(-0.6, 0.6)
    a2.grid(False)
    a2.set_xticks(anios[::2])
    a2.set_xticklabels(anios[::2], rotation=90, fontsize=8.5)
    a2.set_xlim(anios[0] - 0.5, anios[-1] + 0.5)
    a2.text(anios[0], 0, f'{len(largos)} tramos, {int(largos["dias"].sum())} días, todos después de 2015',
            va='center', fontsize=9, color='#333333')
    return guardar(fig, nombre)


estilo()
