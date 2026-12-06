# -*- coding: utf-8 -*-
"""Genera data/bronze/manifest_sources.csv leyendo los archivos originales.

Registra de dónde salió cada archivo, qué periodo cubre y su huella digital, para
poder comprobar después que nadie lo cambió.

    python -m src.build_manifest
"""
import hashlib

import pandas as pd

from . import config as cfg

FUENTES = {
    'precipitacion': ('IDEAM', 'Portal DHIME (http://dhime.ideam.gov.co)',
                      'Descarga manual por tramos de años'),
    'precipitacion_vecinas': ('IDEAM', 'Portal DHIME (http://dhime.ideam.gov.co)',
                              'Estaciones vecinas evaluadas para imputación'),
    'temperatura': ('IDEAM', 'Portal DHIME (http://dhime.ideam.gov.co)',
                    'Descarga manual'),
    'enso': ('NOAA', 'Climate Prediction Center, índice ONI',
             'Tabla pública del CPC'),
    'agricultura': ('MADR / DANE', 'Agronet (EVA) y TerriData',
                    'Contexto agrícola del municipio, no entra al modelo'),
}


def huella(ruta, bloques=8192):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for bloque in iter(lambda: f.read(bloques), b''):
            h.update(bloque)
    return h.hexdigest()[:16]


def periodo(ruta):
    """Primer y último dato del archivo, cuando se puede leer."""
    try:
        df = pd.read_csv(ruta)
    except Exception:
        return '', '', ''
    for columna in ('Fecha', 'mes_central'):
        if columna in df.columns:
            fechas = pd.to_datetime(df[columna], errors='coerce').dropna()
            if len(fechas):
                return (fechas.min().strftime('%Y-%m-%d'),
                        fechas.max().strftime('%Y-%m-%d'), str(len(df)))
    return '', '', str(len(df))


def construir(verbose=True):
    filas = []
    for carpeta, (entidad, fuente, nota) in FUENTES.items():
        for ruta in sorted((cfg.BRONZE / carpeta).glob('*')):
            if ruta.name.lower() == 'readme.md':
                continue
            inicio, fin, registros = periodo(ruta)
            filas.append({
                'archivo': f'{carpeta}/{ruta.name}',
                'entidad': entidad,
                'fuente': fuente,
                'variable': carpeta.replace('_', ' '),
                'periodo_inicio': inicio,
                'periodo_fin': fin,
                'registros': registros,
                'tamano_kb': round(ruta.stat().st_size / 1024, 1),
                'sha256_16': huella(ruta),
                'nota': nota,
            })
    manifiesto = pd.DataFrame(filas)
    manifiesto.to_csv(cfg.BRONZE / 'manifest_sources.csv', index=False)
    if verbose:
        print(f'{len(manifiesto)} archivos registrados en '
              f'{(cfg.BRONZE / "manifest_sources.csv").relative_to(cfg.RAIZ)}')
        print(manifiesto[['archivo', 'periodo_inicio', 'periodo_fin', 'registros']].to_string(index=False))
    return manifiesto


if __name__ == '__main__':
    construir()
