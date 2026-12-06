# -*- coding: utf-8 -*-
"""Plataforma web de alerta temprana de sequía (prototipo del OE5).

Una sola página que consulta cinco servicios. Todo sale de los archivos que deja
`python run_pipeline.py`: si el pipeline se vuelve a correr con datos nuevos, la página
se actualiza sin tocar este código.

    python app/app.py                  # abre http://127.0.0.1:5000

Servicios:
    /api/estado       alerta vigente, indicadores del último mes y recomendaciones
    /api/historico    SPI-3 y lluvia mes a mes, 1996 a 2026
    /api/metricas     tabla comparativa de modelos (fase 05)
    /api/validacion   lo que el sistema habría dicho en cada mes de evaluación
    /api/salud        respuesta corta para medir la disponibilidad del servicio
"""
import argparse
import sys
from pathlib import Path

from flask import Flask, jsonify, send_from_directory

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import forecast_service as servicio  # noqa: E402

ESTATICOS = Path(__file__).resolve().parent / 'static'
app = Flask(__name__, static_folder=str(ESTATICOS), static_url_path='/static')
app.json.ensure_ascii = False


@app.get('/')
def inicio():
    servicio.registrar_uso('/')
    return send_from_directory(ESTATICOS, 'index.html')


@app.get('/api/estado')
def estado():
    return jsonify(servicio.estado_actual())


@app.get('/api/historico')
def historico():
    return jsonify(servicio.historico())


@app.get('/api/metricas')
def metricas():
    return jsonify(servicio.metricas())


@app.get('/api/validacion')
def validacion():
    return jsonify(servicio.validacion())


@app.get('/api/salud')
def salud():
    return jsonify(servicio.salud())


@app.errorhandler(Exception)
def error(e):
    # La página nunca debe mostrar un pronóstico a medias: si algo falla, lo dice.
    codigo = getattr(e, 'code', 500)
    return jsonify({'error': str(e) if codigo != 500 else 'Error interno del servicio'}), codigo


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plataforma web de alerta de sequía')
    parser.add_argument('--puerto', type=int, default=5000)
    parser.add_argument('--publico', action='store_true',
                        help='escuchar en todas las interfaces (solo en el servidor de despliegue)')
    args = parser.parse_args()
    app.run(host='0.0.0.0' if args.publico else '127.0.0.1', port=args.puerto, debug=False)
