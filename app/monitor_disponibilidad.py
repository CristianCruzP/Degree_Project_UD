# -*- coding: utf-8 -*-
"""Mide la disponibilidad del servicio para el criterio del OE5 (>= 95 % en 4 semanas).

Consulta /api/salud cada cierto tiempo, anota cada intento en logs/disponibilidad.csv y
muestra el porcentaje acumulado. Debe correr en una máquina distinta a la del servidor,
porque si el servidor se cae junto con el monitor, la caída no queda registrada.

    python app/monitor_disponibilidad.py --url http://127.0.0.1:5000 --cada 300
    python app/monitor_disponibilidad.py --resumen          # solo calcula el porcentaje
"""
import argparse
import csv
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REGISTRO = Path(__file__).resolve().parents[1] / 'logs' / 'disponibilidad.csv'
META = 95.0


def consultar(url, espera=10):
    inicio = time.time()
    try:
        with urllib.request.urlopen(f'{url}/api/salud', timeout=espera) as r:
            ok = r.status == 200
    except Exception:
        ok = False
    return ok, round(1000 * (time.time() - inicio))


def anotar(ok, ms):
    REGISTRO.parent.mkdir(exist_ok=True)
    nuevo = not REGISTRO.exists()
    with open(REGISTRO, 'a', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(['fecha_hora', 'disponible', 'milisegundos'])
        escritor.writerow([datetime.now().isoformat(timespec='seconds'), int(ok), ms])


def resumen():
    if not REGISTRO.exists():
        return 'Todavía no hay mediciones.'
    with open(REGISTRO, encoding='utf-8') as f:
        filas = list(csv.DictReader(f))
    if not filas:
        return 'Todavía no hay mediciones.'
    arriba = sum(int(r['disponible']) for r in filas)
    pct = 100 * arriba / len(filas)
    estado = 'cumple' if pct >= META else 'NO cumple'
    return (f'{len(filas)} mediciones desde {filas[0]["fecha_hora"]}: '
            f'{pct:.2f} % disponible ({estado} la meta de {META:.0f} %)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:5000')
    parser.add_argument('--cada', type=int, default=300, help='segundos entre consultas')
    parser.add_argument('--resumen', action='store_true')
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    if args.resumen:
        print(resumen())
        return
    print(f'Monitoreando {args.url} cada {args.cada} s. Ctrl+C para detener.')
    while True:
        ok, ms = consultar(args.url)
        anotar(ok, ms)
        print(f'{datetime.now():%Y-%m-%d %H:%M:%S}  {"arriba" if ok else "CAÍDO"}  {ms} ms  |  {resumen()}')
        time.sleep(args.cada)


if __name__ == '__main__':
    main()
