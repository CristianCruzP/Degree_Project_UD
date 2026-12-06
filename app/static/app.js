// Plataforma de alerta de sequía: consulta los servicios de app.py y arma la página.
'use strict';

const MESES = ['ene', 'feb', 'mar', 'abr', 'may', 'jun', 'jul', 'ago', 'sep', 'oct', 'nov', 'dic'];
const UMBRAL = -1;

const $ = (id) => document.getElementById(id);
const num = (v, d = 2) => (v === null || v === undefined) ? 'sin dato'
  : v.toLocaleString('es-CO', { minimumFractionDigits: d, maximumFractionDigits: d });
const signo = (v, d = 2) => (v === null || v === undefined) ? 'sin dato'
  : (v > 0 ? '+' : v < 0 ? '−' : '') + num(Math.abs(v), d);
const mesCorto = (ym) => { const [a, m] = ym.split('-'); return `${MESES[+m - 1]} ${a}`; };
const mayuscula = (t) => t.charAt(0).toUpperCase() + t.slice(1);

async function pedir(ruta) {
  const r = await fetch(ruta);
  if (!r.ok) throw new Error(`${ruta}: ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------- alerta vigente
const TITULOS = {
  alerta: 'Riesgo alto',
  vigilancia: 'Atención',
  normal: 'Sin riesgo',
};
const lista = (id, textos) => $(id).replaceChildren(
  ...textos.map((t) => Object.assign(document.createElement('li'), { textContent: t })));

function pintarEstado(e) {
  $('fuente').textContent = `Aviso para ${e.mes_pronosticado_nombre}, con datos hasta ${e.mes_base_nombre}`;
  const caja = $('alerta');
  caja.dataset.nivel = e.nivel;
  $('pregunta').textContent = `¿Viene un ${e.mes_pronosticado_nombre.split(' ')[0]} seco?`;
  $('nivel').textContent = TITULOS[e.nivel];
  $('titular').textContent = e.agricultor.titular;
  const a = e.agricultor;
  $('probabilidad').hidden = a.probabilidad === null;
  if (a.probabilidad !== null) {
    const pct = Math.round(100 * a.probabilidad);
    const llenos = Math.round(10 * a.probabilidad);
    $('prob-pct').textContent = `${pct} %`;
    $('prob-puntos').replaceChildren(...Array.from({ length: 10 }, (_, k) =>
      Object.assign(document.createElement('span'), { className: k < llenos ? 'punto lleno' : 'punto' })));
  }
  lista('razones', e.agricultor.razones);
  $('nota-datos').hidden = !e.agricultor.nota;
  $('nota-datos').textContent = e.agricultor.nota || '';
  $('alerta-texto').textContent = e.explicacion;

  const m = e.modelo;
  if (m.estado === 'suspendido') {
    $('red-estado').textContent = 'Pronóstico suspendido';
    $('red-estado').className = 'valor-grande suspendida';
    const sinLluvia = m.meses_sin_lluvia.length
      ? ` No hay registro de lluvia para ${m.meses_sin_lluvia.join(', ')}.` : '';
    $('red-detalle').textContent = `${m.motivo}${sinLluvia} Así lo exige el protocolo del proyecto: `
      + 'la plataforma no muestra un pronóstico sin datos suficientes.';
  } else {
    $('red-estado').textContent = `${Math.round(100 * m.probabilidad)} % de probabilidad`;
    $('red-estado').className = 'valor-grande';
    $('red-detalle').textContent = `${m.aviso ? 'Avisa sequía' : 'No avisa sequía'} (aviso desde `
      + `${Math.round(100 * m.umbral)} %). Promedio de ${m.por_red.length} redes.`;
  }
  const p = e.persistencia;
  $('pers-estado').textContent = p.spi3 === null ? 'Sin dato'
    : `${p.aviso ? 'Sequía' : 'Sin sequía'} (SPI-3 ${signo(p.spi3)})`;

  lista('rec-productores', e.recomendaciones.productores);
  lista('rec-distrito', e.recomendaciones.distrito);

  const i = e.indicadores;
  $('indicadores-titulo').textContent = `Indicadores de ${e.mes_base_nombre}`;
  const lecturaSpi = (v) => v === null ? '' : v <= UMBRAL ? 'En sequía' : v < 0 ? 'Algo seco' : 'Normal o húmedo';
  const tarjetas = [
    ['Lluvia del mes', i.lluvia_mm === null ? 'sin dato' : `${num(i.lluvia_mm, 0)} mm`,
      `Lo normal en ${e.mes_base_nombre.split(' ')[0]} es ${num(i.lluvia_normal_mm, 0)} mm`],
    ['SPI-1 (el mes)', signo(i.spi1), lecturaSpi(i.spi1)],
    ['SPI-3 (tres meses)', signo(i.spi3), lecturaSpi(i.spi3)],
    ['ONI (El Niño)', signo(i.oni), `Fase ${i.fase_enso}`],
    ['Días con registro', `${i.dias_registrados} de ${i.dias_del_mes}`, 'Completitud del dato diario'],
  ];
  $('tarjetas').replaceChildren(...tarjetas.map(([etiqueta, cifra, lectura]) => {
    const div = document.createElement('div');
    div.className = 'tarjeta';
    div.innerHTML = '<div class="etiqueta"></div><div class="cifra"></div><div class="lectura"></div>';
    div.children[0].textContent = etiqueta;
    div.children[1].textContent = cifra;
    div.children[2].textContent = lectura;
    return div;
  }));
  $('generado').textContent = `Consultado el ${new Date(e.generado).toLocaleString('es-CO')}`;
}

// ---------------------------------------------------------------- gráfica de líneas en SVG
const NS = 'http://www.w3.org/2000/svg';
function el(nombre, atributos = {}, texto) {
  const n = document.createElementNS(NS, nombre);
  for (const [k, v] of Object.entries(atributos)) n.setAttribute(k, v);
  if (texto !== undefined) n.textContent = texto;
  return n;
}

// fechas: ['YYYY-MM', ...]; series: [{valores, clase}]; puntos: [{i, v, clase, titulo}]
function graficar(contenedor, fechas, series, puntos = []) {
  const ancho = 900, alto = 300, m = { izq: 34, der: 10, arr: 10, aba: 26 };
  const todos = series.flatMap((s) => s.valores).filter((v) => v !== null);
  const yMin = Math.min(-2.5, Math.floor(Math.min(...todos))), yMax = Math.max(2.5, Math.ceil(Math.max(...todos)));
  const x = (i) => m.izq + (i / Math.max(1, fechas.length - 1)) * (ancho - m.izq - m.der);
  const y = (v) => m.arr + (yMax - v) / (yMax - yMin) * (alto - m.arr - m.aba);
  const svg = el('svg', { viewBox: `0 0 ${ancho} ${alto}`, role: 'img' });

  svg.append(el('rect', { class: 'franja', x: m.izq, y: y(UMBRAL), width: ancho - m.izq - m.der, height: y(yMin) - y(UMBRAL) }));
  for (let v = Math.ceil(yMin); v <= yMax; v++) {
    svg.append(el('line', { class: v === 0 ? 'linea-cero' : 'eje', x1: m.izq, x2: ancho - m.der, y1: y(v), y2: y(v), 'stroke-opacity': v === 0 ? 1 : .5 }));
    svg.append(el('text', { x: m.izq - 6, y: y(v) + 4, 'text-anchor': 'end' }, signo(v, 0)));
  }
  svg.append(el('line', { class: 'linea-umbral', x1: m.izq, x2: ancho - m.der, y1: y(UMBRAL), y2: y(UMBRAL) }));

  // marcas de año, espaciadas según el largo de la serie
  const anios = fechas.length / 12, paso = anios > 20 ? 5 : anios > 8 ? 2 : 1;
  fechas.forEach((f, i) => {
    const [a, mes] = f.split('-').map(Number);
    if (mes === 1 && a % paso === 0) svg.append(el('text', { x: x(i), y: alto - 8, 'text-anchor': 'middle' }, a));
  });

  for (const s of series) {
    let d = '', dentro = false;
    s.valores.forEach((v, i) => {
      if (v === null) { dentro = false; return; }
      d += `${dentro ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      dentro = true;
    });
    svg.append(el('path', { class: s.clase, d }));
  }
  for (const p of puntos) {
    const c = el('circle', { class: p.clase, cx: x(p.i), cy: y(p.v), r: 3.5 });
    c.append(el('title', {}, p.titulo));
    svg.append(c);
  }
  // zonas invisibles para leer el valor al pasar el mouse
  const anchoZona = (ancho - m.izq - m.der) / fechas.length;
  fechas.forEach((f, i) => {
    const partes = series.map((s) => `${s.nombre}: ${signo(s.valores[i])}`).join(' · ');
    const zona = el('rect', { x: x(i) - anchoZona / 2, y: m.arr, width: anchoZona, height: alto - m.arr - m.aba, fill: 'transparent' });
    zona.append(el('title', {}, `${mesCorto(f)} · ${partes}`));
    svg.append(zona);
  });
  contenedor.replaceChildren(svg);
}

// ---------------------------------------------------------------- lluvia del último año (barras)
function pintarLluvia(historico) {
  const normales = Array.from({ length: 12 }, (_, m) => {
    const v = historico.filter((d) => +d.fecha.slice(5) === m + 1 && d.lluvia_mm !== null).map((d) => d.lluvia_mm);
    return v.reduce((a, b) => a + b, 0) / v.length;
  });
  const datos = historico.slice(-12).map((d) => ({ ...d, normal: normales[+d.fecha.slice(5) - 1] }));
  const ancho = 900, alto = 280, m = { izq: 62, der: 10, arr: 18, aba: 40 };
  const tope = Math.ceil(Math.max(...datos.map((d) => Math.max(d.lluvia_mm || 0, d.normal))) / 50) * 50;
  const paso = (ancho - m.izq - m.der) / datos.length;
  const y = (v) => m.arr + (1 - v / tope) * (alto - m.arr - m.aba);
  const svg = el('svg', { viewBox: `0 0 ${ancho} ${alto}`, role: 'img', 'aria-label': 'Lluvia mensual del último año' });
  for (let v = 0; v <= tope; v += tope > 300 ? 100 : 50) {
    svg.append(el('line', { class: 'eje', x1: m.izq, x2: ancho - m.der, y1: y(v), y2: y(v), 'stroke-opacity': .6 }));
    svg.append(el('text', { x: m.izq - 6, y: y(v) + 4, 'text-anchor': 'end' }, `${v} mm`));
  }
  datos.forEach((d, i) => {
    const x0 = m.izq + i * paso, centro = x0 + paso / 2, anchoBarra = paso * 0.6;
    const [anio, mes] = d.fecha.split('-').map(Number);
    if (d.lluvia_mm === null) {
      svg.append(el('text', { x: centro, y: y(0) - 6, 'text-anchor': 'middle', class: 'sin-dato' }, 'sin dato'));
    } else {
      const barra = el('rect', { x: centro - anchoBarra / 2, y: y(d.lluvia_mm), width: anchoBarra,
        height: Math.max(1, y(0) - y(d.lluvia_mm)), rx: 3,
        class: d.lluvia_mm < 0.9 * d.normal ? 'barra-baja' : 'barra-normal' });
      barra.append(el('title', {}, `${mesCorto(d.fecha)}: ${num(d.lluvia_mm, 0)} mm (lo normal: ${num(d.normal, 0)} mm)`));
      svg.append(barra);
      svg.append(el('text', { x: centro, y: y(d.lluvia_mm) - 5, 'text-anchor': 'middle', class: 'valor-barra' }, num(d.lluvia_mm, 0)));
    }
    svg.append(el('line', { class: 'raya-normal', x1: centro - anchoBarra / 2 - 4, x2: centro + anchoBarra / 2 + 4, y1: y(d.normal), y2: y(d.normal) }));
    svg.append(el('text', { x: centro, y: alto - 22, 'text-anchor': 'middle' }, MESES[mes - 1]));
    if (mes === 1 || i === 0) svg.append(el('text', { x: centro, y: alto - 8, 'text-anchor': 'middle' }, anio));
  });
  $('grafica-lluvia').replaceChildren(svg);
}

// ---------------------------------------------------------------- histórico
let HISTORICO = [];
function pintarHistorico(anios) {
  const datos = HISTORICO.slice(-anios * 12);
  const fechas = datos.map((d) => d.fecha);
  const valores = datos.map((d) => d.spi3);
  const puntos = datos.flatMap((d, i) => d.spi3 !== null && d.spi3 <= UMBRAL
    ? [{ i, v: d.spi3, clase: 'punto-sequia', titulo: `${mesCorto(d.fecha)}: sequía (SPI-3 ${signo(d.spi3)})` }] : []);
  graficar($('grafica-historico'), fechas, [{ nombre: 'SPI-3', valores, clase: 'serie-spi' }], anios <= 10 ? puntos : []);
  document.querySelectorAll('.segmentos button').forEach((b) => b.classList.toggle('activo', +b.dataset.anios === anios));
}

// ---------------------------------------------------------------- confiabilidad
function pintarMetricas(filas, validacion) {
  const nombres = {
    'Persistencia': 'Regla simple (persistencia)',
    'Compositiva': 'Regla con lluvia reciente',
    'LSTM directa (promedio de redes)': 'LSTM directa (predice el SPI-3)',
    'Climatología (lluvia mínima)': 'Lluvia mínima con la climatología',
    'Conteo de años (lluvia mínima)': 'Lluvia mínima con conteo de años (lo que ve el productor)',
    'LSTM (lluvia mínima)': 'LSTM de lluvia mínima (modelo del proyecto)',
  };
  const destacados = ['Persistencia', 'LSTM (lluvia mínima)', 'Conteo de años (lluvia mínima)'];
  $('tabla-metricas').replaceChildren(...filas.map((f) => {
    const tr = document.createElement('tr');
    if (destacados.includes(f.modelo)) tr.className = 'destacada';
    const celdas = [nombres[f.modelo] || f.modelo, `${num(f.recall, 1)} % (${f.detectadas})`,
      `${num(f.precision, 1)} %`, num(f.f1, 3), num(f.auc, 3)];
    tr.replaceChildren(...celdas.map((t) => Object.assign(document.createElement('td'), { textContent: t })));
    return tr;
  }));
  const pers = filas.find((f) => f.modelo === 'Persistencia');
  const red = filas.find((f) => f.modelo === 'LSTM (lluvia mínima)');
  const directa = filas.find((f) => f.modelo === 'LSTM directa (promedio de redes)');
  const clima = filas.find((f) => f.modelo === 'Climatología (lluvia mínima)');
  const prob = filas.find((f) => f.modelo === 'Conteo de años (lluvia mínima)');
  const deDiez = (pct) => Math.max(1, Math.round(pct / 10));
  const [avisadas, totales] = prob.detectadas.split(' de ');
  $('confianza').textContent = `Probamos este cálculo con ${validacion.length} meses de los últimos años, `
    + 'usando solo la información que existía en cada momento. '
    + `Cuando dijo riesgo alto, la sequía sí llegó en unas ${deDiez(prob.precision)} de cada 10 veces. `
    + `De las ${totales} sequías que hubo en esos meses, avisó ${avisadas} con un mes de anticipación.`;
  $('confianza-detalle').textContent = 'Riesgo alto: 4 o más de cada 10. Atención: entre 2 y 4 de cada 10. '
    + 'Normalmente, cerca de 2 de cada 10 meses terminan en sequía.';
  $('meses-evaluados').textContent = `${validacion.length}`;
  $('nota-honesta').textContent = `La LSTM de lluvia mínima cumple el criterio del proyecto: detecta ${red.detectadas} `
    + `sequías con ${num(red.precision, 1)} % de avisos acertados (F1 ${num(red.f1, 3)} frente a ${num(pers.f1, 3)} de la `
    + `persistencia). La mayor parte de esa mejora viene del cálculo de lluvia mínima: con la climatología, sin red, el F1 `
    + `es ${num(clima.f1, 3)}. La LSTM directa no lo cumple (F1 ${num(directa.f1, 3)}). Al productor se le muestra el `
    + `conteo de años, que es el de mejor resultado (F1 ${num(prob.f1, 3)}).`;
}

// probabilidades (0 a 1) en el tiempo, con el umbral de aviso y los meses secos marcados
function graficarProbabilidad(contenedor, filas) {
  const ancho = 900, alto = 260, m = { izq: 44, der: 10, arr: 10, aba: 26 };
  const x = (i) => m.izq + (i / Math.max(1, filas.length - 1)) * (ancho - m.izq - m.der);
  const y = (v) => m.arr + (1 - v) * (alto - m.arr - m.aba);
  const svg = el('svg', { viewBox: `0 0 ${ancho} ${alto}`, role: 'img' });
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    svg.append(el('line', { class: 'eje', x1: m.izq, x2: ancho - m.der, y1: y(v), y2: y(v), 'stroke-opacity': .5 }));
    svg.append(el('text', { x: m.izq - 6, y: y(v) + 4, 'text-anchor': 'end' }, `${Math.round(100 * v)} %`));
  }
  svg.append(el('line', { class: 'linea-umbral', x1: m.izq, x2: ancho - m.der, y1: y(0.4), y2: y(0.4) }));
  filas.forEach((f, i) => {
    const [a, mes] = f.mes.split('-').map(Number);
    if (mes === 1 && a % 2 === 0) svg.append(el('text', { x: x(i), y: alto - 8, 'text-anchor': 'middle' }, a));
  });
  for (const [clave, clase] of [['probabilidad', 'serie-real'], ['red', 'serie-red']]) {
    const d = filas.map((f, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(f[clave] ?? 0).toFixed(1)}`).join('');
    svg.append(el('path', { class: clase, d }));
  }
  filas.forEach((f, i) => {
    if (!f.sequia_real) return;
    const c = el('circle', { class: 'punto-sequia', cx: x(i), cy: y(f.red), r: 4 });
    c.append(el('title', {}, `${mesCorto(f.mes)}: hubo sequía; la LSTM dijo ${Math.round(100 * f.red)} %`));
    svg.append(c);
  });
  contenedor.replaceChildren(svg);
}

function pintarValidacion(filas) {
  graficarProbabilidad($('grafica-validacion'), filas);

  const select = $('mes-consulta');
  select.replaceChildren(...filas.slice().reverse().map((f) =>
    Object.assign(document.createElement('option'), { value: f.mes, textContent: mayuscula(f.mes_nombre) })));
  const conSequia = filas.filter((f) => f.sequia_real).pop();
  if (conSequia) select.value = conSequia.mes;
  const pct = (v) => v === null ? 'sin dato' : `${Math.round(100 * v)} %`;
  const mostrar = () => {
    const f = filas.find((x) => x.mes === select.value);
    const veredicto = (aviso) => aviso === f.sequia_real
      ? '<span class="etiqueta-acierto acierto">acertó</span>' : '<span class="etiqueta-acierto fallo">falló</span>';
    $('resultado-consulta').innerHTML = `
      <div class="fila">
        <span><strong>Lo que pasó:</strong> ${f.sequia_real ? 'sequía' : 'sin sequía'} (SPI-3 ${signo(f.real)})</span>
      </div>
      <div class="fila">
        <span><strong>LSTM:</strong> ${pct(f.red)}, ${f.aviso_red ? 'avisó' : 'no avisó'}, ${veredicto(f.aviso_red)}</span>
        <span><strong>Conteo de años:</strong> ${pct(f.probabilidad)}, ${f.aviso_probabilidad ? 'avisó' : 'no avisó'}, ${veredicto(f.aviso_probabilidad)}</span>
        <span><strong>Regla simple:</strong> ${f.aviso_persistencia ? 'avisó' : 'no avisó'} (${signo(f.persistencia)}), ${veredicto(f.aviso_persistencia)}</span>
      </div>`;
  };
  select.onchange = mostrar;
  mostrar();
}

// ---------------------------------------------------------------- arranque
async function iniciar() {
  try {
    const [estado, historico, metricas, validacion] = await Promise.all([
      pedir('/api/estado'), pedir('/api/historico'), pedir('/api/metricas'), pedir('/api/validacion')]);
    pintarEstado(estado);
    HISTORICO = historico;
    pintarLluvia(historico);
    pintarHistorico(10);
    document.querySelectorAll('.segmentos button').forEach((b) => b.addEventListener('click', () => pintarHistorico(+b.dataset.anios)));
    pintarMetricas(metricas, validacion);
    pintarValidacion(validacion);
  } catch (err) {
    $('alerta').dataset.nivel = 'suspendido';
    $('nivel').textContent = 'Sin servicio';
    $('titular').textContent = 'No fue posible consultar el aviso';
    lista('razones', ['Intente de nuevo en unos minutos.']);
    $('alerta-texto').textContent = 'Detalle técnico: ' + err.message;
  }
}

iniciar();
