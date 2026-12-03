import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';

const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// ------------------------------------------------------------------ nav + reveal --
const nav = $('#nav');
const onScroll = () => nav.classList.toggle('scrolled', scrollY > 10);
addEventListener('scroll', onScroll, { passive: true }); onScroll();
const rev = new IntersectionObserver(es => es.forEach(e => {
  if (e.isIntersecting) { e.target.classList.add('in'); rev.unobserve(e.target); }
}), { rootMargin: '0px 0px -8% 0px' });
$$('.reveal').forEach((el, i) => { el.style.transitionDelay = `${(i % 5) * 60}ms`; rev.observe(el); });

// ------------------------------------------------------------------ the station --
async function startStation() {
  // canvas text (screen, LCD, name plate) should use the page fonts
  await Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 1500))]);
  let view;
  try {
    const { StationView } = await import('./rig.js');
    view = new StationView($('#rig'), { reducedMotion: reduced });
  } catch (err) {
    console.error(err);
    $('.stage-fallback').hidden = false;
    return;
  }
  window.__station = view;

  const ex = $('#explodeBtn');
  const syncExplode = () => ex.setAttribute('aria-pressed', String(view.explodeTarget > 0.5));

  // scroll tour
  const steps = $$('.step'), stage = $('#station');
  let active = $('.step.active');
  const pick = () => {
    const mid = innerHeight * 0.5;
    let best = steps[0], bd = Infinity;
    for (const s of steps) {
      const r = s.getBoundingClientRect();
      const d = Math.abs((r.top + r.bottom) / 2 - mid);
      if (d < bd) { bd = d; best = s; }
    }
    if (best !== active || !view.view) {
      active?.classList.remove('active');
      best.classList.add('active');
      active = best;
      view.setView(best.dataset.view);
      stage.dataset.view = best.dataset.view;
      syncExplode();
    }
  };
  // measure the steps at most once per frame, not on every scroll event
  let pickRaf = 0;
  const schedulePick = () => { if (!pickRaf) pickRaf = requestAnimationFrame(() => { pickRaf = 0; pick(); }); };
  addEventListener('scroll', schedulePick, { passive: true });
  addEventListener('resize', schedulePick);
  pick();

  // controls
  $$('.seg button').forEach(b => b.addEventListener('click', () => {
    $$('.seg button').forEach(x => x.setAttribute('aria-checked', String(x === b)));
    view.setStyle(b.dataset.style);
  }));
  ex.addEventListener('click', () => { view.setExplode(view.explodeTarget < 0.5); syncExplode(); });
  $('#replayBtn').addEventListener('click', () => view.restartCycle());
  const hint = $('.drag-hint');
  view.controls.addEventListener('start', () => hint.classList.add('gone'), { once: true });

  // live readout, driven by the station's own capture cycle
  const ro = $('.readout'), phase = $('#roPhase'), W = $('#roW'), V = $('#roV'), D = $('#roD');
  const names = { weigh: 'Weighing', capture: 'Capturing 9 views', carve: 'Carving the hull', verdict: 'Density verdict', turn: 'Turntable 72°' };
  view.onState(st => {
    phase.textContent = st.phase === 'verdict' ? 'PASS · 22K band' : names[st.phase];
    ro.classList.toggle('pass', st.phase === 'verdict');
    W.textContent = st.weight > 0.005 ? `${st.weight.toFixed(2)} g` : '—';
    V.textContent = `${st.masks.filter(m => m > 0.99).length} / 9`;
    D.textContent = st.verdict > 0 ? `${(5.51 / 0.3128).toFixed(1)} g/cm³` : '—';
  });
}
startStation();

// ----------------------------------------------------------------- density screen --
// A direct port of src/density.py (assess + nearest_karat) and the karat-mismatch rule
// in web/pipeline.py, so the page gives the same verdict the station does.
const KARAT = { '24K': [19.00, 19.32], '22K': [17.30, 18.00], '18K': [15.20, 16.90], '14K': [12.90, 14.60], '10K': [11.30, 13.00] };
const ORDER = ['24K', '22K', '18K', '14K', '10K'];
function assess(w, v, k, e) {
  const [lo, hi] = KARAT[k];
  const rho = w / v, rhoHigh = w / (v * (1 - e)), rhoLow = w / (v * (1 + e));
  let status, msg;
  if (rhoHigh < lo * 0.9) { status = 'FAIL'; msg = 'Density far below the declared-karat band: likely gold-plated base metal, a hollow piece or a lighter core. Reject or escalate.'; }
  else if (rhoLow > hi * 1.05) { status = 'SUSPICIOUS'; msg = 'Density above the declared-karat band: a denser core (tungsten or lead) or a higher true karat. Investigate.'; }
  else if (rhoLow <= hi && rhoHigh >= lo) { status = 'PASS'; msg = 'Density is consistent with the declared gold. A tungsten core cannot be excluded by density alone; an eddy-current check is recommended for high-value items.'; }
  else { status = 'SUSPICIOUS'; msg = 'Density only marginally consistent with the declared karat. Re-measure or investigate.'; }
  return { rho, rhoLow, rhoHigh, lo, hi, status, msg };
}
function nearestKarat(rho) {
  if (rho > KARAT['24K'][1] + 0.13) return [null, 'denser than pure gold'];
  if (rho < KARAT['10K'][0] - 0.8) return [null, 'well below any gold karat'];
  for (const k of ORDER) { const [lo, hi] = KARAT[k]; if (lo <= rho && rho <= hi) return [k, `consistent with ${k}`]; }
  const mid = k => (KARAT[k][0] + KARAT[k][1]) / 2;
  const k = ORDER.reduce((a, b) => Math.abs(rho - mid(a)) < Math.abs(rho - mid(b)) ? a : b);
  return [k, `closest to ${k}`];
}

const PRESETS = {                     // 0.3128 cm³ = measured volume of real object 01 (22K ring, 5.51 g)
  genuine: { w: 5.51, v: 0.3128, k: '22K' },
  plated: { w: +(8.5 * 0.3128).toFixed(2), v: 0.3128, k: '22K' },
  hollow: { w: 3.9, v: 0.3128, k: '22K' },
  over: { w: 5.51, v: 0.3128, k: '24K' },
  tungsten: { w: +(19.25 * 0.3128).toFixed(2), v: 0.3128, k: '24K' },   // the blind spot: passes on density
};
const inW = $('#inW'), inV = $('#inV'), inK = $('#inK'), inE = $('#inE');
const LO = 7.5, HI = 20.5;
const pct = x => `${((Math.min(HI, Math.max(LO, x)) - LO) / (HI - LO)) * 100}%`;
$('#refs').innerHTML = [['Brass', 8.5], ['Silver', 10.49], ['14K', 13.75], ['18K', 16.05], ['22K', 17.65], ['Gold / W', 19.3]]
  .map(([n, d]) => `<span style="left:${pct(d)}"><b>${d.toFixed(d % 1 ? 2 : 1).replace(/0$/, '')}</b>${n}</span>`).join('');

function updateCalc() {
  const w = parseFloat(inW.value), v = parseFloat(inV.value), k = inK.value, e = parseInt(inE.value, 10) / 100;
  $('#errOut').textContent = `${Math.round(e * 100)}%`;
  if (!(w > 0) || !(v > 0)) return;
  const a = assess(w, v, k, e);
  const [estK, estNote] = nearestKarat(a.rho);
  let status = a.status, text = { PASS: `Consistent with declared ${k}`, FAIL: 'Far below the declared band', SUSPICIOUS: 'Outside the declared band' }[a.status];
  let msg = a.msg;
  if (!(a.lo <= a.rho && a.rho <= a.hi)) {
    if (estK && estK !== k) {
      const within = status === 'PASS';
      if (within) status = 'CHECK';
      text = `Matches ${estK}, not the declared ${k}`;
      msg = `Measured density ${a.rho.toFixed(1)} g/cm³ matches ${estK}, not the declared ${k}. ` + (within
        ? `It is still inside the ${k} band once the volume uncertainty is counted, so re-weigh, re-scan or confirm the declared karat before accepting.`
        : msg);
    }
    else if (!estK) msg = `Measured density ${a.rho.toFixed(1)} g/cm³ is ${estNote}. ` + msg;
  }
  $('#rhoVal').textContent = a.rho.toFixed(2);
  const badge = $('#badge');
  badge.textContent = status;
  badge.className = 'badge ' + ({ PASS: 'ok', CHECK: 'warn', SUSPICIOUS: 'warn', FAIL: 'bad' }[status]);
  $('#statusText').textContent = text;
  $('#calcMsg').textContent = msg;
  const band = $('#band'); band.style.left = pct(a.lo); band.style.width = `calc(${pct(a.hi)} - ${pct(a.lo)})`;
  const eb = $('#errBar'); eb.style.left = pct(a.rhoLow); eb.style.width = `calc(${pct(a.rhoHigh)} - ${pct(a.rhoLow)})`;
  $('#mark').style.left = pct(a.rho);
}
[inW, inV, inK, inE].forEach(el => el.addEventListener('input', () => { $$('.presets button').forEach(b => b.classList.remove('active')); updateCalc(); }));
$$('.presets button').forEach(b => b.addEventListener('click', () => {
  const p = PRESETS[b.dataset.preset];
  inW.value = p.w; inV.value = p.v; inK.value = p.k;
  $$('.presets button').forEach(x => x.classList.toggle('active', x === b));
  updateCalc();
}));
updateCalc();

// ---------------------------------------------------------------- results chart --
// Leave-one-object-out volume error of the shipped model (runs/regressor/stats_real_capture.json)
const LOO = [
  ['01', 'Ring', 5.51, 2.9], ['02', 'Ring', 6.05, 25.6], ['03', 'Ring', 4.93, 8.6], ['04', 'Ring', 5.26, 1.9],
  ['05', 'Bangle', 14.34, 11.7], ['06', 'Bangle', 11.61, 2.4], ['07', 'Bangle', 15.27, 6.9], ['08', 'Bangle', 12.2, 3.3],
  ['09', 'Nugget', 7.54, 29.2], ['10', 'Bar', 5, 18.4], ['11', 'Coin', 5, 15.4], ['12', 'Coin', 8, 3.6],
];
const MEDIAN = 7.75;
function drawChart() {
  const body = $('#chartBody'), tip = $('#chartTip');
  const W = Math.max(300, body.clientWidth), rowH = 30, bar = 14, padL = 112, padR = 54, padT = 26, padB = 30;
  const rows = [...LOO].sort((a, b) => b[3] - a[3]);
  const H = padT + rows.length * rowH + padB, max = 35;
  const x = v => padL + (v / max) * (W - padL - padR);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart of leave-one-object-out volume error for 12 real objects; median 7.75 percent">`;
  for (const t of [0, 10, 20, 30]) {
    s += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${padT - 8}" y2="${H - padB + 4}"/>`;
    s += `<g class="axis"><text x="${x(t)}" y="${H - 8}" text-anchor="middle">${t}%</text></g>`;
  }
  s += `<line class="med" x1="${x(MEDIAN)}" x2="${x(MEDIAN)}" y1="${padT - 12}" y2="${H - padB + 4}"/>`;
  s += `<text class="med-lab" x="${x(MEDIAN) + 6}" y="${padT - 12}">median ${MEDIAN}%</text>`;
  rows.forEach((r, i) => {
    const y = padT + i * rowH + (rowH - bar) / 2, x0 = x(0), x1 = Math.max(x(r[3]), x0 + 4);
    const rr = 4;
    s += `<text class="lab" x="${padL - 12}" y="${y + bar / 2 + 4}" text-anchor="end">${r[0]} · ${r[1]}</text>`;
    s += `<path class="bar" data-i="${i}" d="M${x0},${y} H${x1 - rr} Q${x1},${y} ${x1},${y + rr} V${y + bar - rr} Q${x1},${y + bar} ${x1 - rr},${y + bar} H${x0} Z"/>`;
    s += `<text class="val" x="${x1 + 8}" y="${y + bar / 2 + 4}">${r[3].toFixed(1)}%</text>`;
    s += `<rect class="hit" data-i="${i}" x="0" y="${padT + i * rowH}" width="${W}" height="${rowH}"/>`;
  });
  s += '</svg>';
  body.innerHTML = s;
  const bars = $$('.bar', body);
  $$('.hit', body).forEach(h => {
    const i = +h.dataset.i, r = rows[i];
    h.addEventListener('pointerenter', () => {
      body.classList.add('hovering'); bars[i].classList.add('on');
      tip.hidden = false;
      tip.innerHTML = `Object ${r[0]} · ${r[1]}, ${r[2]} g<br><b>${r[3].toFixed(1)}%</b> volume error`;
      const bb = bars[i].getBoundingClientRect(), cb = $('#lcoChart').getBoundingClientRect();
      tip.style.left = `${bb.right - cb.left}px`; tip.style.top = `${bb.top - cb.top}px`;
    });
    h.addEventListener('pointerleave', () => { body.classList.remove('hovering'); bars[i].classList.remove('on'); tip.hidden = true; });
  });
}
$('#chartTable tbody').innerHTML = LOO.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]} g</td><td>${r[3].toFixed(1)}%</td></tr>`).join('');
drawChart();
let chartRaf; addEventListener('resize', () => { cancelAnimationFrame(chartRaf); chartRaf = requestAnimationFrame(drawChart); });

// ----------------------------------------------------------------- real hull viewer --
// Object 04's visual hull, carved from 7 phone photos (positions in cm, board frame z-up).
function startHull() {
  const canvas = $('#hull');
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
  catch { return; }
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(renderer), 0.04).texture;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd8ccb4, 0.8));
  const dl = new THREE.DirectionalLight(0xffffff, 1.6); dl.position.set(2, 4, 3); scene.add(dl);
  const cam = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
  cam.position.set(2.6, 2.4, 3.6);
  const ctl = new OrbitControls(cam, canvas);
  ctl.enableDamping = true; ctl.enablePan = false; ctl.enableZoom = false;
  ctl.autoRotate = !reduced; ctl.autoRotateSpeed = 1.4;
  const size = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  };
  size(); addEventListener('resize', size);
  fetch('assets/data/hull_04.bin').then(r => r.arrayBuffer()).then(buf => {
    const [nv, nf] = new Uint32Array(buf, 0, 2);
    const pos = new Float32Array(buf, 8, nv * 3);
    const idx = new Uint32Array(buf, 8 + nv * 12, nf * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.rotateX(-Math.PI / 2);
    g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, new THREE.MeshPhysicalMaterial({ color: 0xffc35a, metalness: 1, roughness: 0.3, clearcoat: 0.2, side: THREE.DoubleSide }));
    mesh.material.envMapIntensity = 1.5;
    scene.add(mesh);
    const floor = new THREE.Mesh(new THREE.CircleGeometry(1.8, 64), new THREE.MeshBasicMaterial({ color: 0x3a2c12, transparent: true, opacity: 0.08 }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.57; scene.add(floor);
  });
  let vis = false;
  new IntersectionObserver(([e]) => { vis = e.isIntersecting; }).observe(canvas);
  // ≤ ~75 fps: on 120-144 Hz screens, rendering every vsync starves page scrolling
  let last = 0;
  const loop = t => {
    requestAnimationFrame(loop);
    if (!vis || t - last < 1000 / 75) return;
    last = t; ctl.update(); renderer.render(scene, cam);
  };
  requestAnimationFrame(loop);
}
const hullObs = new IntersectionObserver(([e]) => { if (e.isIntersecting) { hullObs.disconnect(); startHull(); } }, { rootMargin: '300px' });
hullObs.observe($('#hull'));
