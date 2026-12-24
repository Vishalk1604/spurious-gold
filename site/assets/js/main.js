import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';
import { screen } from './density.js';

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
  const ok = w > 0 && v > 0;
  $('.calc').classList.toggle('empty', !ok);
  inW.setAttribute('aria-invalid', String(!(w > 0))); inV.setAttribute('aria-invalid', String(!(v > 0)));
  if (!ok) {                        // never leave the previous verdict on screen for a blank or zero input
    $('#rhoVal').textContent = '—';
    $('#badge').textContent = 'NO READING'; $('#badge').className = 'badge none';
    $('#statusText').textContent = '';
    $('#calcMsg').textContent = `Enter a ${w > 0 ? 'volume' : 'weight'} above zero to screen the piece.`;
    return;
  }
  const a = screen(w, v, k, e);
  $('#rhoVal').textContent = a.rho.toFixed(2);
  const badge = $('#badge');
  badge.textContent = a.status;
  badge.className = 'badge ' + ({ PASS: 'ok', CHECK: 'warn', SUSPICIOUS: 'warn', FAIL: 'bad' }[a.status]);
  $('#statusText').textContent = a.text;
  $('#calcMsg').textContent = a.msg;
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
  ['01', 'Ring', 5.51, 4.5], ['02', 'Ring', 6.05, 9.1], ['03', 'Ring', 4.93, 14.0], ['04', 'Ring', 5.26, 9.5],
  ['05', 'Bangle', 14.34, 12.7], ['06', 'Bangle', 11.61, 5.9], ['07', 'Bangle', 15.27, 14.9], ['08', 'Bangle', 12.2, 0.9],
  ['09', 'Nugget', 7.54, 6.6], ['10', 'Bar', 5, 28.2], ['11', 'Coin', 5, 3.6], ['12', 'Coin', 8, 14.1],
];
const MEDIAN = 9.3;
function drawChart() {
  const body = $('#chartBody'), tip = $('#chartTip');
  const W = Math.max(300, body.clientWidth), rowH = 30, bar = 14, padL = 112, padR = 54, padT = 26, padB = 30;
  const rows = [...LOO].sort((a, b) => b[3] - a[3]);
  const H = padT + rows.length * rowH + padB, max = 35;
  const x = v => padL + (v / max) * (W - padL - padR);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart of leave-one-object-out volume error for 12 real objects; median 9.3 percent">`;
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
// Object 12 as src/recon/site_model.py packs it (positions in cm, board frame z-up).
function startHull() {
  const canvas = $('#hull');
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); }
  catch { return; }
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(renderer), 0.04).texture;
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd8ccb4, 0.7));
  const dl = new THREE.DirectionalLight(0xffffff, 0.9); dl.position.set(2, 4, 3); scene.add(dl);
  const cam = new THREE.PerspectiveCamera(32, 1, 0.01, 50);
  cam.position.set(1.1, 2.9, 2.5);
  const ctl = new OrbitControls(cam, canvas);
  ctl.enableDamping = true; ctl.enablePan = false; ctl.enableZoom = false;
  ctl.maxPolarAngle = 1.5;                     // the underside was never photographed
  ctl.autoRotate = !reduced; ctl.autoRotateSpeed = 1.4;
  const size = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  };
  size(); addEventListener('resize', size);
  // coin_12.bin: u32 vertex, triangle and textured-triangle counts, u8 rim colour, f32 min[3] and
  // step[3], u16 positions, u16 indices. coin_12.jpg: the photo from above.
  const bin = fetch('assets/data/coin_12.bin').then(r => { if (!r.ok) throw new Error(`model: HTTP ${r.status}`); return r.arrayBuffer(); });
  Promise.all([bin, new THREE.TextureLoader().loadAsync('assets/data/coin_12.jpg')]).then(([buf, map]) => {
    const [nv, nf, nTop] = new Uint32Array(buf, 0, 3);
    const gold = new Uint8Array(buf, 16, 3), box = new Float32Array(buf, 20, 6);
    const q = new Uint16Array(buf, 44, nv * 3), atIdx = 44 + ((nv * 6 + 3) & ~3);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(q, (x, i) => box[i % 3] + x * box[3 + i % 3]), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(Float32Array.from({ length: nv * 2 }, (_, i) => q[(i >> 1) * 3 + i % 2] / 65535), 2));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(buf, atIdx, nf * 3), 1));
    g.addGroup(0, nTop * 3, 0); g.addGroup(nTop * 3, (nf - nTop) * 3, 1);
    g.rotateX(-Math.PI / 2);
    g.computeVertexNormals();
    map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 8;
    const top = new THREE.MeshStandardMaterial({ map, metalness: 0.3, roughness: 0.4, envMapIntensity: 0.7 });
    const rim = new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(...[...gold].map(x => x / 255), THREE.SRGBColorSpace), metalness: 1, roughness: 0.32 });
    scene.add(new THREE.Mesh(g, [top, rim]));
    const sc = document.createElement('canvas'); sc.width = sc.height = 128;
    const cx = sc.getContext('2d'), fade = cx.createRadialGradient(64, 64, 36, 64, 64, 64);
    fade.addColorStop(0, 'rgba(58,44,18,.42)'); fade.addColorStop(1, 'rgba(58,44,18,0)');
    cx.fillStyle = fade; cx.fillRect(0, 0, 128, 128);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(3.4, 3.4), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(sc), transparent: true }));
    floor.rotation.x = -Math.PI / 2; floor.position.y = -0.02; scene.add(floor);
  }).catch(err => {
    console.error(err);
    $('.hull-stage').classList.add('failed');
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
