// Lumina capture station — a detailed, live 3D model of the hardware.
// World units are millimetres inside `root` (scaled by MM for the renderer).
// Every number the station shows (weight, density, band, verdict) comes from STATION below,
// which holds the measured pipeline output for real object 01 (22K ring, 5.51 g).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';

export const STATION = {
  object: '01', kind: '22K ring', weight: 5.51, karat: '22K',
  volume: 0.3128,                 // cm^3, pipeline re-scan of object 01 (true 0.3096)
  band: [17.30, 18.00],           // src/density.py KARAT_DENSITY['22K']
  status: 'PASS',                 // PASS_WITH_CAVEAT in the pipeline
};
STATION.density = STATION.weight / STATION.volume;

const MM = 0.01;
const DECK = 40;                  // top of the plinth
const A = 335, B = 520;           // dome frame: horizontal / vertical semi-axes (Ø700 × ~600 mm)
const BOARD_Y = 76.6;
const TARGET = new THREE.Vector3(0, BOARD_Y + 2, 0);
const Y = new THREE.Vector3(0, 1, 0);
const CROWN_R = 62;
const CAM_SCALE = 1.45;          // product-scale machine-vision cameras
const T_END = Math.acos(CROWN_R / A);

// ------------------------------------------------------------------ textures --
function canvasTex(w, h, draw, { repeat = [1, 1], srgb = true } = {}) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(repeat[0], repeat[1]);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}
const knurlTex = canvasTex(512, 8, (g, w, h) => {
  g.fillStyle = '#808080'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 128; i++) {
    const x = (i + 0.5) * w / 128;
    const gr = g.createLinearGradient(x - 2, 0, x + 2, 0);
    gr.addColorStop(0, '#606060'); gr.addColorStop(0.5, '#ffffff'); gr.addColorStop(1, '#606060');
    g.fillStyle = gr; g.fillRect(x - 2, 0, 4, h);
  }
}, { srgb: false });
const brushedTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#7a7a7a'; g.fillRect(0, 0, w, h);
  for (let i = 0; i < 1400; i++) {
    const y = Math.random() * h, l = 20 + Math.random() * 140, x = Math.random() * w;
    g.strokeStyle = `rgba(${Math.random() < 0.5 ? '255,255,255' : '0,0,0'},${0.05 + Math.random() * 0.08})`;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + l, y); g.stroke();
  }
}, { srgb: false, repeat: [2, 2] });
const blobTex = canvasTex(256, 256, (g, w, h) => {
  const gr = g.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w / 2);
  gr.addColorStop(0, 'rgba(40,32,20,0.42)'); gr.addColorStop(0.55, 'rgba(40,32,20,0.16)');
  gr.addColorStop(1, 'rgba(40,32,20,0)');
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
});
blobTex.wrapS = blobTex.wrapT = THREE.ClampToEdgeWrapping;

// ----------------------------------------------------------------- materials --
const M = {
  porcelain: new THREE.MeshPhysicalMaterial({ color: 0xf2efe8, roughness: 0.42, clearcoat: 0.35, clearcoatRoughness: 0.35 }),
  porcelainDark: new THREE.MeshPhysicalMaterial({ color: 0xe4dfd4, roughness: 0.5, clearcoat: 0.2 }),
  alu: new THREE.MeshStandardMaterial({ color: 0xcfd2d6, metalness: 1, roughness: 0.3, roughnessMap: brushedTex }),
  aluDark: new THREE.MeshStandardMaterial({ color: 0x9a9ea5, metalness: 1, roughness: 0.38 }),
  brass: new THREE.MeshStandardMaterial({ color: 0xd2a04c, metalness: 1, roughness: 0.28 }),
  brassKnurl: new THREE.MeshStandardMaterial({ color: 0xd2a04c, metalness: 1, roughness: 0.32, bumpMap: knurlTex, bumpScale: 2.2 }),
  anod: new THREE.MeshStandardMaterial({ color: 0x1b1c20, metalness: 0.55, roughness: 0.42 }),
  anodKnurl: new THREE.MeshStandardMaterial({ color: 0x1b1c20, metalness: 0.5, roughness: 0.5, bumpMap: knurlTex, bumpScale: 2.5 }),
  rubber: new THREE.MeshStandardMaterial({ color: 0x2a2a2c, roughness: 0.92 }),
  cable: new THREE.MeshStandardMaterial({ color: 0x222326, roughness: 0.6, metalness: 0.1 }),
  slot: new THREE.MeshStandardMaterial({ color: 0x2b2a28, roughness: 0.8 }),
  graphite: new THREE.MeshPhysicalMaterial({ color: 0x232427, roughness: 0.35, metalness: 0.4, clearcoat: 0.6 }),
  steel: new THREE.MeshStandardMaterial({ color: 0xdadcdf, metalness: 1, roughness: 0.22, roughnessMap: brushedTex }),
  paper: new THREE.MeshStandardMaterial({ color: 0xfbfaf6, roughness: 0.9 }),
  gold: new THREE.MeshPhysicalMaterial({ color: 0xffc35a, metalness: 1, roughness: 0.16, clearcoat: 0.3 }),
  glass: new THREE.MeshPhysicalMaterial({ color: 0x0b0d12, metalness: 0.2, roughness: 0.04, clearcoat: 1,
    iridescence: 0.7, iridescenceIOR: 1.6, emissive: 0xfff2d8, emissiveIntensity: 0 }),
  diffuser: new THREE.MeshPhysicalMaterial({ color: 0xfbf9f4, roughness: 0.95, emissive: 0xfff6e6,
    emissiveIntensity: 0.22, side: THREE.DoubleSide, transparent: true, opacity: 0.94 }),
  led: new THREE.MeshBasicMaterial({ color: 0xfff1d0, toneMapped: false }),
  ledGreen: new THREE.MeshBasicMaterial({ color: 0x3fcf7a, toneMapped: false }),
  ledAmber: new THREE.MeshBasicMaterial({ color: 0xffb340, toneMapped: false }),
};
for (const k of ['alu', 'aluDark', 'brass', 'brassKnurl', 'steel']) M[k].envMapIntensity = 1.15;
M.gold.envMapIntensity = 1.6;
// lenses do not share one material: each flashes on its own
const lensGlass = () => M.glass.clone();

// ------------------------------------------------------------------ builders --
const ALL = [];
function put(parent, geom, mat, { pos, rot, cast = true, recv = true, tag } = {}) {
  const m = new THREE.Mesh(geom, mat);
  if (pos) m.position.set(pos[0], pos[1], pos[2]);
  if (rot) m.rotation.set(rot[0], rot[1], rot[2]);
  m.castShadow = cast; m.receiveShadow = recv;
  if (tag) m.userData.tag = tag;
  parent.add(m); ALL.push(m);
  return m;
}
const cyl = (r, h, seg = 40, r2 = r) => new THREE.CylinderGeometry(r, r2, h, seg);
const rbox = (w, h, d, r, s = 3) => new RoundedBoxGeometry(w, h, d, s, Math.min(r, w / 2, h / 2, d / 2) * 0.999);
function lathe(pts, seg = 96) {
  return new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(r, y)), seg);
}
function rod(parent, a, b, r, mat, seg = 20) {
  const d = b.clone().sub(a), len = d.length();
  const m = put(parent, cyl(r, len, seg), mat);
  m.position.copy(a).add(b).multiplyScalar(0.5);
  m.quaternion.setFromUnitVectors(Y, d.normalize());
  return m;
}
// a point given in an object's local frame, expressed in its parent's frame
function local(obj, x, y, z) { obj.updateMatrix(); return new THREE.Vector3(x, y, z).applyMatrix4(obj.matrix); }
function tube(parent, pts, r, mat, seg = 120) {
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const m = put(parent, new THREE.TubeGeometry(curve, seg, r, 14, false), mat, { recv: false });
  if (mat === M.cable) m.userData.noFocus = true;
  return m;
}
// a point on the dome frame meridian at azimuth phi (from +Z toward +X), parameter t
function ribPoint(phi, t, grow = 0) {
  const a = A + grow, b = B + grow;
  const xr = a * Math.cos(t);
  return new THREE.Vector3(xr * Math.sin(phi), DECK + b * Math.sin(t), xr * Math.cos(phi));
}
// outward unit normal of the frame ellipsoid at (phi, t)
function ribNormal(phi, t) {
  const nr = Math.cos(t) / A, ny = Math.sin(t) / B;
  return new THREE.Vector3(nr * Math.sin(phi), ny, nr * Math.cos(phi)).normalize();
}

// a machine-vision camera; lens looks along +Z, body behind the origin
function camera(parent) {
  const g = new THREE.Group();
  g.scale.setScalar(CAM_SCALE);
  parent.add(g);
  put(g, rbox(36, 36, 44, 3.2), M.anod, { pos: [0, 0, -22] });
  put(g, rbox(33, 33, 3, 1.4), M.alu, { pos: [0, 0, -45.2] });                      // rear plate
  for (const s of [-1, 1]) {                                                        // side grooves
    for (const z of [-34, -26, -18]) put(g, rbox(0.8, 26, 2.2, 0.35), M.slot, { pos: [s * 18.1, 0, z] });
  }
  for (const [x, y] of [[-13, 13], [13, 13], [-13, -13], [13, -13]])               // rear screws
    put(g, cyl(1.3, 1.2, 12), M.aluDark, { pos: [x, y, -46.9], rot: [Math.PI / 2, 0, 0] });
  put(g, cyl(5.2, 7, 24), M.aluDark, { pos: [5, -4, -50], rot: [Math.PI / 2, 0, 0] });   // connector
  put(g, cyl(4.2, 3, 24), M.anod, { pos: [5, -4, -55], rot: [Math.PI / 2, 0, 0] });
  put(g, new THREE.SphereGeometry(1.3, 12, 8), M.ledGreen, { pos: [-9, 9, -46.8], cast: false });
  put(g, rbox(30, 3, 40, 1), M.alu, { pos: [0, -19.6, -22] });                       // base plate
  put(g, cyl(5, 3.5, 24), M.aluDark, { pos: [0, -22.8, -22] });                     // 1/4" mount boss
  // lens stack
  const L = (r, len, z0, mat, seg = 48) => put(g, cyl(r, len, seg), mat, { pos: [0, 0, z0 + len / 2], rot: [Math.PI / 2, 0, 0] });
  L(15, 4, 0, M.alu);
  L(14, 24, 4, M.anod);
  L(15.6, 8, 8, M.anodKnurl, 64);
  L(15.2, 3.6, 19, M.alu);
  L(16.2, 4.5, 27, M.anod);
  put(g, new THREE.TorusGeometry(12.6, 0.9, 10, 48), M.alu, { pos: [0, 0, 31.4] });
  const glass = put(g, cyl(12, 0.8, 48), lensGlass(), { pos: [0, 0, 31.2], rot: [Math.PI / 2, 0, 0], cast: false });
  put(g, rbox(1.2, 1.2, 1.6, 0.3), M.paper, { pos: [0, 15.4, 20.8], cast: false }); // index mark
  for (const a of [Math.PI * 0.25, Math.PI * 0.75])                                  // focus lock screws
    put(g, cyl(1.8, 4, 16), M.brass, { pos: [Math.cos(a) * 17.2, Math.sin(a) * 17.2, 12], rot: [0, 0, a - Math.PI / 2] });
  g.userData.glass = glass;
  g.userData.connector = new THREE.Vector3(5, -4, -57);
  return g;
}

// clamp block with a brass knurled knob, seated on a rib
function ribClamp(parent, p, n, along) {
  const g = new THREE.Group();
  g.position.copy(p);
  const m = new THREE.Matrix4().makeBasis(along, n, along.clone().cross(n));
  g.quaternion.setFromRotationMatrix(m);
  parent.add(g);
  put(g, rbox(30, 22, 24, 2.5), M.alu, { pos: [0, 0, 0] });
  put(g, cyl(6.5, 9, 48), M.brassKnurl, { pos: [0, 0, 16.5], rot: [Math.PI / 2, 0, 0] });
  put(g, cyl(4.2, 2, 32), M.brass, { pos: [0, 0, 22] , rot: [Math.PI / 2, 0, 0] });
  for (const x of [-10, 10]) put(g, cyl(1.4, 1, 12), M.aluDark, { pos: [x, 11.2, 6] });
  return g;
}

// ------------------------------------------------------------------- station --
export function buildStation() {
  const root = new THREE.Group();
  root.scale.setScalar(MM);
  // aim a camera at the board: lookAt works in world units, the model in millimetres
  const aim = c => { root.updateMatrixWorld(true); c.lookAt(root.localToWorld(TARGET.clone())); };
  const G = {};
  for (const k of ['base', 'upper', 'frame', 'shell', 'nadir', 'ring45', 'ringLow', 'table', 'scale', 'gpu', 'monitor', 'desk'])
    G[k] = new THREE.Group();
  root.add(G.base, G.upper, G.shell, G.ringLow, G.table, G.scale, G.gpu, G.monitor, G.desk);
  G.upper.add(G.frame, G.nadir, G.ring45);

  // ---- plinth ---------------------------------------------------------------
  put(G.base, lathe([[0, 6], [338, 6], [346, 8], [350, 12], [350, 30], [347, 35], [342, 37],
    [342, 38], [338, 40], [0, 40]], 160), M.porcelain);
  put(G.base, lathe([[341, 20.6], [351, 20.6], [351, 22.4], [341, 22.4]], 160), M.slot, { cast: false }); // groove
  put(G.base, lathe([[0, 40], [318, 40], [318, 41.2], [0, 41.2]], 160), M.porcelainDark, { cast: false }); // deck
  for (let i = 0; i < 6; i++) {
    const a = i / 6 * Math.PI * 2 + Math.PI / 6;
    put(G.base, cyl(16, 6, 32), M.rubber, { pos: [Math.sin(a) * 300, 3, Math.cos(a) * 300] });
  }
  for (let i = 0; i < 36; i++) {                                                   // deck screw circle
    const a = i / 36 * Math.PI * 2;
    put(G.base, cyl(1.7, 1, 12), M.aluDark, { pos: [Math.sin(a) * 328, 40.6, Math.cos(a) * 328], cast: false });
  }
  for (let i = 0; i < 5; i++) {                                                    // 72° index marks on the deck
    const a = i / 5 * Math.PI * 2;
    put(G.base, rbox(3, 0.8, 16, 0.3), M.brass, { pos: [Math.sin(a) * 146, 41.4, Math.cos(a) * 146], rot: [0, a, 0], cast: false });
  }
  // name plate + status LED on the front of the plinth
  const plate = new THREE.Group(); plate.position.set(0, 22, 350.5); G.base.add(plate);
  put(plate, rbox(120, 16, 3, 1.5), M.brass);
  const engr = canvasTex(512, 64, (g, w, h) => {
    g.fillStyle = '#c49445'; g.fillRect(0, 0, w, h);
    g.font = '600 34px "Instrument Serif", Georgia, serif'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillStyle = 'rgba(70,45,10,0.85)'; g.fillText('L U M I N A', w / 2, h / 2 + 2);
  });
  put(plate, new THREE.PlaneGeometry(112, 14), new THREE.MeshStandardMaterial({ map: engr, metalness: 0.9, roughness: 0.35 }),
    { pos: [0, 0, 1.6], cast: false });
  put(G.base, new THREE.SphereGeometry(2.2, 16, 10), M.ledGreen, { pos: [82, 22, 348.8], cast: false });
  put(G.base, new THREE.TorusGeometry(3.4, 0.7, 8, 24), M.alu, { pos: [82, 22, 349.2], cast: false });

  // ---- dome frame -------------------------------------------------------------
  const PHI = [Math.PI / 4, 3 * Math.PI / 4, 5 * Math.PI / 4, 7 * Math.PI / 4];
  put(G.frame, new THREE.TorusGeometry(A, 6, 16, 200), M.alu, { pos: [0, DECK + 6, 0], rot: [Math.PI / 2, 0, 0] });
  for (const phi of PHI) {
    const pts = [];
    for (let i = 0; i <= 48; i++) pts.push(ribPoint(phi, (i / 48) * T_END));
    tube(G.frame, pts, 7, M.alu, 96).castShadow = true;
    // foot block on the deck
    const fp = ribPoint(phi, 0);
    const fb = put(G.frame, rbox(34, 16, 26, 3), M.alu, { pos: [fp.x, DECK + 8, fp.z] });
    fb.rotation.y = phi;
    for (const s of [-1, 1]) {
      const off = new THREE.Vector3(Math.cos(phi), 0, -Math.sin(phi)).multiplyScalar(s * 11);
      put(G.frame, cyl(1.8, 1.2, 12), M.aluDark, { pos: [fp.x + off.x, DECK + 16.6, fp.z + off.z] });
    }
  }
  // crown: ring + plate + four screws, carries the nadir camera
  const CY = DECK + B * Math.sin(T_END);
  put(G.frame, new THREE.TorusGeometry(CROWN_R, 7, 16, 96), M.alu, { pos: [0, CY, 0], rot: [Math.PI / 2, 0, 0] });
  put(G.frame, lathe([[0, CY + 4], [84, CY + 4], [88, CY + 7], [88, CY + 13], [84, CY + 16], [0, CY + 16]], 96), M.porcelain);
  put(G.frame, lathe([[0, CY + 16], [40, CY + 16], [40, CY + 18], [0, CY + 18]], 64), M.brass);
  for (let i = 0; i < 4; i++) {
    const a = i * Math.PI / 2 + Math.PI / 4;
    put(G.frame, cyl(2.4, 1.6, 16), M.aluDark, { pos: [Math.sin(a) * 70, CY + 16.6, Math.cos(a) * 70] });
  }

  // ---- diffuser shell (the back of the dome) + LED edge strips -----------------
  const shellPhi0 = Math.PI * 0.62, shellPhi1 = Math.PI * 1.38;
  {
    const nu = 72, nv = 36, grow = 16, pos = [], idx = [], uv = [];
    for (let j = 0; j <= nv; j++) {
      const t = (j / nv) * (T_END + 0.02);
      for (let i = 0; i <= nu; i++) {
        const phi = shellPhi0 + (i / nu) * (shellPhi1 - shellPhi0);
        const p = ribPoint(phi, t, grow);
        pos.push(p.x, p.y, p.z); uv.push(i / nu, j / nv);
      }
    }
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i, b = a + 1, c = a + nu + 1, d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx); geo.computeVertexNormals();
    put(G.shell, geo, M.diffuser, { cast: false });
    for (const phi of [shellPhi0 + 0.012, shellPhi1 - 0.012]) {
      const pts = [];
      for (let i = 0; i <= 40; i++) pts.push(ribPoint(phi, (i / 40) * T_END, 9));
      tube(G.shell, pts, 3.2, M.led, 80);
      const back = [];
      for (let i = 0; i <= 40; i++) back.push(ribPoint(phi, (i / 40) * T_END, 13));
      tube(G.shell, back, 5, M.porcelainDark, 80);
    }
    const hem = [];                                                                // bottom bezel of the shell
    for (let i = 0; i <= 60; i++) hem.push(ribPoint(shellPhi0 + (i / 60) * (shellPhi1 - shellPhi0), 0.01, 16));
    tube(G.shell, hem, 5, M.porcelainDark, 80);
  }

  const cams = [];
  // ---- nadir camera -------------------------------------------------------------
  {
    const c = camera(G.nadir);
    c.position.set(0, CY - 84, 0);
    aim(c);
    const foot = local(c, -9, 9, -46.8);
    rod(G.nadir, new THREE.Vector3(foot.x, CY + 4, foot.z), foot, 4, M.alu);
    put(G.nadir, rbox(16, 12, 16, 2), M.alu, { pos: [foot.x, CY - 6, foot.z] });
    put(G.nadir, cyl(5.5, 8, 48), M.brassKnurl, { pos: [foot.x - 12, CY - 6, foot.z], rot: [0, 0, Math.PI / 2] });
    cams.push({ cam: c, ring: 'nadir', el: 90, az: 0 });
  }
  // ---- 45° ring on the four ribs -------------------------------------------------
  for (const phi of PHI) {
    let t = 0.3;                                                                   // solve elevation = 45° from TARGET
    for (let k = 0; k < 40; k++) {
      const p = ribPoint(phi, t);
      const f = (p.y - TARGET.y) - A * Math.cos(t);
      t -= f / (B * Math.cos(t) + A * Math.sin(t));
    }
    const rp = ribPoint(phi, t), n = ribNormal(phi, t);
    const along = ribPoint(phi, t + 0.01).sub(rp).normalize();
    ribClamp(G.ring45, rp.clone().addScaledVector(n, -2), n.clone().negate(), along);
    const toT = TARGET.clone().sub(rp).normalize();
    const cp = rp.clone().addScaledVector(toT, 118);
    const c = camera(G.ring45);
    c.position.copy(cp); aim(c);
    rod(G.ring45, rp.clone().addScaledVector(n, -10), local(c, 0, -24, -22), 4.2, M.alu);
    cams.push({ cam: c, ring: '45', el: 45, az: phi });
    c.userData.rib = { phi, t };
  }
  // ---- low ring (~20°) on posts from the deck --------------------------------------
  for (let i = 0; i < 4; i++) {
    const phi = Math.PI / 3 + i * Math.PI / 2;
    const sub = new THREE.Group(); G.ringLow.add(sub);
    sub.userData.dir = new THREE.Vector3(Math.sin(phi), 0, Math.cos(phi));
    const R = 262, el = 20 * Math.PI / 180;
    const cp = new THREE.Vector3(Math.sin(phi) * R, TARGET.y + R * Math.tan(el), Math.cos(phi) * R);
    const base = new THREE.Vector3(Math.sin(phi) * (R + 30), DECK, Math.cos(phi) * (R + 30));
    put(sub, lathe([[0, DECK], [18, DECK], [18, DECK + 3], [15, DECK + 5], [0, DECK + 5]], 48), M.brass, { pos: [base.x, 0, base.z] });
    for (let k = 0; k < 3; k++) {
      const a = k / 3 * Math.PI * 2;
      put(sub, cyl(1.4, 1, 12), M.aluDark, { pos: [base.x + Math.sin(a) * 12, DECK + 5.4, base.z + Math.cos(a) * 12] });
    }
    const HY = cp.y - 58;                                                              // tilt head height
    rod(sub, new THREE.Vector3(base.x, DECK + 5, base.z), new THREE.Vector3(base.x, HY, base.z), 5, M.alu);
    put(sub, rbox(22, 14, 22, 2), M.alu, { pos: [base.x, HY, base.z] });                 // tilt head
    const knob = put(sub, cyl(6, 9, 48), M.brassKnurl, { pos: [base.x, HY, base.z] });
    knob.quaternion.setFromUnitVectors(Y, new THREE.Vector3(Math.cos(phi), 0, -Math.sin(phi)));
    knob.position.addScaledVector(new THREE.Vector3(Math.cos(phi), 0, -Math.sin(phi)), 15);
    const c = camera(sub);
    c.position.copy(cp); aim(c);
    rod(sub, new THREE.Vector3(base.x, HY + 6, base.z), local(c, 0, -24, -22), 3.6, M.alu);
    cams.push({ cam: c, ring: 'low', el: 20, az: phi });
    // cable: connector -> down the post -> into the deck
    const cn = c.userData.connector, con = local(c, cn.x, cn.y, cn.z);
    const out = sub.userData.dir.clone().multiplyScalar(14);
    tube(sub, [con, con.clone().add(out).add(new THREE.Vector3(0, -6, 0)),
      new THREE.Vector3(base.x, HY - 20, base.z).add(out),
      new THREE.Vector3(base.x, DECK + 30, base.z).add(out),
      new THREE.Vector3(base.x, DECK + 8, base.z).add(out.clone().multiplyScalar(0.7)),
      new THREE.Vector3(base.x, DECK + 1, base.z).add(out.clone().multiplyScalar(0.5))], 2.4, M.cable, 60);
  }
  // cables for the upper cameras run along the ribs, with clips, into the rib feet
  for (const { cam, ring } of cams) {
    if (ring === 'low') continue;
    const cn = cam.userData.connector, con = local(cam, cn.x, cn.y, cn.z);
    let phi, t0;
    if (ring === 'nadir') { phi = PHI[0]; t0 = T_END - 0.02; } else { phi = cam.userData.rib.phi; t0 = cam.userData.rib.t - 0.05; }
    const parent = ring === 'nadir' ? G.nadir : G.ring45;
    const pts = [con, ring === 'nadir' ? con.clone().add(new THREE.Vector3(0, 18, 0)) : local(cam, 5, -4, -72)];
    for (let i = 0; i <= 14; i++) {
      const tt = t0 * (1 - i / 14) + 0.02 * (i / 14);
      const off = ring === 'nadir' ? 11 : -11;                                     // nadir on the outside, 45° inside
      pts.push(ribPoint(phi, tt).addScaledVector(ribNormal(phi, tt), off)
        .add(new THREE.Vector3(Math.cos(phi), 0, -Math.sin(phi)).multiplyScalar(ring === 'nadir' ? 0 : 6)));
    }
    tube(parent, pts, 2.4, M.cable, 160);
  }
  for (const phi of PHI) for (const tt of [0.35, 0.75, 1.1]) {                      // cable clips
    if (tt > T_END - 0.05) continue;
    const p = ribPoint(phi, tt), n = ribNormal(phi, tt);
    const along = ribPoint(phi, tt + 0.01).sub(p).normalize();
    const g = new THREE.Group(); g.position.copy(p);
    g.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(along.clone().cross(n), n, along));
    G.frame.add(g);
    put(g, new THREE.TorusGeometry(9.6, 1.5, 8, 24, Math.PI * 1.6), M.anod, { rot: [0, 0, Math.PI * 0.7] });
  }

  // ---- turntable, ChArUco board and the gold item ----------------------------------
  const tt = G.table;
  put(tt, lathe([[0, DECK + 1], [124, DECK + 1], [129, DECK + 3], [130, DECK + 6], [130, DECK + 24],
    [128, DECK + 27], [124, DECK + 28], [0, DECK + 28]], 128), M.porcelain);
  put(tt, lathe([[0, DECK + 28], [120, DECK + 28], [120, DECK + 31], [0, DECK + 31]], 96), M.anod, { cast: false }); // bearing gap
  const platter = new THREE.Group(); tt.add(platter);
  put(platter, lathe([[0, DECK + 31], [132, DECK + 31], [135, DECK + 32.5], [135, DECK + 35], [133, DECK + 36.4],
    [0, DECK + 36.4]], 128), M.porcelain);
  for (let i = 0; i < 72; i++) {                                                   // 5° graduations on the rim
    const a = i / 72 * Math.PI * 2, major = i % 14.4 < 1;
    put(platter, rbox(0.9, major ? 2.4 : 1.4, 0.6, 0.2), major ? M.brass : M.slot,
      { pos: [Math.sin(a) * 135.25, DECK + 33.6, Math.cos(a) * 135.25], rot: [0, a, 0], cast: false });
  }
  put(tt, new THREE.SphereGeometry(1.8, 12, 8), M.ledAmber, { pos: [0, DECK + 16, 130.6], cast: false });
  const boardTex = new THREE.TextureLoader().load('assets/img/charuco.png');
  boardTex.colorSpace = THREE.SRGBColorSpace; boardTex.anisotropy = 8;
  put(platter, new THREE.BoxGeometry(206, 0.6, 156), M.paper, { pos: [0, BOARD_Y - 0.4, 0] });
  put(platter, new THREE.PlaneGeometry(169.4, 121), new THREE.MeshStandardMaterial({ map: boardTex, roughness: 0.85 }),
    { pos: [0, BOARD_Y + 0.01, 0], rot: [-Math.PI / 2, 0, 0], cast: false });
  // the item: a 22K signet ring lying on the board
  const item = new THREE.Group(); item.position.set(0, BOARD_Y + 1.7, 0); platter.add(item);
  put(item, new THREE.TorusGeometry(10, 1.7, 32, 96), M.gold, { rot: [Math.PI / 2, 0, 0] });
  put(item, rbox(9, 3.4, 7, 1.5), M.gold, { pos: [0, 0, 11.2] });
  put(item, rbox(7, 0.6, 5, 0.5), M.brass, { pos: [0, 1.75, 11.2], cast: false });
  G.platter = platter;

  // ---- weighing scale -------------------------------------------------------------
  const sc = G.scale; sc.position.set(470, 0, 250); sc.rotation.y = -0.18;
  for (const [x, z] of [[-62, -82], [62, -82], [-62, 82], [62, 82]]) put(sc, cyl(7, 4, 24), M.rubber, { pos: [x, 2, z] });
  put(sc, rbox(160, 30, 204, 9), M.porcelain, { pos: [0, 19, 0] });
  put(sc, rbox(150, 3, 194, 1.5), M.slot, { pos: [0, 4.6, 0], cast: false });
  put(sc, cyl(9, 6, 24), M.aluDark, { pos: [0, 37, -22] });
  put(sc, rbox(140, 4.5, 140, 2.2), M.steel, { pos: [0, 41.5, -22] });
  put(sc, rbox(128, 0.6, 128, 0.3), M.aluDark, { pos: [0, 43.9, -22], cast: false });
  const lcdBox = put(sc, rbox(98, 2, 30, 2), M.graphite, { pos: [-16, 34.6, 72] });
  const lcd = canvasTex(512, 160, () => {});
  const lcdMesh = put(sc, new THREE.PlaneGeometry(92, 26), new THREE.MeshBasicMaterial({ map: lcd, toneMapped: false }),
    { pos: [-16, 35.65, 72], rot: [-Math.PI / 2, 0, 0], cast: false });
  for (const [x, z] of [[49, 64], [66, 64], [49, 81], [66, 81]]) {
    put(sc, cyl(5.6, 2.4, 32), M.porcelainDark, { pos: [x, 35, z] });
    put(sc, new THREE.TorusGeometry(5.8, 0.5, 8, 32), M.aluDark, { pos: [x, 34.2, z], rot: [Math.PI / 2, 0, 0], cast: false });
  }
  put(sc, new THREE.SphereGeometry(1.4, 12, 8), M.ledGreen, { pos: [-62, 35, 60], cast: false });
  // the item's twin sits on the pan in the story: weight first, then the dome

  // ---- GPU box ----------------------------------------------------------------------
  const gb = G.gpu; gb.position.set(540, 0, -20); gb.rotation.y = -0.12;
  for (const [x, z] of [[-80, -80], [80, -80], [-80, 80], [80, 80]]) put(gb, cyl(8, 4, 24), M.rubber, { pos: [x, 2, z] });
  put(gb, rbox(200, 58, 200, 12, 4), M.porcelain, { pos: [0, 33, 0] });
  put(gb, rbox(203, 2.4, 203, 12, 4), M.brass, { pos: [0, 50, 0], cast: false });
  const front = 100.2;
  put(gb, cyl(7, 2.4, 40), M.porcelainDark, { pos: [70, 30, front], rot: [Math.PI / 2, 0, 0] });
  put(gb, new THREE.TorusGeometry(8.6, 0.9, 10, 40), M.led, { pos: [70, 30, front + 0.4], cast: false });
  for (const x of [-70, -52]) {
    put(gb, rbox(13, 5.5, 2, 0.8), M.slot, { pos: [x, 30, front], cast: false });
    put(gb, rbox(10, 1.6, 2.4, 0.3), M.alu, { pos: [x, 30.6, front + 0.2], cast: false });
  }
  put(gb, cyl(2.6, 2, 20), M.slot, { pos: [-34, 30, front], rot: [Math.PI / 2, 0, 0], cast: false });
  put(gb, rbox(9, 4, 2, 0.8), M.slot, { pos: [-20, 30, front], cast: false });
  const vent = new THREE.InstancedMesh(rbox(3.2, 30, 3, 1.4), M.slot, 26);
  for (let i = 0; i < 13; i++) for (const s of [-1, 1]) {
    const m4 = new THREE.Matrix4().makeTranslation(s * 100.6, 31, -66 + i * 11);
    vent.setMatrixAt(i * 2 + (s > 0 ? 1 : 0), m4);
  }
  gb.add(vent); ALL.push(vent);
  const topVent = new THREE.InstancedMesh(new THREE.CylinderGeometry(2.2, 2.2, 1, 12), M.slot, 121);
  let vi = 0;
  for (let i = 0; i < 11; i++) for (let j = 0; j < 11; j++) {
    topVent.setMatrixAt(vi++, new THREE.Matrix4().makeTranslation(-50 + i * 10, 61.6, -50 + j * 10));
  }
  gb.add(topVent); ALL.push(topVent);

  // ---- monitor --------------------------------------------------------------------
  const mo = G.monitor; mo.position.set(585, 0, -300); mo.rotation.y = -0.32;
  put(mo, rbox(190, 10, 130, 5), M.alu, { pos: [0, 5, 10] });
  put(mo, rbox(44, 230, 16, 7), M.alu, { pos: [0, 120, -28] });
  put(mo, cyl(9, 54, 32), M.aluDark, { pos: [0, 228, -18], rot: [0, 0, Math.PI / 2] });
  const scr = new THREE.Group(); scr.position.set(0, 258, -6); scr.rotation.x = -0.06; mo.add(scr);
  put(scr, rbox(440, 270, 16, 9, 4), M.graphite, { pos: [0, 0, 0] });
  const screenTex = canvasTex(1100, 660, () => {});
  put(scr, new THREE.PlaneGeometry(424, 254), new THREE.MeshBasicMaterial({ map: screenTex, toneMapped: false }),
    { pos: [0, 2, 8.1], cast: false });
  put(scr, new THREE.SphereGeometry(1.5, 12, 8), M.ledGreen, { pos: [196, -130, 8.2], cast: false });

  // ---- desk cables: dome -> GPU box, scale -> GPU box, GPU box -> monitor -------------
  const P = (x, y, z) => new THREE.Vector3(x, y, z);
  const at = (grp, x, y, z) => { grp.updateMatrixWorld(true); return grp.localToWorld(P(x, y, z)).divideScalar(1); };
  root.updateMatrixWorld(true);
  const toRoot = (grp, x, y, z) => root.worldToLocal(grp.localToWorld(P(x, y, z)));
  const gbBack = toRoot(gb, -40, 24, -100), gbBack2 = toRoot(gb, -10, 24, -100), gbBack3 = toRoot(gb, 20, 24, -100);
  tube(G.desk, [P(240, 18, -246), P(300, 6, -280), P(380, 5, -250), gbBack.clone().add(P(-20, -18, -40)), gbBack.clone().add(P(0, -6, -14)), gbBack], 4, M.cable, 120);
  const scBack = toRoot(sc, 30, 18, -102);
  tube(G.desk, [scBack, scBack.clone().add(P(10, -12, -20)), P(560, 4, 40), gbBack2.clone().add(P(40, -18, 60)), toRoot(gb, -10, 4, 110), toRoot(gb, -10, 2, 60)], 2.4, M.cable, 120);
  const moIn = toRoot(mo, 0, 20, -38);
  tube(G.desk, [gbBack3, gbBack3.clone().add(P(10, -14, -40)), moIn.clone().add(P(-10, -14, 40)), moIn.clone().add(P(0, -12, 0)), moIn], 3.2, M.cable, 120);

  // ---- grounding: soft contact shadows -------------------------------------------------
  const blob = (x, z, w, d, rot = 0) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, d), new THREE.MeshBasicMaterial({ map: blobTex, transparent: true, depthWrite: false }));
    m.rotation.set(-Math.PI / 2, 0, rot); m.position.set(x, 0.3, z); m.renderOrder = -1;
    m.userData.noInk = true;   // floor shading only: kept out of the ink edge pass
    root.add(m); return m;
  };
  blob(0, 0, 900, 900);
  blob(sc.position.x, sc.position.z, 260, 300, -sc.rotation.y);
  blob(gb.position.x, gb.position.z, 300, 300);
  blob(mo.position.x, mo.position.z, 280, 220, -mo.rotation.y);

  for (const k of Object.keys(G)) G[k].userData.tag = k;
  return { root, G, cams, lcd, screenTex, item };
}

// ------------------------------------------------------------------ screens --
function drawLCD(tex, grams, state) {
  const g = tex.image.getContext('2d'), w = tex.image.width, h = tex.image.height;
  g.fillStyle = '#bccbb4'; g.fillRect(0, 0, w, h);
  const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, 'rgba(255,255,255,0.25)'); gr.addColorStop(1, 'rgba(0,0,0,0.08)');
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
  g.fillStyle = 'rgba(30,40,28,0.92)';
  g.font = '700 98px "JetBrains Mono", ui-monospace, monospace'; g.textAlign = 'right'; g.textBaseline = 'middle';
  g.fillText(grams.toFixed(2), w - 92, h / 2 + 6);
  g.font = '700 46px "JetBrains Mono", ui-monospace, monospace'; g.fillText('g', w - 36, h / 2 + 20);
  g.font = '600 22px "JetBrains Mono", ui-monospace, monospace'; g.textAlign = 'left';
  g.fillStyle = state === 'stable' ? 'rgba(30,40,28,0.9)' : 'rgba(30,40,28,0.22)';
  g.fillText('● STABLE', 24, 30);
  tex.needsUpdate = true;
}

// mask tile: the ring's silhouette as that camera sees it (annulus foreshortened by elevation)
function drawMask(g, x, y, s, el, az, alpha) {
  g.save(); g.beginPath(); g.rect(x, y, s, s); g.clip();
  g.fillStyle = '#07080a'; g.fillRect(x, y, s, s);
  g.globalAlpha = alpha;
  const cx = x + s / 2, cy = y + s / 2, R = s * 0.3, r = R * 0.84, k = Math.sin(el * Math.PI / 180);
  const thick = s * 0.035 * Math.cos(el * Math.PI / 180);
  g.translate(cx, cy);
  g.fillStyle = '#f4f1ea';
  g.beginPath(); g.ellipse(0, thick, R, R * k, 0, 0, Math.PI * 2); g.fill();
  g.beginPath(); g.ellipse(0, -thick * 0.2, R, R * k, 0, 0, Math.PI * 2); g.fill();
  // signet head, rotated by the camera's azimuth
  const hx = Math.sin(-az) * (R + s * 0.02), hy = Math.cos(-az) * (R + s * 0.02) * k;
  g.beginPath(); g.ellipse(hx, hy, s * 0.07, s * 0.06 * Math.max(k, 0.45), 0, 0, Math.PI * 2); g.fill();
  if (k > 0.2) {
    g.fillStyle = '#07080a';
    g.beginPath(); g.ellipse(0, thick * 0.4, r, r * k * 0.98, 0, 0, Math.PI * 2); g.fill();
  }
  g.restore();
}

function drawScreen(tex, cams, st) {
  const g = tex.image.getContext('2d'), W = tex.image.width, H = tex.image.height;
  g.fillStyle = '#0d0e10'; g.fillRect(0, 0, W, H);
  g.fillStyle = '#16171a'; g.fillRect(0, 0, W, 58);
  g.font = '600 24px "Instrument Serif", Georgia, serif'; g.fillStyle = '#e9c77b'; g.textBaseline = 'middle';
  g.fillText('LUMINA', 28, 30);
  g.font = '500 17px Inter, system-ui, sans-serif'; g.fillStyle = '#8f8a80';
  g.fillText('Capture  ·  Segment  ·  Carve  ·  Screen', 150, 30);
  const phaseName = { weigh: 'Weighing', capture: 'Capturing 9 views', carve: 'Carving visual hull', verdict: 'Verdict', turn: 'Indexing turntable 72°' }[st.phase];
  g.textAlign = 'right'; g.fillStyle = st.phase === 'verdict' ? '#5ad08a' : '#e9c77b';
  g.fillText(phaseName, W - 28, 30); g.textAlign = 'left';
  // 3x3 mask grid
  const s = 150, gx = 28, gy = 80, gap = 12;
  const order = [...cams.filter(c => c.ring === 'nadir'), ...cams.filter(c => c.ring === '45'), ...cams.filter(c => c.ring === 'low')];
  order.forEach((c, i) => {
    const x = gx + (i % 3) * (s + gap), y = gy + Math.floor(i / 3) * (s + gap);
    const a = Math.max(0, Math.min(1, st.masks[i] ?? 0));
    drawMask(g, x, y, s, c.el, c.az, a);
    g.strokeStyle = a > 0.99 ? 'rgba(233,199,123,0.55)' : 'rgba(255,255,255,0.08)'; g.lineWidth = 2;
    g.strokeRect(x + 1, y + 1, s - 2, s - 2);
    g.font = '500 13px "JetBrains Mono", monospace'; g.fillStyle = 'rgba(255,255,255,0.45)';
    g.fillText(c.ring === 'nadir' ? 'NADIR' : c.ring === '45' ? `45° · ${i}` : `20° · ${i}`, x + 8, y + 16);
  });
  // right panel
  const px = gx + 3 * (s + gap) + 18, pw = W - px - 28;
  g.fillStyle = '#141518'; g.fillRect(px, gy, pw, 3 * s + 2 * gap);
  g.font = '500 16px Inter, system-ui, sans-serif'; g.fillStyle = '#8f8a80';
  const row = (label, val, y, col = '#f1ede4') => {
    g.fillStyle = '#8f8a80'; g.fillText(label, px + 22, y);
    g.textAlign = 'right'; g.fillStyle = col; g.font = '600 20px "JetBrains Mono", monospace';
    g.fillText(val, px + pw - 22, y); g.textAlign = 'left'; g.font = '500 16px Inter, system-ui, sans-serif';
  };
  row('Weight', st.weight > 0.005 ? `${st.weight.toFixed(2)} g` : '—', gy + 34);
  row('Views', `${Math.round(st.masks.reduce((a, b) => a + (b > 0.99 ? 1 : 0), 0))} / 9`, gy + 70);
  row('Hull', st.carve > 0 ? `${Math.round(st.carve * 100)}%` : '—', gy + 106);
  row('Volume', st.carve >= 1 ? `${STATION.volume.toFixed(3)} cm³` : '—', gy + 142);
  // carve progress
  g.fillStyle = '#25262a'; g.fillRect(px + 22, gy + 162, pw - 44, 6);
  g.fillStyle = '#e9c77b'; g.fillRect(px + 22, gy + 162, (pw - 44) * Math.min(1, st.carve), 6);
  // density card
  const cy = gy + 196;
  g.fillStyle = '#1b1c20'; g.fillRect(px + 16, cy, pw - 32, 252);
  g.fillStyle = '#8f8a80'; g.fillText('Density', px + 34, cy + 30);
  g.font = '600 56px "JetBrains Mono", monospace';
  g.fillStyle = st.verdict > 0 ? '#f6f1e6' : '#3a3b40';
  g.fillText(st.verdict > 0 ? STATION.density.toFixed(1) : '––.–', px + 32, cy + 92);
  g.font = '500 20px Inter, system-ui, sans-serif'; g.fillStyle = '#8f8a80'; g.fillText('g/cm³', px + 200, cy + 92);
  // band bar: 15.5 .. 19.5
  const bx = px + 34, bw = pw - 68, by = cy + 130, lo = 15.5, hi = 19.5;
  const X = v => bx + (v - lo) / (hi - lo) * bw;
  g.fillStyle = '#2a2b30'; g.fillRect(bx, by, bw, 10);
  g.fillStyle = 'rgba(90,208,138,0.55)'; g.fillRect(X(STATION.band[0]), by, X(STATION.band[1]) - X(STATION.band[0]), 10);
  if (st.verdict > 0) {
    g.fillStyle = '#f6f1e6'; const mx = X(STATION.density);
    g.beginPath(); g.moveTo(mx, by - 4); g.lineTo(mx - 7, by - 16); g.lineTo(mx + 7, by - 16); g.fill();
  }
  g.font = '500 14px "JetBrains Mono", monospace'; g.fillStyle = '#6d6a63';
  g.fillText('22K band 17.30–18.00', bx, by + 32);
  g.globalAlpha = Math.max(0, st.verdict);
  g.font = '700 34px Inter, system-ui, sans-serif'; g.fillStyle = '#5ad08a';
  g.fillText('✓ PASS · 22K', px + 32, cy + 216);
  g.globalAlpha = 1;
  g.font = '500 14px Inter, system-ui, sans-serif'; g.fillStyle = '#6d6a63';
  g.fillText('Real object 01 · 22K ring · 5.51 g (re-scan)', gx, H - 22);
  tex.needsUpdate = true;
}

// ------------------------------------------------------------------- post: ink + focus --
const QUAD_VS = `varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;
const QUAD_FS = `
precision highp float;
varying vec2 vUv;
uniform sampler2D tNormal; uniform sampler2D tDepth; uniform sampler2D tMask;
uniform vec2 px; uniform float ink; uniform float focus; uniform float time;
uniform vec3 inkColor; uniform vec3 focusColor; uniform float near; uniform float far;
float lin(float d){ float z = d * 2.0 - 1.0; return (2.0 * near * far) / (far + near - z * (far - near)); }
void main(){
  float edge = 0.0;
  if (ink > 0.001) {
    vec3 n0 = texture2D(tNormal, vUv).xyz;
    float d0 = lin(texture2D(tDepth, vUv).x);
    for (int i = 0; i < 4; i++) {
      vec2 o = (i == 0) ? vec2(px.x, 0.0) : (i == 1) ? vec2(-px.x, 0.0) : (i == 2) ? vec2(0.0, px.y) : vec2(0.0, -px.y);
      vec3 n1 = texture2D(tNormal, vUv + o).xyz;
      float d1 = lin(texture2D(tDepth, vUv + o).x);
      edge = max(edge, smoothstep(0.18, 0.42, length(n1 - n0)));
      edge = max(edge, smoothstep(0.012, 0.03, abs(d1 - d0) / max(d0, 1e-3)));
    }
  }
  float m0 = texture2D(tMask, vUv).r;
  float dil = 0.0, glow = 0.0;
  if (focus > 0.001) {
    for (int i = 0; i < 16; i++) {
      float a = float(i) / 16.0 * 6.2831853;
      vec2 dir = vec2(cos(a), sin(a));
      dil = max(dil, texture2D(tMask, vUv + dir * px * 2.5).r);
      glow += texture2D(tMask, vUv + dir * px * 9.0).r;
    }
    glow /= 16.0;
  }
  float ring = clamp(dil - m0, 0.0, 1.0) * focus;
  float halo = clamp(glow - m0, 0.0, 1.0) * focus * (0.28 + 0.12 * sin(time * 2.2));
  float aInk = edge * ink * 0.92;
  vec3 col = inkColor; float a = aInk;
  float aF = max(ring * 0.95, halo);
  col = mix(col, focusColor, aF / max(a + aF, 1e-4));
  a = 1.0 - (1.0 - a) * (1.0 - aF);
  gl_FragColor = vec4(col * a, a);
}`;

// ------------------------------------------------------------------- the viewer --
export class StationView {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.reduced = reducedMotion;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping; r.toneMappingExposure = 1.05;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap;
    // the key light never moves, so the shadow map only changes when a caster does (platter
    // turn, explode, style swap): re-render it then, not on every frame
    r.shadowMap.autoUpdate = false; this.shadowDirty = true;
    r.setClearColor(0x000000, 0);

    const scene = this.scene = new THREE.Scene();
    const pm = new THREE.PMREMGenerator(r);
    scene.environment = pm.fromScene(new RoomEnvironment(r), 0.04).texture;

    this.camera = new THREE.PerspectiveCamera(28, 1, 0.1, 200);
    const S = this.station = buildStation();
    scene.add(S.root);
    scene.add(new THREE.HemisphereLight(0xfffaf0, 0xd9d0bf, 0.7));
    const key = this.key = new THREE.DirectionalLight(0xfff6e8, 2.4);
    key.position.set(-5, 11, 7); key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -8, right: 10, top: 9, bottom: -7, near: 1, far: 30 });
    key.shadow.bias = -0.0004; key.shadow.normalBias = 0.02; key.shadow.radius = 4;
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xe8eeff, 0.6); fill.position.set(8, 5, -4); scene.add(fill);
    this.domeLight = new THREE.PointLight(0xfff4e0, 6, 9, 2); this.domeLight.position.set(0, 4.2, -0.6); scene.add(this.domeLight);
    this.flash = new THREE.PointLight(0xffffff, 0, 6, 2); this.flash.position.set(0, 1.6, 0); scene.add(this.flash);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ opacity: 0.13 }));
    ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; ground.userData.noInk = true; scene.add(ground);

    const ctl = this.controls = new OrbitControls(this.camera, canvas);
    ctl.enableDamping = true; ctl.dampingFactor = 0.07; ctl.enablePan = false;
    ctl.minDistance = 2.2; ctl.maxDistance = 26; ctl.maxPolarAngle = Math.PI * 0.48; ctl.rotateSpeed = 0.7;
    ctl.enableZoom = false;
    this.userTouched = false;
    ctl.addEventListener('start', () => { this.userTouched = true; this.anim = null; });

    // drawing (ink) mode resources
    this.normalTarget = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType });
    this.normalTarget.depthTexture = new THREE.DepthTexture(2, 2);
    this.maskTarget = new THREE.WebGLRenderTarget(2, 2);
    this.normalMat = new THREE.MeshNormalMaterial();
    this.maskMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.quadMat = new THREE.ShaderMaterial({
      vertexShader: QUAD_VS, fragmentShader: QUAD_FS, transparent: true, depthTest: false, depthWrite: false,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      uniforms: {
        tNormal: { value: this.normalTarget.texture }, tDepth: { value: this.normalTarget.depthTexture },
        tMask: { value: this.maskTarget.texture }, px: { value: new THREE.Vector2() },
        ink: { value: 0 }, focus: { value: 0 }, time: { value: 0 },
        inkColor: { value: new THREE.Color(0x1f1d1a) }, focusColor: { value: new THREE.Color(0xc8922f) },
        near: { value: 0.1 }, far: { value: 200 },
      },
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.quadMat);
    this.quadScene = new THREE.Scene(); this.quadScene.add(this.quad);
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.style = 'studio'; this.inkAmt = 0; this.inkTarget = 0;
    this.focusTag = null; this.focusAmt = 0;
    this.explode = 0; this.explodeTarget = 0; this.explodeV = 0;
    this.studioMats = new Map();
    this.paperMats = {
      lo: new THREE.MeshLambertMaterial({ color: 0xe9e4d8 }), mid: new THREE.MeshLambertMaterial({ color: 0xf3efe6 }),
      hi: new THREE.MeshLambertMaterial({ color: 0xfbf9f4 }), glass: new THREE.MeshLambertMaterial({ color: 0x3a3835 }),
      shell: new THREE.MeshLambertMaterial({ color: 0xf6f2ea, side: THREE.DoubleSide, transparent: true, opacity: 0.9 }),
    };

    this.cycleT = 0; this.turnFrom = 0; this.turnAngle = 0;
    this.state = { phase: 'weigh', weight: 0, masks: new Array(9).fill(0), carve: 0, verdict: 0 };
    this.listeners = [];
    this.clock = new THREE.Clock();
    this.visible = true;
    this.setView('hero', true);
    this.resize();
    window.addEventListener('resize', () => this.resize());
    new IntersectionObserver(([e]) => { this.visible = e.isIntersecting; }).observe(canvas);
    drawLCD(S.lcd, 0, 'settling');
    drawScreen(S.screenTex, S.cams, this.state);
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  onState(fn) { this.listeners.push(fn); }

  resize() {
    const w = this.canvas.clientWidth || 1, h = this.canvas.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    const pr = this.renderer.getPixelRatio();
    this.normalTarget.setSize(w * pr, h * pr);
    this.maskTarget.setSize(Math.ceil(w * pr / 2), Math.ceil(h * pr / 2));
    this.quadMat.uniforms.px.value.set(1 / (w * pr), 1 / (h * pr));
    this.narrow = w < 820;
    // mid-size windows: the story column is a fixed width, so pull back and slide right a little
    this.distK = this.narrow ? 1 : Math.min(1.3, Math.max(1, 1240 / w));
    if (this.narrow) this.camera.clearViewOffset();
    else this.camera.setViewOffset(w, h, -w * (0.17 + (this.distK - 1) * 0.15), 0, w, h);
    if (this.view) this.setView(this.view, true);
  }

  // camera framings (target and spherical position, in metres-ish units) for each tour stop
  static VIEWS = {
    hero:    { target: [1.4, 2.3, 0], az: 12, el: 15, dist: 19.5, narrowDist: 44, narrowTarget: [1.5, 5.2, 0], focus: null },
    eyes:    { target: [0, 2.9, 0], az: 6, el: 13, dist: 19, narrowDist: 26, focus: 'cams' },
    low:     { target: [1.0, 1.3, 0.5], az: 8, el: 6, dist: 16, narrowDist: 22, focus: 'ringLow' },
    board:   { target: [0, 0.78, 0], az: 14, el: 48, dist: 7.5, narrowDist: 10, focus: 'table' },
    dome:    { target: [0, 2.9, -0.4], az: -24, el: 16, dist: 19, narrowDist: 26, focus: 'shell' },
    desk:    { target: [5.3, 1.2, -0.5], az: 26, el: 22, dist: 15, narrowDist: 20, focus: 'desk' },
    explode: { target: [0.8, 3.9, 0], az: 16, el: 14, dist: 22.5, narrowDist: 31, focus: null },
  };

  setView(name, instant = false) {
    const v = StationView.VIEWS[name]; if (!v) return;
    this.view = name;
    const dist = this.narrow ? v.narrowDist : v.dist * (this.distK || 1);
    const az = v.az * Math.PI / 180, el = v.el * Math.PI / 180;
    const tgt = new THREE.Vector3(...v.target);
    if (this.narrow && v.narrowTarget) tgt.set(...v.narrowTarget);
    else if (this.narrow) tgt.y -= 0.1 * dist / Math.cos(el);   // phones: lift the model above the story card
    const pos = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(dist).add(tgt);
    this.setFocus(v.focus);
    this.explodeTarget = name === 'explode' ? 1 : 0;
    if (instant || this.reduced) {
      this.camera.position.copy(pos); this.controls.target.copy(tgt); this.camera.lookAt(tgt); this.anim = null; return;
    }
    this.anim = { t: 0, dur: 1.6, p0: this.camera.position.clone(), p1: pos, q0: this.controls.target.clone(), q1: tgt };
  }

  setFocus(tag) {
    this.focusTag = tag;
    const S = this.station.G;
    const groups = { cams: [S.nadir, S.ring45, S.ringLow], ringLow: [S.ringLow], table: [S.table], shell: [S.shell],
      desk: [S.scale, S.gpu, S.monitor] }[tag] || [];
    for (const m of ALL) m.layers.disable(2);
    for (const g of groups) g.traverse(o => { if (o.isMesh && !o.userData.noFocus) o.layers.enable(2); });
  }

  setStyle(style) {
    this.style = style;
    this.inkTarget = style === 'drawing' ? 1 : 0;
    const paper = style === 'drawing';
    for (const m of ALL) {
      if (!this.studioMats.has(m)) this.studioMats.set(m, m.material);
      const sm = this.studioMats.get(m);
      if (!paper) { m.material = sm; continue; }
      if (sm === M.gold || sm.map || sm.isMeshBasicMaterial) { m.material = sm; continue; }
      if (sm === M.diffuser) { m.material = this.paperMats.shell; continue; }
      if (sm.name === 'lens' || sm.iridescence > 0) { m.material = this.paperMats.glass; continue; }
      const dark = [M.anod, M.anodKnurl, M.rubber, M.cable, M.slot, M.graphite].includes(sm);
      const lo = [M.porcelainDark, M.aluDark].includes(sm);
      m.material = dark ? this.paperMats.lo : lo ? this.paperMats.mid : this.paperMats.hi;
    }
    this.renderer.shadowMap.enabled = true;
    this.shadowDirty = true;
    this.key.intensity = paper ? 1.2 : 2.4;
  }

  setExplode(on) { this.explodeTarget = on ? 1 : 0; }

  restartCycle() { this.cycleT = 0; this.turnFrom = this.turnAngle; this.state.masks.fill(0); this.state.carve = 0; this.state.verdict = 0; }

  // ----- the capture cycle: weigh -> capture 9 views -> carve -> verdict -> index 72° -----
  tickCycle(dt) {
    const S = this.station, st = this.state;
    const T = { weigh: 2.4, capture: 3.4, carve: 2.6, verdict: 4.2, turn: 1.6 };
    const total = T.weigh + T.capture + T.carve + T.verdict + T.turn;
    if (this.reduced) { this.cycleT = T.weigh + T.capture + T.carve + 2; }
    else this.cycleT += dt;
    if (this.cycleT > total) { this.cycleT -= total; this.turnFrom = this.turnAngle; st.masks.fill(0); st.carve = 0; st.verdict = 0; }
    let t = this.cycleT, phase;
    if (t < T.weigh) phase = 'weigh';
    else if ((t -= T.weigh) < T.capture) phase = 'capture';
    else if ((t -= T.capture) < T.carve) phase = 'carve';
    else if ((t -= T.carve) < T.verdict) phase = 'verdict';
    else { t -= T.verdict; phase = 'turn'; }
    const prev = st.phase; st.phase = phase;

    // weight settles with an exponential follow (a real load cell rings down)
    const wTarget = phase === 'weigh' && this.cycleT < 0.4 ? 0 : STATION.weight;
    if (this.reduced) st.weight = STATION.weight;      // no motion: show the settled reading
    st.weight += (wTarget - st.weight) * (1 - Math.exp(-dt * 3.2));
    if (Math.abs(st.weight - STATION.weight) < 0.0006) st.weight = STATION.weight;
    const stable = Math.abs(st.weight - STATION.weight) < 0.002;

    // flashes: nadir first, then the 45° ring, then the low ring
    const order = [...S.cams.filter(c => c.ring === 'nadir'), ...S.cams.filter(c => c.ring === '45'), ...S.cams.filter(c => c.ring === 'low')];
    let flashSum = 0;
    order.forEach((c, i) => {
      const tf = phase === 'capture' ? t - 0.25 - i * 0.32 : -1;
      const e = tf > 0 ? Math.exp(-tf * 7) * Math.min(1, tf * 40) : 0;
      c.cam.userData.glass.material.emissiveIntensity = e * 6;
      flashSum += e;
      if (phase === 'capture' && tf > 0) st.masks[i] = Math.min(1, st.masks[i] + dt * 5);
      if (phase !== 'capture' && phase !== 'weigh') st.masks[i] = 1;
    });
    this.flash.intensity = flashSum * 4;
    this.domeLight.intensity = 6 + (phase === 'capture' ? 2.5 : 0);
    if (phase === 'carve') st.carve = Math.min(1, t / (T.carve * 0.85));
    if (phase === 'verdict') st.verdict = Math.min(1, t / 0.5);
    if (phase === 'turn') {
      st.verdict = Math.max(0, 1 - t / 0.4);
      const k = t / T.turn, e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      this.turnAngle = this.turnFrom + e * (Math.PI * 2 / 5);
    }
    if (S.G.platter.rotation.y !== this.turnAngle) { S.G.platter.rotation.y = this.turnAngle; this.shadowDirty = true; }

    this.screenTick = (this.screenTick || 0) + dt;
    if (this.screenTick > 1 / 15 || prev !== phase) {
      this.screenTick = 0;
      drawLCD(S.lcd, st.weight, stable ? 'stable' : 'settling');
      drawScreen(S.screenTex, S.cams, st);
      for (const fn of this.listeners) fn(st);
    }
  }

  tickExplode(dt) {
    // critically-damped spring toward the target
    const k = 38, c = 2 * Math.sqrt(k);
    const a = k * (this.explodeTarget - this.explode) - c * this.explodeV;
    this.explodeV += a * dt; this.explode += this.explodeV * dt;
    if (Math.abs(this.explodeTarget - this.explode) < 1e-4 && Math.abs(this.explodeV) < 1e-3) {
      this.explode = this.explodeTarget; this.explodeV = 0;       // settled: stop moving parts
    }
    const e = this.explode, G = this.station.G;
    if (e === this.lastExplode) return;
    this.lastExplode = e; this.shadowDirty = true;
    G.upper.position.y = e * 230;
    G.shell.position.set(0, e * 300, -e * 140);
    G.table.position.y = e * 70;
    for (const sub of G.ringLow.children) sub.position.copy(sub.userData.dir).multiplyScalar(e * 90).setY(e * 24);
  }

  loop() {
    requestAnimationFrame(this.loop);
    this.pending = Math.min((this.pending || 0) + this.clock.getDelta(), 0.25);
    if (!this.visible) { this.pending = 0; return; }
    // frame pacing: up to ~75 fps while something moves (camera tour, drag, explode, platter,
    // style fade), ~30 fps for the idle capture cycle. On 120-144 Hz laptop screens rendering
    // every vsync left no frame time for the page itself to scroll.
    const busy = this.anim || this.camMoving || this.explodeV !== 0 || this.state.phase === 'turn'
      || Math.abs(this.inkTarget - this.inkAmt) > 1e-3 || Math.abs((this.focusTag ? 1 : 0) - this.focusAmt) > 1e-3;
    if (this.pending < (busy ? 1 / 75 : 1 / 32)) return;
    const dt = Math.min(this.pending, 1 / 20);
    this.pending = 0;
    this.time = (this.time || 0) + dt;
    if (this.anim) {
      const a = this.anim; a.t = Math.min(1, a.t + dt / a.dur);
      const e = 1 - Math.pow(1 - a.t, 3);
      this.camera.position.lerpVectors(a.p0, a.p1, e);
      this.controls.target.lerpVectors(a.q0, a.q1, e);
      if (a.t >= 1) this.anim = null;
    }
    this.camMoving = this.controls.update();
    this.tickCycle(dt);
    this.tickExplode(dt);
    this.inkAmt += (this.inkTarget - this.inkAmt) * (1 - Math.exp(-dt * 6));
    this.focusAmt += ((this.focusTag ? 1 : 0) - this.focusAmt) * (1 - Math.exp(-dt * 4));
    this.render();
  }

  render() {
    const r = this.renderer, sc = this.scene, cam = this.camera, U = this.quadMat.uniforms;
    cam.layers.set(0);
    if (this.shadowDirty) { r.shadowMap.needsUpdate = true; this.shadowDirty = false; }
    r.setRenderTarget(null); r.autoClear = true; r.render(sc, cam);
    const needInk = this.inkAmt > 0.01, needFocus = this.focusAmt > 0.01;
    if (!needInk && !needFocus) return;
    const bg = sc.background, env = sc.environment;
    if (needInk) {
      if (!this.inkHidden) { this.inkHidden = []; sc.traverse(o => { if (o.userData.noInk) this.inkHidden.push(o); }); }
      for (const o of this.inkHidden) o.visible = false;   // no ink line where the floor ends
      sc.overrideMaterial = this.normalMat;
      r.setRenderTarget(this.normalTarget); r.setClearColor(0x000000, 0); r.clear(); r.render(sc, cam);
      for (const o of this.inkHidden) o.visible = true;
    }
    if (needFocus) {
      sc.overrideMaterial = this.maskMat;
      cam.layers.set(2);
      r.setRenderTarget(this.maskTarget); r.setClearColor(0x000000, 1); r.clear(); r.render(sc, cam);
      cam.layers.set(0);
    }
    sc.overrideMaterial = null; sc.background = bg; sc.environment = env;
    r.setClearColor(0x000000, 0);
    U.ink.value = this.inkAmt; U.focus.value = this.focusAmt; U.time.value = this.time;
    r.setRenderTarget(null); r.autoClear = false; r.render(this.quadScene, this.quadCam); r.autoClear = true;
  }
}
