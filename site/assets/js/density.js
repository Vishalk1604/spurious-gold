// The station's density screen: a port of src/density.py (assess + nearest_karat) plus the
// karat-mismatch rule in web/pipeline.py, so the page gives the same verdict the station does.
// tests/test_site_parity.py runs this file against the Python over a grid of inputs.
export const KARAT = { '24K': [19.00, 19.32], '22K': [17.30, 18.00], '18K': [15.20, 16.90], '14K': [12.90, 14.60], '10K': [11.30, 13.00] };
const ORDER = ['24K', '22K', '18K', '14K', '10K'];
const LEAD = 11.34;

export function assess(w, v, k, e) {
  const [lo, hi] = KARAT[k];
  const rho = w / v, rhoHigh = w / (v * (1 - e)), rhoLow = w / (v * (1 + e));
  let status, msg;
  if (rhoHigh < lo * 0.9) { status = 'FAIL'; msg = 'Density far below the declared-karat band: likely gold-plated base metal, a hollow piece or a lighter core. Reject or escalate.'; }
  else if (rhoLow > hi * 1.05) { status = 'SUSPICIOUS'; msg = 'Density above the declared-karat band: a denser core (such as tungsten) or a higher true karat. Investigate.'; }
  else if (rhoLow <= hi && rhoHigh >= lo) {
    status = 'PASS'; msg = 'Density is consistent with the declared gold. A tungsten core cannot be excluded by density alone; an eddy-current check is recommended for high-value items.';
    if (lo <= LEAD && LEAD <= hi) msg += ` Lead (11.34 g/cm³) also falls inside the ${k} band, so a gold-plated lead piece would pass too.`;
  }
  else { status = 'SUSPICIOUS'; msg = 'Density only marginally consistent with the declared karat. Re-measure or investigate.'; }
  return { rho, rhoLow, rhoHigh, lo, hi, status, msg };
}

export function nearestKarat(rho) {
  if (rho > KARAT['24K'][1] + 0.13) return [null, 'denser than pure gold'];
  if (rho < KARAT['10K'][0] - 0.8) return [null, 'well below any gold karat'];
  for (const k of ORDER) { const [lo, hi] = KARAT[k]; if (lo <= rho && rho <= hi) return [k, `consistent with ${k}`]; }
  const mid = k => (KARAT[k][0] + KARAT[k][1]) / 2;
  const k = ORDER.reduce((a, b) => Math.abs(rho - mid(a)) <= Math.abs(rho - mid(b)) ? a : b);
  return [k, `closest to ${k}`];
}

// assess + the mismatch rule: what the calculator shows
export function screen(w, v, k, e) {
  const a = assess(w, v, k, e);
  const [estK, estNote] = nearestKarat(a.rho);
  let { status, msg } = a;
  let text = { PASS: `Consistent with declared ${k}`, FAIL: 'Far below the declared band', SUSPICIOUS: 'Outside the declared band' }[status];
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
  return { ...a, estK, status, text, msg };
}
