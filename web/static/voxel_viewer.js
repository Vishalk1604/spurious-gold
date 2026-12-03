/* Interactive 3D viewer for the carved voxel hull (uses global THREE from three.min.js).
   renderVoxels(container, hull) where hull = {size, n_total, centers:[[x,y,z]cm,...]}.
   Jewelry look: clearcoat gold, hemisphere + key/rim lights, a soft contact shadow, and
   an auto-fit turntable camera. Degrades gracefully if optional THREE features are absent. */
window.renderVoxels = function (container, hull) {
  container.innerHTML = "";
  if (!window.THREE) { container.textContent = "3D viewer unavailable"; return; }
  // display mesh from the pipeline: base64 float32 positions + uint32 indices + uint8 sRGB colours
  const isB64 = hull && hull.format === "b64" && hull.positions_b64 && hull.indices_b64;
  const isMesh = isB64 || (hull && hull.vertices && hull.vertices.length && hull.faces && hull.faces.length);
  const isVox = hull && hull.centers && hull.centers.length;
  if (!isMesh && !isVox) { container.textContent = "no hull to show"; return; }
  const b64 = s => { const bin = atob(s), u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return u.buffer; };
  let P = null, I = null, C8 = null;
  if (isB64) {
    P = new Float32Array(b64(hull.positions_b64));
    I = new Uint32Array(b64(hull.indices_b64));
    if (hull.colors_b64) C8 = new Uint8Array(b64(hull.colors_b64));
  }
  const W = container.clientWidth || 360, H = 300;
  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(38, W / H, 0.02, 3000);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  if (renderer.outputColorSpace !== undefined) renderer.outputColorSpace = THREE.SRGBColorSpace;
  if (renderer.toneMapping !== undefined) { renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05; }
  container.appendChild(renderer.domElement);
  renderer.domElement.style.cursor = "grab";
  renderer.domElement.style.touchAction = "none";

  // ---- object bounds (already mean-centred, in cm) --------------------------
  let maxr = 0.5, zmin = 1e9, zmax = -1e9, rxy = 0.3;
  const grow = (x, y, z) => {
    maxr = Math.max(maxr, Math.hypot(x, y, z));
    zmin = Math.min(zmin, z); zmax = Math.max(zmax, z);
    rxy = Math.max(rxy, Math.hypot(x, y));
  };
  if (isB64) { for (let i = 0; i < P.length; i += 3) grow(P[i], P[i + 1], P[i + 2]); }
  else for (const c of (isMesh ? hull.vertices : hull.centers)) grow(c[0], c[1], c[2]);

  // ---- optional studio environment for real metal reflections ---------------
  try {
    if (THREE.PMREMGenerator) {
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envScene = new THREE.Scene();
      const gcv = document.createElement("canvas"); gcv.width = gcv.height = 256;
      const gx = gcv.getContext("2d");
      const grd = gx.createLinearGradient(0, 0, 0, 256);
      grd.addColorStop(0, "#f4f6fb"); grd.addColorStop(0.55, "#cfd6e6"); grd.addColorStop(1, "#3a3d47");
      gx.fillStyle = grd; gx.fillRect(0, 0, 256, 256);
      const gtx = new THREE.CanvasTexture(gcv);
      if (THREE.EquirectangularReflectionMapping) gtx.mapping = THREE.EquirectangularReflectionMapping;
      envScene.background = gtx;
      scene.environment = pmrem.fromScene(envScene, 0.04).texture;
      pmrem.dispose();
    }
  } catch (e) { /* no env -> lights still carry it */ }

  // ---- gold surface: a smooth marching-cubes MESH when available, else voxels ----
  const MetalMat = THREE.MeshPhysicalMaterial || THREE.MeshStandardMaterial;
  const mat = new MetalMat({ color: 0xd99b2b, metalness: 1.0, roughness: 0.3, side: THREE.DoubleSide });
  if ("clearcoat" in mat) { mat.clearcoat = 0.65; mat.clearcoatRoughness = 0.3; }
  if ("envMapIntensity" in mat) mat.envMapIntensity = 1.2;
  let mesh, s = 0.04;
  if (isB64) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(P, 3));
    g.setIndex(new THREE.BufferAttribute(I, 1));
    g.computeVertexNormals();
    mesh = new THREE.Mesh(g, mat);
    if (C8) {
      // three looks from the same photos: photo luminance as detail on metallic gold (default),
      // the raw photo colours, or plain gold. r128: colours go in unconverted, like mat.color.
      const n = C8.length / 3, lum = new Float32Array(n);
      for (let i = 0; i < n; i++) lum[i] = 0.2126 * C8[3 * i] + 0.7152 * C8[3 * i + 1] + 0.0722 * C8[3 * i + 2];
      const med = Float32Array.from(lum).sort()[n >> 1] || 1;
      const base = [0.851, 0.608, 0.169];                          // = mat colour 0xd99b2b
      const detail = new Float32Array(3 * n), photo = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) {
        const k = Math.min(1.35, Math.max(0.35, Math.pow(lum[i] / med, 0.8)));
        for (let j = 0; j < 3; j++) { detail[3 * i + j] = Math.min(1, base[j] * k); photo[3 * i + j] = C8[3 * i + j] / 255; }
      }
      const detailMat = new MetalMat({ color: 0xffffff, vertexColors: true, metalness: 1.0, roughness: 0.32, side: THREE.DoubleSide });
      if ("clearcoat" in detailMat) { detailMat.clearcoat = 0.5; detailMat.clearcoatRoughness = 0.3; }
      if ("envMapIntensity" in detailMat) detailMat.envMapIntensity = 1.2;
      const photoMat = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.0, roughness: 0.6, side: THREE.DoubleSide });
      const looks = [["Gold + photo detail", detailMat, detail], ["Photo colours", photoMat, photo], ["Plain gold", mat, null]];
      let li = 0;
      const apply = () => {
        const [, m, arr] = looks[li];
        if (arr) g.setAttribute("color", new THREE.BufferAttribute(arr, 3));
        mesh.material = m;
        chip.textContent = looks[li][0];
      };
      const chip = document.createElement("button");
      chip.type = "button";
      chip.title = "Change how the surface is shown";
      chip.style.cssText = "position:absolute;right:10px;top:10px;z-index:2;font:600 11px system-ui,sans-serif;" +
        "padding:5px 10px;border-radius:999px;border:1px solid rgba(0,0,0,.15);background:rgba(255,255,255,.85);" +
        "color:#2a2620;cursor:pointer";
      chip.addEventListener("click", e => { e.stopPropagation(); li = (li + 1) % looks.length; apply(); });
      if (getComputedStyle(container).position === "static") container.style.position = "relative";
      container.appendChild(chip);
      apply();
    }
  } else if (isMesh) {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(hull.vertices.length * 3);
    for (let i = 0; i < hull.vertices.length; i++) {
      pos[i * 3] = hull.vertices[i][0]; pos[i * 3 + 1] = hull.vertices[i][1]; pos[i * 3 + 2] = hull.vertices[i][2];
    }
    const idx = new Uint32Array(hull.faces.length * 3);
    for (let i = 0; i < hull.faces.length; i++) {
      idx[i * 3] = hull.faces[i][0]; idx[i * 3 + 1] = hull.faces[i][1]; idx[i * 3 + 2] = hull.faces[i][2];
    }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeVertexNormals();
    mesh = new THREE.Mesh(g, mat);
  } else {
    s = hull.size * 1.06;
    const geo = new THREE.BoxGeometry(s, s, s);
    mesh = new THREE.InstancedMesh(geo, mat, hull.centers.length);
    const dummy = new THREE.Object3D();
    for (let i = 0; i < hull.centers.length; i++) {
      const c = hull.centers[i];
      dummy.position.set(c[0], c[1], c[2]); dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
  }
  mesh.castShadow = true;

  // turntable: `spin` turns about the object's own (vertical) z axis; `grp` maps z-up -> y-up
  // and carries the drag tilt. (Spinning grp about y rolled the piece in the screen plane.)
  const spin = new THREE.Group();
  spin.add(mesh);
  const grp = new THREE.Group();
  grp.add(spin);
  grp.rotation.x = -Math.PI / 2;        // our world is z-up; three.js is y-up
  scene.add(grp);

  // ---- soft contact shadow (radial-gradient sprite under the object) --------
  try {
    const scv = document.createElement("canvas"); scv.width = scv.height = 128;
    const sx = scv.getContext("2d");
    const rg = sx.createRadialGradient(64, 64, 4, 64, 64, 62);
    rg.addColorStop(0, "rgba(0,0,0,0.42)"); rg.addColorStop(1, "rgba(0,0,0,0)");
    sx.fillStyle = rg; sx.fillRect(0, 0, 128, 128);
    const stx = new THREE.CanvasTexture(scv);
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(rxy * 3.2, rxy * 3.2),
      new THREE.MeshBasicMaterial({ map: stx, transparent: true, depthWrite: false }));
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = -(zmax - zmin) / 2 - s * 0.5;
    scene.add(shadow);
  } catch (e) { /* optional */ }

  // ---- lighting: hemisphere fill + key + cool rim ---------------------------
  scene.add(new THREE.HemisphereLight(0xfff4e0, 0x2b2f3a, 0.85));
  const key = new THREE.DirectionalLight(0xffffff, 1.35); key.position.set(1.2, 2.2, 1.6); scene.add(key);
  const rim = new THREE.DirectionalLight(0x9fc0ff, 0.55); rim.position.set(-1.8, 0.6, -1.4); scene.add(rim);
  const fill = new THREE.DirectionalLight(0xffffff, 0.35); fill.position.set(0.4, -1.2, 1.0); scene.add(fill);

  // ---- auto-fit turntable camera --------------------------------------------
  // fit the piece's real extents (a bounding cylinder), not a sphere: flat coins and bars
  // get a higher view so their face reads, and fill the frame instead of sitting tiny in it
  const ext = zmax - zmin;
  const elev = ext < 0.45 * rxy ? 0.62 : 0.30;
  const tanV = Math.tan((cam.fov * Math.PI / 180) / 2);
  let dist = 1, zoom = 1;
  function place() {
    const halfH = (ext / 2) * Math.cos(elev) + rxy * Math.sin(elev);
    dist = Math.max(halfH / tanV, rxy / (tanV * cam.aspect)) * 1.3 + rxy;
    cam.position.set(0, dist * Math.sin(elev), dist * Math.cos(elev)).multiplyScalar(zoom);
    cam.lookAt(0, 0, 0);
  }
  place();

  let drag = false, auto = true, px = 0, py = 0;
  const dom = renderer.domElement;
  const tilt0 = grp.rotation.x;
  dom.addEventListener("pointerdown", e => { drag = true; auto = false; px = e.clientX; py = e.clientY; dom.setPointerCapture(e.pointerId); dom.style.cursor = "grabbing"; });
  dom.addEventListener("pointermove", e => {
    if (!drag) return;
    spin.rotation.z += (e.clientX - px) * 0.01;
    grp.rotation.x = Math.max(tilt0 - 1.2, Math.min(tilt0 + 1.2, grp.rotation.x + (e.clientY - py) * 0.01));
    px = e.clientX; py = e.clientY;
  });
  dom.addEventListener("pointerup", () => { drag = false; dom.style.cursor = "grab"; });
  dom.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(0.5, Math.min(3.0, zoom * (1 + Math.sign(e.deltaY) * 0.1))); place(); }, { passive: false });

  // follow the container's width (it can be 0 / hidden when the result first renders)
  let lastW = W;
  const fit = () => {
    const w = container.clientWidth;
    if (!w || w === lastW) return;
    lastW = w; renderer.setSize(w, H); cam.aspect = w / H; cam.updateProjectionMatrix(); place();
  };
  if (window.ResizeObserver) new ResizeObserver(fit).observe(container);
  else window.addEventListener("resize", fit);

  // render only while on screen, at <= ~75 fps (a 144 Hz screen otherwise renders every vsync
  // and the page stutters while scrolling); the turntable speed is the same at any frame rate
  let onScreen = true, last = 0;
  if (window.IntersectionObserver) new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; }).observe(container);
  (function loop(t) {
    if (!document.body.contains(renderer.domElement)) { renderer.dispose(); return; }
    requestAnimationFrame(loop);
    if (!onScreen || t - last < 1000 / 75) return;
    const dt = last ? Math.min(t - last, 100) : 16.7;
    last = t;
    if (auto) spin.rotation.z += 0.006 * dt / 16.7;
    renderer.render(scene, cam);
  })(0);
};
