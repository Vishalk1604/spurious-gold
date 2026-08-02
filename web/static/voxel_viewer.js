/* Interactive 3D viewer for the carved voxel hull (uses global THREE from three.min.js).
   renderVoxels(container, hull) where hull = {size, n_total, centers:[[x,y,z]cm,...]}.
   Jewelry look: clearcoat gold, hemisphere + key/rim lights, a soft contact shadow, and
   an auto-fit turntable camera. Degrades gracefully if optional THREE features are absent. */
window.renderVoxels = function (container, hull) {
  container.innerHTML = "";
  if (!window.THREE) { container.textContent = "3D viewer unavailable"; return; }
  const isMesh = hull && hull.vertices && hull.vertices.length && hull.faces && hull.faces.length;
  const isVox = hull && hull.centers && hull.centers.length;
  if (!isMesh && !isVox) { container.textContent = "no hull to show"; return; }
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
  const pts = isMesh ? hull.vertices : hull.centers;
  let maxr = 0.5, zmin = 1e9, zmax = -1e9, rxy = 0.3;
  for (const c of pts) {
    maxr = Math.max(maxr, Math.hypot(c[0], c[1], c[2]));
    zmin = Math.min(zmin, c[2]); zmax = Math.max(zmax, c[2]);
    rxy = Math.max(rxy, Math.hypot(c[0], c[1]));
  }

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
  if (isMesh) {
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

  const grp = new THREE.Group();
  grp.add(mesh);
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
  const dist = maxr / Math.tan((cam.fov * Math.PI / 180) / 2) * 1.25 + 0.6;
  const elev = 0.30;
  function place() { cam.position.set(0, dist * Math.sin(elev), dist * Math.cos(elev)); cam.lookAt(0, 0, 0); }
  place();

  let drag = false, auto = true, px = 0, py = 0, zoom = 1;
  const dom = renderer.domElement;
  dom.addEventListener("pointerdown", e => { drag = true; auto = false; px = e.clientX; py = e.clientY; dom.setPointerCapture(e.pointerId); dom.style.cursor = "grabbing"; });
  dom.addEventListener("pointermove", e => { if (!drag) return; grp.rotation.y += (e.clientX - px) * 0.01; grp.rotation.x += (e.clientY - py) * 0.01; px = e.clientX; py = e.clientY; });
  dom.addEventListener("pointerup", () => { drag = false; dom.style.cursor = "grab"; });
  dom.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(0.5, Math.min(3.0, zoom * (1 + Math.sign(e.deltaY) * 0.1))); cam.position.setLength(dist * zoom); }, { passive: false });

  window.addEventListener("resize", () => {
    const w = container.clientWidth || W;
    renderer.setSize(w, H); cam.aspect = w / H; cam.updateProjectionMatrix();
  });

  (function loop() {
    if (!document.body.contains(renderer.domElement)) { renderer.dispose(); return; }
    requestAnimationFrame(loop);
    if (auto) grp.rotation.y += 0.006;
    renderer.render(scene, cam);
  })();
};
