/* Interactive 3D viewer for the carved voxel hull (uses global THREE from three.min.js).
   renderVoxels(container, hull) where hull = {size, n_total, centers:[[x,y,z]cm,...]}. */
window.renderVoxels = function (container, hull) {
  container.innerHTML = "";
  if (!window.THREE) { container.textContent = "3D viewer unavailable"; return; }
  if (!hull || !hull.centers || !hull.centers.length) {
    container.textContent = "no hull to show"; return;
  }
  const W = container.clientWidth || 360, H = 280;
  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(40, W / H, 0.05, 2000);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);
  renderer.domElement.style.cursor = "grab";
  renderer.domElement.style.touchAction = "none";

  const s = hull.size;
  const geo = new THREE.BoxGeometry(s, s, s);
  const mat = new THREE.MeshStandardMaterial({ color: 0xe8b13a, metalness: 0.55, roughness: 0.35 });
  const mesh = new THREE.InstancedMesh(geo, mat, hull.centers.length);
  const dummy = new THREE.Object3D();
  let maxr = 0.5;
  for (let i = 0; i < hull.centers.length; i++) {
    const c = hull.centers[i];
    dummy.position.set(c[0], c[1], c[2]); dummy.updateMatrix();
    mesh.setMatrixAt(i, dummy.matrix);
    maxr = Math.max(maxr, Math.hypot(c[0], c[1], c[2]));
  }
  const grp = new THREE.Group();
  grp.add(mesh);
  grp.rotation.x = -Math.PI / 2;      // our world is z-up; three.js is y-up
  scene.add(grp);

  scene.add(new THREE.AmbientLight(0xffffff, 0.62));
  const d1 = new THREE.DirectionalLight(0xffffff, 0.95); d1.position.set(1, 2, 1.5); scene.add(d1);
  const d2 = new THREE.DirectionalLight(0x88aaff, 0.35); d2.position.set(-1.5, -1, 1); scene.add(d2);
  cam.position.set(0, 0, maxr * 3.4 + 1.5);

  let drag = false, auto = true, px = 0, py = 0;
  const dom = renderer.domElement;
  dom.addEventListener("pointerdown", e => { drag = true; auto = false; px = e.clientX; py = e.clientY; dom.setPointerCapture(e.pointerId); dom.style.cursor = "grabbing"; });
  dom.addEventListener("pointermove", e => { if (!drag) return; grp.rotation.y += (e.clientX - px) * 0.01; grp.rotation.x += (e.clientY - py) * 0.01; px = e.clientX; py = e.clientY; });
  dom.addEventListener("pointerup", () => { drag = false; dom.style.cursor = "grab"; });
  dom.addEventListener("wheel", e => { e.preventDefault(); cam.position.z = Math.max(maxr * 1.4, Math.min(maxr * 8, cam.position.z * (1 + Math.sign(e.deltaY) * 0.1))); }, { passive: false });

  (function loop() {
    if (!document.body.contains(renderer.domElement)) { renderer.dispose(); return; }
    requestAnimationFrame(loop);
    if (auto) grp.rotation.y += 0.006;
    renderer.render(scene, cam);
  })();
};
