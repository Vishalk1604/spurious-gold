# Lumina — Gold Authentication System — Presentation Script, Demo Walkthrough & Q&A

**Deck:** `Lumina.pptx` — 7 slides, ~4–5 min, then a ~2-min live demo.
**One-liner:** Lumina tells whether gold is real, non-destructively, from photos + weight — built on synthetic data and now validated on 12 real gold objects.

Per-slide talking points are also embedded as **speaker notes inside the .pptx** (Presenter View).

---

## Part 1 — Slide script (7 slides, ~4–5 min)

### 1 — Title (~20s)
"Lumina spots fake and coated gold *without cutting it*. The appraiser places the item into the Lumina station — a benchtop rig with fixed, calibrated cameras and a built-in precision scale — and it images the piece from every angle and weighs it, the same way every time. No handheld guesswork. And everything you'll see was trained on 100% synthetic data; we never needed a gram of real gold."

### 2 — The problem & the physics (~50s)
"Three constraints. The item is loan collateral, so nothing destructive — no scratch, cut, or acid. Fakes are common — plated brass, hollow shells, base-metal cores. And a branch has no X-ray lab — so Lumina packages the capture into a fixed, calibrated camera station with a built-in scale: images and weight, dialed in and repeatable. What saves us is *density*: gold is about 19 grams per cc, plated brass about 8.5 — roughly half. So a fake weighs far too little for its size and fails by a wide margin, which means our volume estimate doesn't even have to be perfect. The one honest blind spot is tungsten — 19.25, essentially identical to gold — and we flag that on every verdict."

### 3 — How it works (~50s)
"Five stages. One, render photoreal jewelry in Unreal Engine 5 — that gives perfect masks and volumes for free. Two, a network predicts the *silhouette* in each photo — the key trick, because an outline crosses the synthetic-to-real gap far better than the look of shiny gold. Three, intersect those silhouettes into a 3D visual hull — classic space carving. Four, a small regressor corrects the hull's known bias into true volume. Five, weight over volume gives density and the verdict. A calibration board keeps it all in real millimetres."

### 4 — The data (~40s)
"Because we have no real gold, synthetic is an advantage, not a compromise — every render comes with an exact, pixel-perfect label. Left is what the network sees; right is what it outputs — notice it even captures the hollow handle. Three choices make it work: no real gold needed, we predict *masks not RGB*, and we randomize lighting and backgrounds so it learns shape. 324 renders across nine objects, each with an exact volume."

### 5 — Results (~45s)
"The headline now runs on **real gold** — 12 real objects, plain phone photos on the printed board. Segmentation hits **0.921 IoU on unseen views**. Volume: about **8% median (11% average) on a brand-new object**, and roughly **2% when we re-scan a piece we've already enrolled** — which is exactly what powers tamper re-verification at repayment. And the density check does its job — **all 12 genuine pieces pass**, a plated-brass fake at the same karat fails clearly. Honest tail: two compact, dense coins carry more error — that's visual-hull ambiguity — and more real pieces close it."

### 6 — Honesty & roadmap (~40s)
"Plainly, what it can't do yet: tungsten passes, big-hole rings over-carve, compact dense coins carry more volume error, tiny pieces abstain, and we only have 12 real shapes so far. Note the big change from last round — **sim-to-real is no longer a question mark; it's validated on real gold.** Every remaining gap has a concrete, cheap fix — more real pieces, a cheap conductivity sensor to close the tungsten gap, finer voxels. None need a research breakthrough."

### 7 — Close (~20s)
"So: photos and a weight in, a verdict out, nothing damaged; trained on 100% synthetic data; honest hold-out numbers; and it ships as a one-click app on a single GPU. Let me show you it running — then questions."

---

## Part 2 — Live demo walkthrough (~2 min)

**Before you start:** double-click **`start_demo.bat`** at the repo root (or `.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8080`). It opens **http://127.0.0.1:8080**. The first inference can take ~5–10 s while the GPU warms up — click the demo once beforehand so it's cached.

1. **Land on Home (~15s).** "This is the product." Point at the four hero numbers: **0.921 real-gold IoU, ~8% volume error on a new object, 324 renders, 12 real objects validated**. Scroll past the pipeline and the render gallery so they see real renders + predicted masks.

2. **Switch to the "Live Demo" tab (~10s).** Point at the four-step strip — *Segment → Carve → Correct → Screen*. "This is exactly what runs the moment I click analyze."

3. **Click "▶ Load bundled demo (GoldItem)" (~15s).** While it runs, narrate: "It's segmenting all twelve views, carving the visual hull, and correcting it to true volume — in the browser, on the dev-box GPU."

4. **Read the result (~20s).** Predicted **≈ 1.275 cm³** vs true **1.264 cm³** — about **1%**. Point at the predicted-silhouette thumbnails: "every view segmented cleanly, holes and all." (Note honestly: "GoldItem is a synthetic in-sample shape, so it reads ~1% — the same ~1% we get re-scanning an *enrolled* real piece. The honest number for a brand-new real object is the ~8% on the slide.")

5. **Genuine scenario (~15s).** Enter weight **22.3**, karat **22K**, click **Analyze** → **PASS**, measured density ≈ **17.6**. "Real 22K gold clears the band."

6. **Fake scenario — the money moment (~20s).** Change weight to **12 g**, keep **22K**, click **Analyze** → **FAIL**, density ≈ **9.4**. "Same item, but far too light for its volume — a hollow or plated fake. Flagged instantly, and the gap is so large that even a rough volume estimate can't rescue it."

7. **Point at the three cards below (~15s).** *Why density · Honest accuracy · The one blind spot.* "And we keep the tungsten caveat on screen — we don't hide the limitation."

**Optional:** drag a folder from `dataset/renders/<object>/var0/` onto the drop zone to run a different piece live.

**If something goes wrong:** the demo runs server-side (no upload needed), so it works offline; if the page is blank, re-run `start_demo.bat`; if a real capture fails, it needs `cameras.json` + the `view_XX.png` images.

---

## Part 3 — Q&A (anticipated questions)

### Q1. What hardware does this require?
**Training:** a single consumer GPU — we used an **RTX 5060 8 GB** (CUDA 12.8). Segmentation trains in under an hour; the whole project fit in ≤40 GPU-hours. Rendering (UE5) runs on the same desktop. **Inference:** a couple of seconds on that GPU, ~10–20 s on CPU. The regressor is a tiny scikit-learn model. **Capture:** the Lumina station — a fixed array of ~9 commodity machine-vision cameras with built-in calibration and an integrated precision scale, so every scan is repeatable and dialed-in (no handheld variability).

### Q2. How accurate can it get with more data?
Segmentation is already **0.92 IoU on real gold** and near its ceiling — more data there mainly buys robustness on new object types. **Volume** is the lever that scales: today's **~8% median (11% mean) on a new object** comes from only **12 real shapes**; re-scanning an *enrolled* piece is already **~2%**. With **30–50 more real shapes** a realistic target is **~5% on new objects**, putting **density within ~5%**. Caveat: even then, adjacent karat bands overlap, so this is a **screening** tool (catches gross plated/hollow fakes), not a lab-grade karat assay.

### Q3. How much would the hardware cost?
- **Dev/training rig:** RTX 5060 ~**$300–350**; full desktop ~**$900–1,500** — one machine renders *and* trains.
- **Per-branch:** no training GPU needed — a modest GPU mini-PC (~**$700–1,200**), **CPU-only** on existing hardware, or a **central/cloud inference endpoint** (marginal cost ≈ $0/scan).
- **Capture station:** commodity machine-vision cameras + a standard precision scale in a fixed, calibrated enclosure — a few hundred dollars of parts, versus $15k–40k for an XRF gun.
Incremental branch cost is **tens to low-hundreds of dollars**, vs **$15k–40k for a handheld XRF gun**.

### Q4. What are the shortcomings? (blunt)
1. **Tungsten cores pass** — density can't tell tungsten (19.25) from gold (19.3). Fundamental to any density method.
2. **Concave / big-hole geometry over-carves** — a hole-ring was 66% off; chains/filigree are out of scope for v1.
3. **Compact dense pieces** (coins) carry a wider volume error — visual-hull → volume is ambiguous for solid convex shapes.
4. **Small items abstain** — sub-0.1 cm³ pieces hit voxel-resolution limits and are honestly flagged LOW CONFIDENCE.
5. **Small real dataset** — 12 real shapes so far; long-tail generalization still thin (sim-to-real itself is now validated).

### Q5. How can it be improved?
More real + matched-procedural shapes → correction toward ~5%; **fuse a cheap eddy-current probe** to close the tungsten blind spot (highest-value add); validate the metric path on machined known-size objects; adaptive/finer voxels for small items; a motorized turntable + more camera angles in the station to remove residual occlusions.

### Q6. Why synthetic — won't it fail on real photos?
That risk is exactly why the net predicts **silhouettes, not RGB** — an outline is far more domain-invariant than the look of shiny gold — plus heavy **domain randomization**. And it's no longer just a hope: we **validated on 12 real gold objects** and segmentation held at **0.921 IoU on real phone photos** (from a 0.959 synthetic ceiling). Sim-to-real is confirmed for the mask path.

### Q7. Why not just use an XRF gun?
XRF is $15k–40k, reads only a thin **surface** layer (thick plating can fool it), and needs trained handling. Ours is cheap, non-destructive, and **whole-object** — density reflects the interior, catching hollow/cored fakes surface-XRF can miss. It's a fast, low-cost first-line screen.

### Q8. Why this architecture, not one end-to-end "photo → volume" net?
(a) **Sim-to-real** — masks transfer; RGB→volume would overfit the synthetic look of gold. (b) **Data efficiency & debuggability** — space carving is exact geometry with zero learned parameters, so we only learn the small, well-defined hull-bias correction, and we can inspect the hull. (c) **Metric guarantee** — carving on a calibrated board yields true millimetres by construction. Let geometry do geometry; only learn the residual.

### Q9. How does it scale — throughput and many branches?
~Seconds per item, so one server handles thousands of scans/day. Each branch runs a Lumina station and hits a **central inference endpoint** — scaling out is more stations, not more GPUs. Models are small and versioned: retrain centrally, push a checkpoint.

### Q10. Can it be fooled?
A fake must match **both** the measured volume *and* the declared-karat density — impossible for a base metal without adding mass it doesn't have. The realistic evasion is a **tungsten core** (matches density), the known blind spot we'd close with a conductivity probe. A bad capture yields LOW CONFIDENCE, not a false PASS.

### Q11. Biggest risk to the project?
Previously it was the **sim-to-real gap** — and we've now retired that risk: real gold segments at 0.921 IoU. The remaining risk is the **small real dataset** — 12 shapes, so a novel object far from those (e.g. a very compact coin) can carry more volume error. The fix is purely more real captures, and the density gate is wide enough that gross fakes still fail regardless.
