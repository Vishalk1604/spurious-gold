# Lumina — Canara Bank Hackathon FINALS · Script & Run-Sheet
**Team Mythos** · Format: **Presentation 5 min · Demo 4 min · Q&A 6 min**

> One-liner to open and close on: **"We tell whether pledged gold is real, non-destructively, from a few phone photos and a single printed page — and we can re-verify the exact same piece at repayment."**

Fill before finals: **team member names** (slide 6 + intro), and have the laptop server running (`start_field.bat`, HTTPS on :8080) with the browser already on the **Live Demo** tab, obj 12 pre-cached (click it once before you present so the GPU is warm).

---

## PART 1 — PRESENTATION (5 min)

### Slide 1 · Title (~15s)
"Good [morning]. We're **Team Mythos**, and this is **Lumina — a gold authentication system**. In one line: it spots fake and coated gold **without cutting it**, using a phone and a single printed page. Let me show you why that matters."

### Slide 2 · The problem & why it matters (~60s)
"Gold loans run on trust in the **collateral**. The appraiser has to confirm a piece is real gold — but it's the borrower's property, returned on repayment, so **nothing destructive**: no cutting, no acid, no drilling.

The fraud is everywhere and it's layered: **gold-plated brass, hollow or filled pieces, low-karat sold as high, tungsten cores**, and the nastiest one — **custody substitution**, where real gold is pledged and quietly swapped for a fake before repayment or audit.

And the branch has **no lab**. Today's options are all weak: the **touchstone** test is destructive-ish, subjective and skill-dependent; an **XRF gun** costs eight to thirty-five lakh rupees, reads only a thin **surface** layer so thick plating fools it, and needs a trained operator. Manual specific-gravity is slow and error-prone. On top of that, appraisal is a **collusion** point.

The cost is real: re-valuation alone runs to roughly **₹4,500 crore a year** across the packet base, before you count fraud losses. This is a high-volume, high-stakes, low-tooling problem — exactly where a cheap, objective, non-destructive screen wins."

### Slide 3 · Our solution & what's novel (~60s)
"Our approach is **physics plus computer vision**. Gold is unusually **dense** — about 19.3 grams per cc; plated brass is about 8.5, roughly **half**. So if we can measure an irregular piece's true **volume**, then weight ÷ volume gives **density**, which we screen against the declared karat. A fake weighs far too little for its size and fails by a wide margin.

Four things make this novel:
1. **We built the whole system on synthetic data** — photoreal Unreal Engine renders — so we developed and de-risked it with **zero real gold**. Real gold then came in only as a small set to **fine-tune the segmentation net and anchor the volume correction**, and to validate leave-one-object-out. Synthetic did the heavy lifting; real refined and proved it — that's our answer to *"but you have no data."*
2. **The capture hardware is one printed page.** A ChArUco board — you print it on any office printer. The appraiser lays the item on it and takes a few **freehand** phone photos from any angles; the board recovers each photo's viewpoint. No rig, no fixed cameras, no jig.
3. It's not just real-or-fake: we **estimate the karat** from density, and we **fingerprint the piece** so the exact same object can be re-verified at repayment — a check no incumbent method can do.
4. The 3D shape we recover also **unlocks a conductivity add-on** that closes our one blind spot — tungsten — a cheap coil we've already designed the geometry for."

### Slide 4 · Architecture — how it works (~60s)
"One picture. Photos of the item on the board go into **five calibrated stages**:
- **Segment** — a neural net outlines the object's silhouette in each photo. We predict *masks, not colour* — an outline crosses the synthetic-to-real gap far better than the look of shiny gold.
- **Space-carve** — those silhouettes intersect into a **3D visual hull** on a voxel grid, in real millimetres, because the printed board fixes the scale and each camera's pose.
- **Correct** — a small learned model turns the hull's known over-estimate into **true volume**.
- **Screen** — weight ÷ volume = **density → verdict**, plus the **karat estimate**.
- And in parallel, **fingerprint** enroll/re-verify for custody.

The key design choice: let **geometry do geometry**. Space carving is exact, zero-parameter 3D reconstruction on a calibrated board; we only *learn* the small, well-defined pieces — the silhouette and the hull-bias correction. That's why it's data-efficient and debuggable."

### Slide 5 · Results, accuracy & cost (~75s)
"All validated on **18 real gold objects**, plain phone photos:
- Segmentation hits **0.92 IoU** on views it never trained on.
- Volume is about **8% median error on a brand-new piece**, and around **1–2% when we re-scan a piece we've already enrolled** — which is exactly what powers the custody re-verification.
- The screen does its job: **all 18 genuine pieces passed**, and a plated-brass fake at the same karat **failed** by a 2× density margin. It also **flags a wrong declared karat** — declare 24K on a 22K piece and it says so.

Now cost — this is the headline. [gesture to table]
- An **XRF gun is ₹8–35 lakh per branch**, surface-only, trained operator.
- **Lumina's capture hardware is one printed page.** The phone is the appraiser's own. Inference runs on a shared GPU — so the **marginal cost per scan is essentially zero**, and it scales to thousands of branches by adding *stations, not guns*.
- And unlike every incumbent, it's **whole-object** (catches hollow and cored fakes surface methods miss), **non-destructive**, gives a **karat estimate**, keeps an **auditable evidence bundle**, and does **custody re-verification**."

### Slide 6 · Team & deployment readiness (~30s)
"We're **Team Mythos** — [names]. This isn't a concept: it's a **working app** today — the appraiser opens a web page on their phone, uploads a few photos, and gets a verdict plus an interactive 3D reconstruction, validated on real gold, running on a single laptop GPU.

Deployment is trivial: **print the board, open the URL** — inference is central or a small branch box, so branches carry no expensive hardware. Next on the roadmap: the **₹500 conductivity coil** for tungsten, and more real pieces to tighten accuracy. Thank you — let me show it running."

---

## PART 2 — DEMO (4 min)

**Before you start:** server up, browser on **Live Demo**, obj 12 pre-run once (warm GPU). Have a fallback screenshot/`hull_compare.png` ready.

### 1 · Setup & context (~40s)
"Here's the whole system: the appraiser's **phone**, a **printed board**, and our laptop. In the field, they'd lay the gold on the board and take a few photos. To keep this fast and repeatable for you, I've bundled a **real gold piece we captured** — obj 12, a solid 22K piece, 8 grams — from 7 ordinary phone photos. Watch the four stages run."

### 2 · Live run — the happy path (~90s)
- Click **▶ Load bundled real gold (obj 12)**.
- Narrate while it runs: "It's segmenting all the views, carving the 3D hull, correcting to true volume, and screening density — on the laptop GPU, in a couple of seconds."
- Read the result: "Predicted volume **≈0.45 cm³** against a true 0.45 — about **1%**. Density **17.6**, right in the 22K band → a big green **✓ PASS**."
- **Drag the 3D model.** "And this is the actual reconstruction from those photos — a real 3D gold surface, in real millimetres. Point out: the flat side is the underside on the board, which no camera sees; the correction model accounts for it, which is why the volume is still ~1%."
- Point at the **geometry line**: "Notice it already reports cross-section and thickness — that's the geometry the conductivity add-on will use."

### 3 · The detection / alert moment (~45s)
"Now a fraud. Same piece, same photos — but imagine it's **hollow or plated**, so it weighs far too little for its size. I type a light weight — **5 grams** — and re-run."
- Change weight to **5**, click **Analyze**.
- "Density crashes to **11**, and it flips to a red **FAIL** — 'looks like 10K / base metal.' Flagged instantly, and the gap is so wide that even a rough volume estimate can't rescue a fake."

### 4 · The edge case manual methods miss (~60s)
"Two things here that touchstone or an XRF gun would miss.

**One — over-valuation.** I'll put the real weight back and declare it as **24-karat**. [set karat 24K, Analyze] It still passes as *genuine gold* — but it flags **'density matches 22K, not the declared 24K.'** A subjective touchstone, or a colluding appraiser, passes that over-statement; our objective **whole-object** density catches it.

**Two — the custody swap.** Because we **fingerprint** each piece — its corrected volume and 3D shape — the exact item enrolled at loan time can be re-scanned at repayment: the same piece **matches**, a look-alike swap **mismatches**. **No touchstone, XRF, or scale can do that** — they don't remember the individual piece. That's our answer to collusion and substitution fraud."

*(If asked to see the fingerprint live: run `python -m src.fingerprint` — shows a clean match/mismatch confusion matrix.)*

---

## PART 3 — Q&A (6 min, jury-led) — anticipated questions

**Q. How accurate is it, really?**
0.92 segmentation IoU on unseen real views; ~8% median volume error on a *new* piece, ~1–2% re-scanning an enrolled one — all leave-one-object-out honest, on 12 real objects. It's a **screening** tool: density separates gold from plated/hollow fakes by ~2×, so ~8% volume is plenty to flag them. With 30–50 more real pieces it tightens toward ~5%.

**Q. How does the space-carving / 3D step actually work — did you build your own algorithm? (asked in round 2)**
Be upfront: **space carving — the "visual hull" or "shape-from-silhouette" — is a classic, textbook computer-vision technique** (Laurentini 1994; Kutulakos & Seitz). We did **not** invent the concept. What's ours is the **implementation** (we wrote the carver ourselves in NumPy — no black-box library), the **calibrated-board freehand pipeline** around it, and the **learned correction** that turns the rough hull into an accurate volume.
How it works, step by step:
1. Each photo gives two things — the object's **silhouette** (from our segmentation net) and the **camera's viewpoint** (recovered from the printed ChArUco board).
2. We build a 3D grid of tiny cubes — **voxels** — over the space where the item sits, in real millimetres (the board sets the scale).
3. For every voxel we **project its 3D position into each photo**. A voxel **survives only if it lands inside the silhouette in (almost) every view**; if any view says "outside the outline," it's carved away.
4. The voxels that survive all views are the **visual hull** — a 3D shape guaranteed to contain the object.
5. Voxel count × voxel volume = **hull volume**. The hull always slightly **over-estimates** (it can't see concavities or the underside on the board), so a small **learned regressor** corrects it to true volume.
Jury analogy: *"It's sculpting. Each photo's outline is a stencil; we shave away every bit of space outside any stencil; what's left is the 3D shape. More angles → a tighter sculpture."*
Tools vs. what we built: **standard/off-the-shelf** — OpenCV (ChArUco board + camera pose), PyTorch + segmentation-models (the silhouette net), scikit-learn (the correction), scikit-image marching-cubes (the smooth display surface). **Our own code** — the voxel carver (`src/carving/space_carving.py`), the freehand board pipeline, the hull→volume correction, and the fixes that make it work on real phone photos (per-photo focal calibration, the planar-board pose-flip fix, strict-vs-tolerant carving). **One-liner:** *"Space carving is textbook; our contribution is making it accurate from a few freehand phone photos on a printed page, and learning the correction that turns the rough hull into a reliable volume."*

**Q. What can't it catch? (be blunt)**
A **tungsten core** — same density as gold, so density alone can't see it. We're honest about this on every pass, and it's exactly what the **eddy-current conductivity** add-on closes (tungsten conducts ~2.5× worse than gold). Also very thin filigree / big-hollow rings reconstruct less cleanly and we flag them **low-confidence** instead of guessing.

**Q. Why not just use an XRF gun?**
Three reasons: **cost** (₹8–35 lakh vs a printed page), **surface-only** (thick plating fools XRF; we're whole-object and catch hollow/cored fakes), and **no custody memory** (XRF can't re-verify the specific piece). We're a fast, cheap **first-line screen**; XRF can stay as an escalation tool for the rare flagged case.

**Q. Won't synthetic training fail on real photos? / Did you train on real gold at all?**
Both, and that's the point. Synthetic **built** the pipeline (zero real gold to develop it), then we **fine-tuned the segmentation net and anchored the volume-correction on real gold** — so the *shipped* models are trained on real, not just validated. Two design choices make sim-to-real work: the net predicts **silhouettes, not colour** (domain-invariant) plus heavy domain randomization. Result: **0.92 IoU on unseen real views**, honest leave-one-object-out. Sim-to-real is no longer a question mark.

**Q. What hardware does a branch need?**
The appraiser's **phone** + a **printed board** (any office printer). Inference is a **central GPU / cloud endpoint** (~₹0 per scan) or a small branch box. Scaling out is more stations, not more expensive guns. Training used one **RTX 5060**, ≤40 GPU-hours.

**Q. How does it resist collusion?**
Two ways. It's **objective** — the verdict comes from physics + a fixed model, not an appraiser's judgment, and every scan stores an **auditable evidence bundle** (photos + 3D + verdict). And **fingerprint re-verification** means the piece enrolled at origination must be the piece returned — a swap is caught even if the branch appraiser is compromised.

**Q. Can it be fooled?**
A fake must match **both** the measured volume *and* the declared-karat density — impossible for a base metal without adding mass it doesn't have. The one realistic evasion is a **tungsten core** (matches density) — the known blind spot the conductivity coil closes. A bad capture yields **low-confidence**, never a false pass.

**Q. Throughput / scale?**
Seconds per item; one server handles thousands of scans a day. Models are small and versioned — retrain centrally, push a checkpoint; no branch re-tooling.

**Q. What about karat precision?**
Density gives a **coarse** karat estimate (bands overlap, and our volume error maps to density error). It reliably flags gross karat over-statement (e.g., 22K sold as 24K) and gross fakes; it is **not** a lab-grade assay — we're explicit about that. Conductivity + hallmark OCR are the roadmap for tighter karat.

**Q. Biggest risk / what's left?**
More real data is the main lever (12 pieces today). Everything else — conductivity, hallmark OCR, wiring fingerprint into the app UI — is engineering with a known path, no research breakthrough required.

---

## CODE MAP — where each stage lives (for "show me the code / how is it built" questions)

Say it as: *"It's one Python pipeline — `web/pipeline.py:run_images_charuco()` runs all five stages; each stage is its own small, testable module."*

**① Capture & board geometry** — `src/charuco.py`
The printed ChArUco board: detect it, recover each photo's camera **pose + metric scale**, and **calibrate the phone's focal length** from the board itself. Key fns: `BoardSpec`, `detect_board`, `estimate_pose_cm`, `calibrate_focal`. (Uses OpenCV's aruco module for detection; the cm-native pose + focal-from-board wrapper is ours.)

**② Segmentation (silhouettes)** — `src/segmentation/train_real.py` (+ inference in `web/pipeline.py`)
Trains the silhouette net — a **U-Net with a SegFormer MiT-B2 encoder** (`segmentation_models_pytorch`) — on board-cropped real photos with heavy augmentation → `runs/seg_real/best.pt`. At run time, `Pipeline.segment_board()` crops the board region, runs the net, and pastes the mask back to full-frame.

**③ Space carving (3D reconstruction)** — `src/carving/space_carving.py`  ← *the file a judge means by "the 3D algorithm"*
Our own NumPy visual-hull engine: `VoxelGrid`, `carve()` (projects every voxel into every view and keeps it only if inside the silhouette), `shape_descriptors()`, `view_geometry()`, and `orient_above()` (the planar-board pose-flip fix). The **smooth 3D surface** you see = `web/pipeline.py:_hull_mesh_payload()` (fine re-carve → scikit-image **marching-cubes** → Taubin smoothing).

**④ Correction (rough hull → true volume)** — `src/regressor/`
`carve_real.py` turns the real objects into training rows (hull volume + shape features + true volume from weight ÷ density); `train_real_regressor.py` fits a **gradient-boosted** correction → `runs/regressor/correction_capture.joblib`; `gen_capture_data.py` (in `src/synth/`) makes the procedural shape-prior data.

**⑤ Screening (the verdict)** — `src/density.py`
Density-band verdict (`assess`) + reverse **karat look-up** (`nearest_karat`). Companion capabilities: `src/fingerprint.py` (enroll / re-verify a piece — custody check) and `src/fusion.py` (combine density + magnet + conductivity + hallmark — roadmap).

**Orchestration & app**
- `web/pipeline.py → run_images_charuco()` — the end-to-end flow (detect → calibrate → pose → segment → carve → correct → density).
- `web/app.py` — FastAPI backend (phone app + website demo endpoints).
- `web/static/` — `app.html` (phone capture), `index.html` (website), `voxel_viewer.js` (interactive 3D).
- `src/validate_real.py` — runs the whole pipeline on the real objects and reports accuracy (how we got the numbers).

**Tools we use vs. code we wrote:** OpenCV (board/pose), PyTorch + segmentation-models (the net), scikit-learn (the correction), scikit-image (the display mesh) are **off-the-shelf**; the **carver, the freehand board pipeline, the hull→volume correction, and the real-photo fixes are ours.**

---

## APPENDIX — numbers cheat-sheet (say these confidently)
- Seg IoU **0.921** (unseen real views) · Volume **~8% median / ~1–2% re-scan** · **12/12** genuine PASS · fake FAILs by **~2×**.
- Densities: gold **19.3**, 22K **17.7**, plated brass **8.5**, tungsten **19.25** (blind spot).
- Cost: capture = **one printed page**; XRF gun = **₹8–35 lakh**; marginal cost/scan **≈₹0** (central GPU).
- **Built** on **324 synthetic UE5 renders** (0 g real gold to develop); shipped models **fine-tuned + anchored on the real objects** and validated leave-one-out.
- **If the live demo fails:** show `deck/` screenshots / the site's real-gold gallery + `hull_compare.png`; the pipeline runs server-side and offline.
