# Lumina (Spurious-Gold)

**Live site: https://spurious-gold-site.vercel.app/**

![The Lumina capture station](site/assets/img/og.jpg)

Lumina screens pledged gold for plated, hollow and under-karat fakes without cutting it.
Photos of the piece on a printed ChArUco board give its **metric volume**; the volume and the
**weight** give its **density**; the density is checked against the **declared karat**.

Full design, rationale and build log: [plan.md](plan.md).

## Results on real gold

18 real pieces were photographed with a phone. The volume figures use the 12 with exact weights.

| Measure | Result |
|---|---|
| Volume error on a piece the correction never saw (leave-one-object-out) | **9.3% median**, 10.3% mean, 14.8% at the 90th percentile; 11 of 12 within 15% |
| Segmentation IoU on unseen views | 0.92 |
| Genuine pieces that pass the density screen | 12 of 12, each judged by a correction that never saw it, at the 25% volume uncertainty used for phone captures |

The figures are recomputed from the committed data by `tests/test_accuracy_claims.py`. The
correction is deliberately simple: log(true / hull volume) is a straight line in log hull volume and
log flatness. An earlier gradient-boosted correction scored 7.75% median, but only on one exact set
of outlines; outlines differing by about a pixel at the edge moved it to 15-19%. This one stays at
9-10% on all of them. Two cautions: twelve pieces is a small sample, and these two measurements were
chosen on the same twelve.

## How it works

1. **Capture.** 6 or more photos of the piece on the board. The board gives each camera's focal length and position in centimetres.
2. **Segment.** A U-Net (MiT-B2) outlines the piece in every photo.
3. **Carve.** Voxels outside the outlines are removed, leaving the visual hull.
4. **Correct.** A three-number formula fitted on real gold maps hull volume and flatness to true volume.
5. **Screen.** Weight / volume is compared with the declared karat's density band.

## What it can and cannot do

- **Catches:** gold-plated base metal, hollow pieces, and lead cores in 18K to 24K items (large density gap).
- **Cannot catch a tungsten core:** 19.25 g/cm³ against gold's 19.32. An eddy-current conductivity probe is the planned complement.
- **Cannot tell lead from 10K gold:** lead (11.34) sits inside the 10K band.
- **Is not a karat assay.** It needs a declared karat, and neighbouring bands are close compared with the volume error.
- **Chains and filigree** are out of scope: the hull fills the gaps between links.

## Setup

```powershell
python -m venv .venv          # Python 3.11
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Print-ready ChArUco board (print at 100%, then MEASURE a square):
python -m src.charuco --out board.png
```

The GPU stack is installed separately; see the comments in `requirements.txt`.

### Tests

```powershell
pip install pytest
python -m pytest tests -q
```

They need neither a GPU nor the trained weights, and also run on GitHub for every push to `main`.
They cover the density rules, carving and board pose against known answers, the accuracy figures
above, and that the website's calculator agrees with the Python.

### Run the app

The app runs the whole pipeline locally. It needs trained weights under `runs/`, which are not in
this repository because of their size: train them with `src.segmentation.train`,
`src.segmentation.train_real`, `src.regressor.train` and `src.regressor.train_real_regressor`.

```powershell
pip install fastapi "uvicorn[standard]" python-multipart
python -m uvicorn web.app:app --host 127.0.0.1 --port 8080   # http://localhost:8080
```

`start_demo.bat` does the same in one click. `start_field.bat` serves it over HTTPS on the local
network, so a phone can open `/app` and capture directly.

### The public site

`site/` is a static page with no build step: `python -m http.server 5175 --directory site`.

## Repo layout

```
site/              the public website (static, three.js)
web/               FastAPI app: pipeline.py (segment, carve, correct, screen), phone capture, turntable
src/
  charuco.py       board: generate / detect / pose / calibrate (metric scale)
  density.py       density vs declared karat: the screening rule
  carving/         space carving
  segmentation/    U-Net training, synthetic then real
  regressor/       hull volume -> true volume
  fingerprint.py   enroll a piece, re-verify it later (custody swaps)
  recon/           3D reconstruction benchmarks and the display mesh
  synth/           procedural shapes and training-data generation
dataset/           real captures with masks, synthetic renders, regressor tables
firmware/          ESP32 turntable
research_notes/    why newer 3D methods were not used for the measurement
tests/             automated tests
```

## Earlier synthetic results (v2, 2026-07-05)
Dataset: **27/27** jobs — 9 objects × 3 variants × 12 calibrated views (Version-A
open-table, FOV-agnostic tight-crop, GI-settle).

| | Seg val IoU | UE-holdout volume err (median) | End-to-end holdout (`Upload_5996235`) |
|---|---|---|---|
| v1 baseline | 0.950 | 12.6% | — |
| **v2 (this build)** | **0.959** | **9.4%** (honest, unseen object) | mask IoU **0.953**, vol err **9.4% median** |

- **Segmentation** (`runs/seg/best.pt`): U-Net / MiT-B2, val IoU **0.959** on the held-out
  object — beats v1's 0.950.
- **Correction regressor** (`runs/regressor/correction.joblib`): the honest end-to-end
  holdout (seg **and** regressor exclude the object, predicted masks) is **9.4% median**
  volume error — **beats 12.6% and meets the ≤10% target**. Full metrics land in
  `runs/eval_pipeline_v2.json` and `runs/regressor/stats.json` when you run the evaluation.
- **Leave-one-object-out median across all 9 objects is 16%**, dragged down by one
  pathological shape (`Upload_4617313`, a ring with a huge central hole → visual-hull
  ratio 2.5, the only such extreme in the set). Tiny sub-0.1 cm³ items are flagged
  LOW CONFIDENCE (voxel under-resolution) rather than given a spurious number.
- What fixed the regressor (was 32.6% on v2): (1) replaced scale-dependent
  `silhouette_area_px` features with crop-/yaw-invariant hull descriptors; (2) aligned
  the procedural training geometry to the real UE carving config (radius/bounds/voxel/
  allow_miss + drop-occluded-view policy); (3) upweighted the real rows so the correction
  is calibrated to real jewelry.

Plated-brass screening (the headline use case) flags **FAIL** robustly regardless of the
residual volume error, because the density gap to gold is ~2× (brass ≈ 8.5 vs 22K ≈ 17.65).

## Making synthetic renders with Unreal Engine

There are **two Claude Code sessions**, because each needs different tools:

| Session | Where it runs | Has these tools | Does |
|---|---|---|---|
| **UE render session** | launched from the in-editor **Terminal** plugin, in the UE project root | Unreal MCP tools (`http://127.0.0.1:8000/mcp`) | drives Unreal, generates the synthetic dataset |
| **ML session** | this repo | normal file/Python tools | trains segmentation, runs space-carving, density logic, demo |

They share the **filesystem**: the UE session writes renders + ground-truth into a dataset
folder; the ML session reads it. A single session cannot do both — the UE tools only load
when Claude is launched from the project that generated the `.mcp.json`.

### UE side — one-time setup (do these in the editor)

1. **Restart the editor** so the newly enabled plugins load (`PythonScriptPlugin`,
   `MovieRenderPipeline`, `EditorScriptingUtilities`, `SequencerScripting`).
2. Editor Preferences -> **Model Context Protocol** -> enable **Auto Start Server**
   (or run `ModelContextProtocol.StartServer` in the console).
3. Console: `ModelContextProtocol.GenerateClientConfig ClaudeCode`
   -> writes `.mcp.json` into the project root.
4. Launch Claude from the in-editor Terminal (your startup command already does this).
   Approve the `unreal-mcp` server, then verify with: *"spawn a cube at the origin"*.
