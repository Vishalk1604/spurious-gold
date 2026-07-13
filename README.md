# Spurious-Gold

Detect coated/fake gold during gold-loan appraisal from **multi-angle photos + weight**.
Estimate an item's **metric volume** from images on a ChArUco board, combine with the
given **weight** to get **density**, and screen against the **declared karat**.

Full design and rationale: [plan.md](plan.md).

## How the two pieces talk to each other

There are **two Claude Code sessions**, because each needs different tools:

| Session | Where it runs | Has these tools | Does |
|---|---|---|---|
| **UE render session** | launched from the in-editor **Terminal** plugin, in the UE project root | Unreal MCP tools (`http://127.0.0.1:8000/mcp`) | drives Unreal, generates the synthetic dataset |
| **ML session** | this repo (`E:\Spurious-Gold`) | normal file/Python tools | trains segmentation, runs space-carving, density logic, demo |

They share the **filesystem**: the UE session writes renders + ground-truth into a dataset
folder; the ML session reads it. A single session cannot do both — the UE tools only load
when Claude is launched from the project that generated the `.mcp.json`.

## UE side — one-time setup (do these in the editor)

1. **Restart the editor** so the newly enabled plugins load (`PythonScriptPlugin`,
   `MovieRenderPipeline`, `EditorScriptingUtilities`, `SequencerScripting`).
2. Editor Preferences -> **Model Context Protocol** -> enable **Auto Start Server**
   (or run `ModelContextProtocol.StartServer` in the console).
3. Console: `ModelContextProtocol.GenerateClientConfig ClaudeCode`
   -> writes `.mcp.json` into the project root.
4. Launch Claude from the in-editor Terminal (your startup command already does this).
   Approve the `unreal-mcp` server, then verify with: *"spawn a cube at the origin"*.

## ML side — setup (this repo)

```powershell
# Python 3.11 is being installed via winget. Then:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate a print-ready ChArUco board (print at 100%, then MEASURE a square):
python -m src.charuco --out board.png
```

Week 2 ML stack (GPU) is installed separately — see comments in `requirements.txt`
(PyTorch CUDA 12.8 build for the RTX 5060 / Blackwell).

## Demo website (localhost)

A FastAPI app runs the full pipeline in-process (segment → space-carve → correction
regressor → density verdict) and serves a single-page UI.

```powershell
.\.venv\Scripts\python.exe -m pip install fastapi "uvicorn[standard]" python-multipart
# NOTE: the Unreal Editor's MCP server owns :8000, so serve the site on :8080
# (use --port 8000 only when the editor is closed).
.\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8080
# open http://localhost:8080
```

Then either **drag a capture folder / .zip** (needs `cameras.json` + `view_XX.png`,
optional `meta.json`/`truth.json`) onto the drop zone, or click **▶ Load bundled demo
(GoldItem)**. The result card shows **predicted volume, the true volume, and the % accuracy**;
enter a **weight + declared karat** to also get a **density verdict** (GENUINE / PASS-with-caveat /
SUSPICIOUS / FAIL). Scenario weights for the demo are in [`demo/README.md`](demo/README.md).

The app loads the newest checkpoints it finds — `runs/seg/best.pt` + `runs/regressor/correction.joblib`
if present (v2), else the `runs/seg_v1` / `runs/regressor_v1` baseline.

### Results snapshot (v2, 2026-07-05)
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
  volume error — **beats 12.6% and meets the ≤10% target**. Full metrics:
  [`runs/eval_pipeline_v2.json`](runs/eval_pipeline_v2.json), [`runs/regressor/stats.json`](runs/regressor/stats.json).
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

### One-click demo
Double-click **`start_demo.bat`** (repo root): frees :8080, boots the site on the v2
model, opens the browser. It never touches :8000 (the Unreal Editor's MCP server).

## Repo layout

```
plan.md            full plan + build status
requirements.txt   Week-1 CV deps; ML stack: torch cu128 + segmentation-models-pytorch + scikit-learn
src/
  charuco.py       ChArUco board: generate / detect / pose / calibrate  (metric scale)
  density.py       density = weight/volume -> verdict vs declared karat (screening logic)
  carving/         space carving (cm units, allow_miss) + validate_ue.py (UE ground-truth check)
  synth/           procedural shapes + exact silhouette rasterizer + regressor data gen
  regressor/       V_hull -> V_true correction (GBM), runs/regressor/correction.joblib
  segmentation/    U-Net (MiT-B2) trainer: python -m src.segmentation.train [--smoke]
dataset/
  renders/         UE photoreal set: 9 objects x 3 variants x 12 views (RGB+mask+K,R,t+V_true)
  regressor/       synth_hull_data.csv + ue_hull_data.csv
  tools/           UE capture driver + tool-result processors (see plan.md "as built")
runs/              seg + regressor checkpoints (seg_v1/regressor_v1 = baseline)
web/
  app.py           FastAPI: GET / (SPA), /health, POST /predict, /demos, /predict_demo
  pipeline.py      in-process seg -> carve -> correct -> density; loads model once
  static/index.html  single-page UI (drag-drop upload, weight/karat, result card)
demo/
  GoldItem/        packaged capture (12 views + cameras.json + truth.json) for one-click demo
  README.md        scenario weight table (genuine / plated / hollow / tungsten)
```

## What this can and cannot do (be honest in the pitch)
- **Catches:** gold-plated base metal, hollow fakes, lead cores (large density gap).
- **Cannot catch:** a **tungsten** core (19.25 ~= gold 19.32) — recommend a cheap
  eddy-current conductivity probe as the complement.
- **Requires a declared karat** to set the expected density band.
