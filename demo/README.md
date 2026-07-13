# Demo packages

Each `demo/<object>/` folder is a self-contained capture the site can run:
`view_00..11.png` (calibrated RGB) + `cameras.json` (K/R/t per view) +
`truth.json` (`volume_cm3`, optional `weight_g`/`declared_karat`).

## Run it
1. Launch the site (one click): **`start_demo.bat`** at the repo root, or:
   `.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8080`
2. Open http://127.0.0.1:8080 and click **▶ Load bundled demo (GoldItem)**
   (or drag the `demo/GoldItem/` folder onto the drop zone).

The pipeline runs in-process: segment each view → space-carve the visual hull →
correction regressor → predicted volume → (with weight+karat) density verdict.
`truth.json` supplies a genuine 22K weight by default; type a weight/karat before
clicking to override it.

## GoldItem — try these weight scenarios (declared 22K)
True mesh volume = **1.2636 cm³**. Weight = density × volume:

| Scenario | Density (g/cm³) | Weight to enter | Expected verdict |
|---|---|---|---|
| Genuine 22K gold | ~17.65 | **22.3 g** (default) | PASS-with-caveat |
| Genuine 24K gold | 19.32 | **24.4 g** | PASS-with-caveat |
| **Gold-plated brass** | ~8.5 | **10.7 g** | **FAIL** (density far below band) |
| Hollow / underweight | — | **14 g** | FAIL |
| Tungsten core | 19.25 | **24.3 g** | PASS-with-caveat (density ≈ gold — the honest blind spot) |

## Numbers (v2, see `runs/eval_pipeline_v2.json`)
The site now runs the **v2** segmentation (val IoU **0.959**) + correction
regressor. GoldItem predicts **~1.275 cm³** vs **1.2636 cm³** (~1 %) — but note it
is one of the 9 objects the shipped regressor was fit on, so that is effectively
in-sample. The **honest unseen-object** accuracy is the held-out eval on
`Upload_5996235`: mask IoU **0.953**, end-to-end volume error **9.4 % median**
(predicted masks + a regressor that never saw the object). The plated-brass **FAIL**
— the headline screening use case — is robust regardless, because the density gap
is ~2×.
