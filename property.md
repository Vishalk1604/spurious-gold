# Capture-setup VERSIONS — pick one, then say "continue"

## ⛔ FOV BLOCKER (2026-07-05) — USER ACTION NEEDED ON WAKE
Viewport FOV is stuck at **90**; the dataset must be **FOV 50** (Version A + all prior data).
Cause: **`EditorAppToolset.SetCameraTransform` resets the viewport FOV to default 90** — before
using it, plain `CaptureViewport(captureTransform=...)` read 50; after, everything reads 90, and
SetCameraTransform can't restore it. There is NO MCP tool to set viewport FOV.
**→ On wake: click the main perspective viewport, run console `FOV 50`.** Then capture auto-resumes.
**Capture flow correction:** do NOT use SetCameraTransform (it breaks FOV). Use
`CaptureViewport(captureTransform=pose)` with the double-capture + settle (2.5–3 s) — this preserves
the user-set FOV 50 AND lets TSR/Lumen converge. (The 6.5 s SetCameraTransform idea is abandoned.)
Capturing at FOV 90 is REJECTED (objects too small in frame → low mask/carve detail).


**New scene (2026-07-05, per user):** NO walls (3 walls moved to z=-10000), all non-target
objects moved out of view (z=-10000), object sits on the **Foundation** flat block (table),
camera rig unchanged, **board-less** (scale from camera poses). Capture flow now:
`SetCameraTransform(pose)` → **wait 6.5 s** (Lumen/TSR converge) → `CaptureViewport`.

Reference object for tuning: **GoldItem** (axe pendant). Preview images per version in
`version_review/v<X>/` and side-by-side in `version_review/compare.png`
(rows = versions, cols = nadir / el45 / el18).

Goal: **even / soft, no harsh shadow.** When you pick a version, I set ALL objects'
captures to that lighting recipe and build the full dataset + demo.

| Version | Lighting recipe | Look | Verdict |
|---|---|---|---|
| **A** | skylight 4, softbox(RectLight top) 20, sun 1, fills 1 | Even, gold bright; soft contact shadow on table | ✅ candidate |
| **B** | softbox 60, skylight 2, sun 0.3, fills 0.5 | Soft top light, slightly softer shadow than A | ✅ candidate |
| **C** | skylight 6, softbox 6, sun 0, fills 0 | Pure ambient — too DARK / underexposed at fixed exposure 7.5 | ❌ reject |

**Notes / next tuning ideas (routine keeps trying these until you pick):**
- Soft contact shadow under the object remains in A/B (object rests on table). To reduce:
  raise object slightly off the table, or brighten the table material, or add a bottom fill.
- The PPV FixedExposure is 7.5; even-lighting versions may want exposure re-tuned
  (note: runtime PPV exposure edits are no-ops on this viewport — must set + save the PPV asset).
- Try: (D) A + a bounce/bottom fill to kill the shadow; (E) brighter table (M_Foundation)
  so the object pops with minimal shadow; (F) exposure tweak on A.

## Chosen version
**A** (chosen by user 2026-07-05). Recipe: **skylight(FillSky) 4, softbox(Softbox_Top RectLight) 20,
sun(KeyLight) 1 @ pitch −55/yaw 160, front fills 1, FixedExposure PPV 7.5.** Open-table scene,
board-less. → Routine now MASS-PRODUCES the full dataset with this recipe and trains to high accuracy.
Variants differ by object yaw only (0 / +25 / −40) — lighting stays Version A for all.
