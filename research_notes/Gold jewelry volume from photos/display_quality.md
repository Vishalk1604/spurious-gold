# Making the 3D model look like the piece, without breaking the volume (Dec 2026)

## Bottom line

Visual quality and volume accuracy are two different problems. They should be solved by two different outputs from the same capture.

- **The measurement stays where it is.** The hull plus the 3-feature correction gives a 7.75% median new-piece error. No method we benchmarked beats it on this data (see `gaussian_splatting.md`, `neural_implicit_surfaces.md` and the bench in `src/recon/`).
- **The viewer gets a separate display mesh.** It is built from the same carve, shaped by the height cap, smoothed, scaled so its volume equals the volume the screen reports, and coloured from the capture photos.
- This runs in **4–90 s per piece with no new dependencies**. Coins, bars and the nugget go from voxel pyramids to recognisable objects carrying their real faces and engraving.
- Gaussian splatting is worth adding later, but only as an **appearance layer on top of** this mesh, never as the source of the number.

Prototype: `src/recon/display_mesh.py`. Local viewer: `site/lab/` (served by the `lumina-vercel-site` launch config at `/lab/`; not deployed).

## Why today's model looks wrong

1. **Voxel staircase.** The viewer draws surface voxels (cubes) or a marching-cubes surface of a binary grid.
2. **Ghost volume.** With one top view plus ~45° views, the visual hull is the *largest* shape consistent with the silhouettes. Flat pieces become pyramids or lenses (coins 2.8–3.0×, bar 3.3× the true volume). Thin one-voxel "roofs" also cover ring holes.
3. **No appearance.** A uniform gold material hides the very thing an appraiser recognises: the coin face, the hallmark, the engraving.

## What the display mesh does (`src/recon/display_mesh.py`)

1. **Hull.** Fine strict hull at 0.1 mm, after inconsistent-view rejection, plus the silhouette height cap at τ = 0.98. The cap removes the ghost above flat pieces (coin 12: 1.26 → 0.35 cm³).
2. **Smooth surface.** Gaussian-blurred occupancy (σ = 1 voxel), marching cubes, then 10 Taubin iterations. This removes the staircase and the thin roofs without shrinking the shape.
3. **Volume-consistent.** Heights are scaled about the board plane so the closed mesh encloses the target volume. Scaling only z keeps the top-view footprint, the most reliable silhouette, exactly as captured. A morphological "opening" (rounding) step was tried first, but it barely moves the volume (0.1–0.6 mm radius before it starts eating the footprint), so z does the work.
4. **Photo colour.** Each vertex takes colour from every photo that sees it:
   - visibility from a splatted z-buffer at ¼ resolution;
   - only pixels inside the eroded segmentation mask, so no board colour bleeds in;
   - weighted by (n·v)³, i.e. how squarely each camera sees that vertex;
   - with per-view exposure gains, and the unseen underside filled by diffusion.
5. **Viewer looks.** In the lab page:
   - "Gold + photo detail": photo luminance modulates a metallic gold base, so engraving and relief come from the capture and reflections come from the material. This looks most like a product shot.
   - "Photo colours" uses the raw photo colours.
   - "Plain gold" is the untextured material.

## Measured on the real captures (seg masks unless noted; target = weight / nominal density)

| Piece | Views | Hull / true | Capped / true | Height scale | Silhouette IoU, hull → display | Photo coverage | Time |
|---|---|---|---|---|---|---|---|
| 12 coin | 7 | 2.81× | 0.78× | ×1.29 | 0.938 → 0.941 | 55% | 5 s |
| 11 coin | 7 | 2.97× | 1.12× | ×0.93 | 0.919 → 0.924 | 56% | 6 s |
| 10 bar | 7 | 3.34× | 1.76× | ×0.59 | 0.928 → 0.928 | 58% | 7 s |
| 09 nugget | 7 | 1.10× | 1.07× | ×0.96 | 0.856 → 0.849 | 79% | 7 s |
| 01 ring | 6 | 1.26× | 1.19× | ×0.87 | 0.759 → 0.720 | 80% | 11 s |
| 04 ring | 6 | 1.86× | 1.84× | ×0.56 | 0.845 → 0.604 | 63% | 11 s |
| 05 bangle | 7 | 1.66× | 1.63× | ×0.63 | 0.420 → 0.305 | 87% | 75 s |
| 05 bangle, hand masks, all views kept | 7 | 3.04× | 2.96× | ×0.36 | 0.725 → 0.381 | 82% | 88 s |

What the table says:

- **Flat pieces (coins, bar) and blobs (nugget):** the display mesh agrees with the photos as well as the hull does (IoU unchanged or better), while enclosing the right volume. The visual change is dramatic: the pyramid becomes a coin with its portrait or rose, and the bar shows its embossing.
- **Bands (rings, bangles):** the z-only scale is a heuristic, and side-view agreement drops (ring 04 0.85 → 0.60). They look right from the top but come out flatter than they are. The hull's excess on bands is not a thin wedge we can shave off: the missing information is the band's cross-section, which ~45° views cannot see. The station's 20° low ring is the real fix.
- **Bangle 05 exposes two input problems, not a method problem:**
  - with seg masks, the strict hull keeps only half the bangle (mask IoU 0.42);
  - with hand masks, view rejection drops the top view and the hole fills in (5.66 cm³).

  Keeping every view gives the whole open cuff. Both feed the measurement too.
- The display volume **equals the target by construction**. This does not make the measurement more accurate. In production the target must be the corrected volume the screen reports, so the shape carries that same ~8% median error. In this prototype it is weight / nominal density, to show the shape a correct number produces.

## Options for going further, ranked

| Option | Looks | Volume | Cost on this laptop | Verdict |
|---|---|---|---|---|
| **Display mesh (above)** | Large gain; real faces and engraving | Matches the reported number exactly | Done; seconds, no new deps | **Ship in the viewer** |
| Robust colour: weighted median across views, highlight rejection | Removes the blotches on rings (dark reflections of board and cameras) | None | Hours | Next small step |
| Hull-initialised Gaussian splats (GaussianObject-style: points sampled inside the hull, mask loss keeps them there; VisDom adds a visibility constraint) | Photoreal, view-dependent gold shine | None; appearance only, the mesh keeps the number | gsplat has no Windows wheel for RTX 50 (sm_120): build from source with CUDA 12.8, or run in WSL2 | Worth a spike after the mesh ships. Disable diffusion "repair" (it invents detail) and keep the orbit near the captured elevations |
| Reflective splats / surfels (Ref-Gaussian, Spec-Gloss Surfels, Ref-DGS) | Best gold appearance in papers | Surface quality untested at 6–9 views | Needs ~100 views | Only with the station: 9 cameras × 5 turntable steps = 45 views |
| Surface GS (PGSR, 2DGS) for geometry | Good | Possible gain **only** with dense views; 3-view DTU error ~0.9–1.4 mm, larger than a coin's thickness | Same build issue | Re-benchmark once station captures exist |
| Generative image-to-3D (Pixal3D with posed views, TRELLIS.2, Hunyuan3D) | Beautiful | **Invented**, not measured | Mostly >8 GB VRAM | Never as evidence; at most a labelled illustration |

## What actually improves the volume

In order of expected effect on the 7.75% median error:

1. **Mask quality.**
   - The seg model's 0.92 IoU and individual bad masks are the largest error source; bangle 05 shows how one bad mask destroys a hull.
   - Retrain or relabel the flagged masks: hand 03, 09, 16; seg 04.
   - Fix view rejection so it never drops the top view.
2. **Low-elevation views (the station's 20° ring) and turntable steps.** These remove the height ambiguity that inflates coins, bars and bands. They also make photometric surface methods viable at all.
3. **Lighting for segmentation.** Cross-polarised light makes gold go nearly black against a bright board. That is ideal for masks but bad for texture, so capture one polarised and one diffuse frame per view (see `capture_side.md`, Q3). The diffuse dome frame feeds the display colours.
4. **Only then: surface GS or neural SDF**, benchmarked against the hull + correction with the same leave-one-object-out test.

## Next steps

1. Wire `display_mesh` into the web pipeline. Replace the voxel cubes with the display mesh, scaled to the **corrected** volume, and use a 0.2 mm display voxel for large pieces so bangles build in seconds.
2. Robust (median) colour aggregation.
3. Fix the view-rejection bug for bangles.
4. Optional spike: gsplat in WSL2, initialised from the display mesh, for a photoreal turntable.

## Sources

- GaussianObject: visual-hull initialisation from masks, 4 views — [arXiv 2402.10259](https://arxiv.org/html/2402.10259v4)
- VisDom: visibility-constrained visual hull for sparse-view splats — [arXiv 2606.20531](https://arxiv.org/html/2606.20531)
- Ref-Gaussian (ICLR 2025) — [arXiv 2412.19282](https://arxiv.org/pdf/2412.19282); Spec-Gloss Surfels — [arXiv 2510.02069](https://arxiv.org/html/2510.02069v3); Ref-DGS — [arXiv 2603.07664](https://arxiv.org/html/2603.07664v2); SpecTRe-GS (CVPR 2025), which notes that SH appearance overfits with few views — [paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Tang_SpecTRe-GS_Modeling_Highly_Specular_Surfaces_with_Reflected_Nearby_Objects_by_CVPR_2025_paper.pdf)
- Seamless texturing from calibrated photos (Waechter-style view selection + colour adjustment, used by OpenMVS) — [ar5iv 2011.00870](https://ar5iv.arxiv.org/html/2011.00870); DiffTex (differentiable texturing, TOG 2025) — [arXiv 2509.23336](https://arxiv.org/html/2509.23336v1)
- RTX 50 / sm_120 extension builds on Windows — [PyTorch forum thread](https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099)
- Earlier notes in this folder: `gaussian_splatting.md`, `neural_implicit_surfaces.md`, `image_to_3d_models.md`, `capture_side.md`.
