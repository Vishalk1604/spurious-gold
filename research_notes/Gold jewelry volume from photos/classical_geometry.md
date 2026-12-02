# Classical geometric methods to tighten a silhouette visual hull and recover thickness of small gold items (6–7 calibrated views, metric volume)

Scope note: notes cover non-learned or lightly learned geometry (visual-hull theory, photo-consistency carving and MVS, silhouette-constrained variational priors, silhouette-based pose refinement and probabilistic hulls, differentiable-silhouette and template fitting, photometric and specular cues, and published volume-metrology numbers). Many "Inferences" below rest on a small exact-silhouette simulation I ran (described once here so the writer can quote it):

- **Simulation setup (own work, Dec 2026):** perspective pinhole cameras 280 mm from the object, aimed at it: 1 top-down camera plus N cameras evenly spaced in azimuth at a fixed elevation θ (angle above the board plane). Silhouettes are exact: a voxel is "inside" view k if the line from camera k through the voxel centre hits the true object. Voxels are 0.1 mm (0.25 mm for the bangle) and clipped to z ≥ 0 (above the board). Objects: coin, disc R = 10.2 mm, t = 0.8 mm (0.26 cm³, about 5 g of 24K); bar, 22 × 14.7 × 0.8 mm; ring lying flat, outer radius 10 mm, inner radius 8.75 mm, height 4 mm, rectangular profile; thin bangle lying flat, radial width 3 mm, height 1 mm, mean diameter 65 mm. "Strict" means all views must agree; "all-but-one" means a voxel may fail one view, which is the production rule.

---

## Q1. Theory: how does visual-hull (VH) volume excess depend on the number and elevation of views? What is the excess for a thin disc seen only from the top and at about 45°?

### Takeaway
For flat items, adding azimuths at the same elevation does almost nothing. The ghost volume is set by elevation. A simple closed form fits the simulation within about 3%: **V_hull/V_true ≈ 1 + tanθ · d̄ / t**, where d̄ is the mean distance-to-boundary of the top-view footprint (R/3 for a disc, w/4 for a band) and t is the thickness. For the 5 g coin this predicts **5.2× at 45°**, **3.4× at 30°** and **2.5× at 20°**. Silhouettes alone would need views below about 1.5° elevation to get within 10% for a 0.8 mm coin, so for coins and bars the VH is fundamentally unable to measure thickness. The "all-but-one" rule adds another 20–45% of ghost on top.

### Cited Findings
- Laurentini (IEEE TPAMI 16(2):150–162, **1994**) defined the visual hull. Only those parts of the object surface that also lie on the VH surface can be recovered from silhouettes, and the VH depends on the region of allowed viewpoints, not only on the object. — [Scilit record](https://scilit.com/publications/5f576695135ebb0a0d8b1e5210e7385b); [Wikipedia: Visual hull](https://en.wikipedia.org/wiki/Visual_hull)
- Laurentini also published "How many 2D silhouettes does it take to reconstruct a 3D object?" (CVIU 67(1), **1997**). It is listed in his group's publications, but I did not retrieve its content. — [Politecnico di Torino VH page](https://cgvg.polito.it/vhull.html)
- The size of the inferred VH decreases monotonically with the number of images. Even infinitely many images cannot model all concavities. — [Slabaugh et al., survey of volumetric scene reconstruction (~2001)](https://www.cs.columbia.edu/~allen/PHOTOPAPERS/SlabaughSurveyVolum.pdf)
- With only a few cameras the VH is "much larger than the true scene". Occluding solids also enlarge it. — [arXiv 1105.3270 (2011)](https://arxiv.org/pdf/1105.3270)
- Uneven camera distribution makes the VH deviate from the real shape even when the camera count is the same. The patent proposes camera count plus distribution as a reliability index. — [US patent 10657703](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10657703)
- **Sphere numbers:** the VH of a sphere from three orthogonal views is **11.9% larger** than the sphere. In real trials the VH volume was **101.4–102.8%** of the true volume for the largest sphere and **105.8–107.6%** for the smallest, an excess the author attributes to spatial quantisation. — [K. Forbes, PhD thesis, UCT (**2007**)](http://www.dip.ee.uct.ac.za/~kforbes/Publications/PhD_KF_ScreenResPart1of2.pdf); [UCT record](https://open.uct.ac.za/handle/11427/8903). These come from a search-result excerpt; I could not open the PDF because of a TLS error.
- An octree-from-perspective-silhouettes study reports a sphere-volume ratio of about **1.056 with 18 views** and says the estimate improves with more views. The table was garbled in extraction, so treat the number cautiously. — [Srivastava & Ahuja, CVGIP (**1990**)](https://vision.ai.illinois.edu/html-files-to-import/publications/octree_perspective_silhouette_CVGIP_1990.pdf)
- On a turntable, **20 views** gave models whose volume was within **<1%** of models built from **360 views**. — [TU Wien, "On combining shape from silhouette and shape from structured light", CVWW (~**2002**)](https://cvl.tuwien.ac.at/wp-content/uploads/2014/12/cvww021.pdf)
- A human-body markerless-mocap study plots VH volume (mean, min, max over the capture volume) against the number of cameras, with the true body volume as reference. Only the figure caption was visible to me, not the data. — [Mündermann, Corazza & Andriacchi, J. NeuroEng. Rehab. 3:6 (**2006**), Fig. 2](https://jneuroengrehab.biomedcentral.com/articles/10.1186/1743-0003-3-6/figures/2)

### Inferences
- **Closed form for a thin flat item (own derivation, checked by simulation).** Take a footprint F of thickness t lying on the board, a top view, and a ring of views at elevation θ. A point at height z is projected onto the board shifted by z·cotθ toward each camera's azimuth, so the hull cross-section at height z is roughly F eroded by a disc of radius (z − t)·cotθ. Integrating gives an excess of tanθ·∫_F dist(x, ∂F) dA. The ratio is therefore ≈ 1 + tanθ·d̄/t:
  - Disc: d̄ = R/3, so the ratio is 1 + R·tanθ/(3t), and the ghost is a cone of height R·tanθ on top of the coin.
  - Rectangle with half-sides a ≥ b: the excess is tanθ·b²(2a − 2b/3).
  - Band of width w (bangle): the ratio is 1 + tanθ·w/(4h).
- **Simulation results (strict rule, 1 top + 5 views):**

  | Object | 30° | 45° | 60° | Closed form at 45° |
  |---|---|---|---|---|
  | Coin | 3.42× | 5.16× | 8.01× | 5.25× |
  | Bar | 3.15× | 4.69× | 7.29× | 4.57× |
  | Bangle (w3/h1) | 1.48× | 1.81× | 2.38× | 1.75× |
  | Ring (h4) | 1.13× | 1.17× | 1.22× | (not computed) |

  - Discrete azimuths help very little at 45°: the coin goes 5.16× (5 views) → 5.12× (6) → 5.05× (12).
- **"All-but-one" rule penalty (simulation, 45°):** coin 5.16× → **6.11×**, bar 4.69× → **6.20×**, ring 1.17× → **1.70×**, bangle 1.81× → **2.24×**. At 30° the ring goes 1.13× → 2.18×. The rule multiplies the ring's ghost by **about 4× at 45°** (17% → 70% excess) and **about 9× at 30°** (13% → 118%). The observed ~2.2× for rings is therefore probably mostly caused by this rule and by mask errors, not by limited views.
- **Lower elevation is what helps (simulation, coin):**

  | Views (1 top + …) | Coin ratio |
  |---|---|
  | 5 @ 45° | 5.16× |
  | 5 @ 45° + 1 @ 20° | 3.60× |
  | 5 @ 45° + 2 @ 15° | 2.61× |
  | 5 @ 20° | 2.53× |
  | 5 @ 10° | 1.74× |

  - The same configurations for the bangle: 1.81× → 1.59× → 1.34× → 1.31× → 1.17×. The ring stays at about 1.12× in all of them.
  - Getting below 10% excess for the coin needs tanθ ≤ 0.3·t/R, about **θ ≤ 1.4°**. That is not achievable while keeping the ChArUco board in view, so coin and bar thickness must come from non-silhouette cues (Q2, Q5, Q6).
- **Back-solving from observations.** The observed coin ratio of 3.2–3.7× implies an effective elevation of about **27–33°**, or masks tighter than truth. This suggests the "~45°" photos are in practice more oblique, or that segmentation erodes the rim.
  - The observed bangle ratio of 4–4.8× cannot come from geometry alone for a solid 3 × 1 mm band. Even at 60° the strict rule gives only 2.4×. Likely contributors are the all-but-one rule, mask over-segmentation of a thin structure, pose error over a 65 mm span, or **hollow construction**. Silhouettes can never reveal a hollow item, so it would need a separate cue (density or weight check, or X-ray or XRF).
- **Mask dilation sensitivity (simulation, coin, 45°).** Uniformly dilating every silhouette by 0.1 / 0.2 / 0.4 mm (1 / 2 / 4 px) raises the hull from 5.16× to 5.30× / 5.45× / 5.74×. So each 1 px of over-segmentation adds about **14% of the true coin volume** to the hull.
- **Mask quality versus the signal.** IoU 0.92 on a ~200 px coin corresponds to a boundary offset of about 4 px (0.4 mm). The thickness signal in a 45° silhouette is only t·cosθ ≈ 0.57 mm ≈ 5.7 px. As-is masks are too coarse to read thickness from silhouette extent (see Q4 and Q5).

### Gaps
- I did not retrieve Laurentini's 1997 CVIU results, or a published closed-form "VH volume excess versus number of cameras" for ellipsoids or general convex bodies. The sphere numbers above are the only quantitative literature values I found.
- I did not obtain the underlying numbers of the Mündermann 2006 figure.

---

## Q2. Photo-consistency carving, voxel colouring, plane sweep and PatchMatch MVS restricted to the VH: can they recover the height of a textured (embossed) top face under specular conditions? Which photo-consistency measures are robust?

### Takeaway
Photo-consistency is the right tool to remove the coin's cone-shaped ghost. Only the top face's height above the board is needed, which corresponds to a parallax of about 5–6 px between the top and 45° views. But classical Lambertian measures fail on specular gold, and published specular-robust measures are dated (2003–2005) with no metal-specific benchmarks. The most practical classical route is a **constrained plane sweep**. Model the coin's top face as a plane parallel to the ChArUco board, sweep its height, score with a robust, highlight-masked, gradient- or census-based cost over the VH footprint, and pick the best height. This is far better conditioned than free-form MVS.

### Cited Findings
- **Space carving** (Kutulakos & Seitz, IJCV **2000**): starting from a bounding volume, it removes voxels that are not photo-consistent. The result is the "photo hull", the maximal photo-consistent shape, which contains every photo-consistent scene. — [Kutulakos & Seitz, "A Theory of Shape by Space Carving" (PDF)](https://members.loria.fr/MOBerger/CoursVision/spaceCarving.pdf); voxel colouring and space carving surveyed in [Slabaugh et al. (~2001)](https://www.cs.columbia.edu/~allen/PHOTOPAPERS/SlabaughSurveyVolum.pdf)
- **Yang, Pollefeys & Welch** (ICCV **2003**): progressive space carving with a photo-consistency measure that works for both specular and diffuse surfaces under unknown lighting. It relies on reflected colours of most real surfaces being co-linear in RGB space and needs no light calibration or normal estimation. — [Yang et al. 2003 (PDF)](https://sreal.ucf.edu/wp-content/uploads/2017/02/Yang2003c.pdf); [UKY record](https://scholars.uky.edu/es/publications/dealing-with-textureless-regions-and-specular-highlights-a-progre/)
- **Isidoro & Sclaroff** (**2003**): a photo-consistency measure based on a multiset chamfer distance. It is robust to high within-view colour variance and accounts for projection angle. It also uses **contour-generator points** (where the VH touches the true surface) to select the carving threshold automatically, and compares measures with ROC curves. — [BU OpenBU record](https://open.bu.edu/items/33e0f1a8-9d54-4298-a816-54f3fe905542)
- **Jin, Soatto & Yezzi** (CVPR **2003**; IJCV 63:175–189, **2005**): for non-Lambertian scenes, shape cannot be decoupled from radiance, so image-to-image matching fails. They impose a rank constraint on the radiance tensor for mixed diffuse and specular surfaces and estimate shape and radiance jointly. — [UCLA CAM report 04-53](https://ww3.math.ucla.edu/camreport/cam04-53.pdf); [IJCV DOI](https://link.springer.com/doi/10.1007/s11263-005-6876-7)
- **Carved visual hulls** (Furukawa & Ponce, ECCV **2006**; IJCV **2009**): compute the VH, identify rims (where the VH touches the surface) by dynamic programming, then carve the VH with graph cuts to optimise photo-consistency. They cite state-of-the-art image-based modelling accuracy of about **1/200 of object size (1 mm on a 20 cm object)**, versus about 1/10,000 for laser scanners. — [SIGGRAPH history archive](https://history.siggraph.org/?p=99883); [IJCV 2009 via Unpaywall](https://unpaywall.org/10.1007%2Fs11263-008-0134-8)
- Cremers & Kolev (PAMI **2011**) report that, on a statue with complex reflectance, volumetric photo-consistency carving "leads to erroneous carving at thin parts and specularities". — [Cremers & Kolev, PAMI 2011 (PDF)](https://cvai.cit.tum.de/_media/spezial/bib/cremers_kolev_pami11.pdf)
- **PatchMatch MVS** depends on photo-consistency to score depth hypotheses, which leaves textureless regions incomplete. TAPA-MVS (ICCV **2019**) adds a per-pixel textureness measure of how far the score can be trusted. — [Romanoni & Matteucci, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Romanoni_TAPA-MVS_Textureless-Aware_PAtchMatch_Multi-View_Stereo_ICCV_2019_paper.pdf)
- Related PatchMatch MVS work:
  - Gipuma, a GPU PatchMatch (ICCV **2015**). — [Galliani et al. 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Galliani_Massively_Parallel_Multiview_ICCV_2015_paper.pdf)
  - **Planar-prior PatchMatch** (ACMP, **2019/2020**) embeds planar models into the matching cost because low-texture areas are usually planar. — [arXiv 1912.11744](https://arxiv.org/pdf/1912.11744)
  - Polarimetric PatchMatch MVS (**2023**) adds polarimetric consistency for textureless regions. — [arXiv 2311.07600](https://arxiv.org/pdf/2311.07600)
  - An ETH thesis treats specularities as noise on the reference camera and uses a multi-branch Siamese network to overcome them. — [ETH Research Collection](https://www.research-collection.ethz.ch/server/api/core/bitstreams/4c212ce0-3ef4-410e-9460-5bafdff2c7a0/content)
- **Implementation pointers:**
  - [COLMAP](https://github.com/colmap/colmap): PatchMatch stereo with geometric consistency; accepts known poses and masks.
  - [OpenMVS](https://github.com/cdcseacave/openMVS): densify, mesh and refine.
  - [ACMMP](https://github.com/GhiXu/ACMMP): multi-scale, planar-prior PatchMatch (TPAMI 2022 line of work).
  - All three accept fixed intrinsics and extrinsics, so ChArUco poses can be imported, and the depth range can be clipped to the VH.

### Inferences
- **Geometry of the coin top-face height measurement.** A height change Δz shifts a point by Δz·cosθ in a view at elevation θ, while the top-down view shifts it by almost nothing (perspective adds only Δz/H × radius ≈ 0.03 mm here).
  - At 45° and 0.1 mm/px, a 0.8 mm-thick top face shows about **5.7 px of parallax relative to the board**.
  - At 0.1–0.2 px matching precision per feature, that is about 0.014–0.028 mm, or **2–4% of thickness per feature**. Averaging hundreds of features on the plane reduces random error further, so systematic error dominates.
  - Because the board and the coin are in the same images, height relative to the board plane largely cancels camera-pose error. That cancellation is the main advantage over absolute MVS.
- **Constrained plane sweep, recommended over free-form MVS.**
  1. Parameterise the top face as z = t (or a low-order tilt).
  2. Warp each elevated view to the top view through the induced plane homography.
  3. Score with a highlight-masked cost. Use gradient-orientation NCC or census rather than raw colour NCC, and mask saturated or near-saturated pixels and pixels whose colour is far from the gold-albedo axis (in the spirit of Yang et al.'s RGB co-linearity).
  4. Pick t at the cost minimum, and add a sub-sample parabola fit.
  - This exploits the strongest available prior: the face is parallel to the board.
  - Restricting the sweep domain to the VH footprint and to 0 < t < R·tanθ (the ghost-cone height) removes outliers.
- Embossed designs supply the texture, but specular gold makes their appearance view-dependent: a relief edge can look bright in one view and dark in another. **Edge-location features** such as relief outlines and the rim are more view-stable than intensities, which suggests matching gradient or edge maps rather than intensities. This is my inference; I found no gold- or metal-specific benchmark.
- The **top-face rim** is a strong geometric feature. In elevated views, the boundary between the top face and the side wall is a second ellipse inside the silhouette. Triangulating this rim curve across views gives t directly, which amounts to triangulating a planar conic. Specular glints on the bevelled rim may still bias edge localisation.
- Rings and bangles are mostly not textured, and their curved polished surfaces reflect the environment, so PatchMatch MVS will be sparse there. For those items, photo-consistency is better used only to veto ghost voxels in the large flat ghost regions over textured board background, rather than to reconstruct the metal surface.

### Gaps
- I found no published benchmark of COLMAP, OpenMVS or ACMMP accuracy on polished gold or metal coins, and no published numbers for census or gradient costs on specular objects. The search returned only general PatchMatch papers.
- I found no quantitative report of plane-sweep thickness accuracy for thin metal objects.

---

## Q3. Silhouette-consistent priors: minimal surfaces and convex relaxation with silhouette constraints (Kolev, Klodt, Brox, Cremers), smoothness, minimal-volume shapes, symmetry. What improvements over the VH are reported?

### Takeaway
The Cremers–Kolev convex framework (PAMI 2011) gives globally optimal, silhouette-exact, photo-weighted minimal surfaces in seconds to minutes on 15–20 M voxels, and it tolerates heavily incomplete silhouette data. But it was demonstrated on 24–36 well-distributed views, and the papers report qualitative improvement and energy bounds rather than volume error. For flat jewelry, a pure minimal-area prior only weakly prefers the true slab over the ghost cone: about 16% lower area at 45° and about 3% at 20° (own calculation). Strong shape priors (prism or extrusion, surface of revolution, symmetry) are what matter.

### Cited Findings
- **Cremers & Kolev, "Multiview Stereo and Silhouette Consistency via Convex Functionals over Convex Domains"**, IEEE TPAMI 33(6):1161–1174, **2011**:
  - Silhouette consistency enters as convex constraints that restrict the feasible set: every ray through a silhouette pixel must hit the object at least once, and every ray through a background pixel must miss it.
  - The relaxed problem is solved globally. The thresholded solution lies within a computable energetic bound of the optimum, and the result does not depend on initialisation.
  - Runtimes are "a few seconds to a couple of minutes" on 15–20 M voxels with a GPU successive over-relaxation (SOR) solver.
  - Experiments used 24, 27, 28 and 36 images, including a hand-held, Bundler-calibrated sequence of 28 images.
  - With only **4%** of the inside-silhouette constraints kept, the relative deviation from the full-constraint result was about **0.018**. — [PDF](https://cvai.cit.tum.de/_media/spezial/bib/cremers_kolev_pami11.pdf)
- The same paper notes that the energy without silhouette constraints is minimised by the empty set. Weighted-minimal-surface regularisation "often produces oversmoothing at locations of thin structure", and earlier methods that use the VH as initialisation are biased toward its boundary. — [Cremers & Kolev 2011](https://cvai.cit.tum.de/_media/spezial/bib/cremers_kolev_pami11.pdf)
- Related papers:
  - Conference version: Kolev & Cremers, ECCV **2008**. — [Springer](https://link.springer.com/doi/10.1007/978-3-540-88682-2_57); [PDF](https://cvg.cit.tum.de/_media/spezial/bib/kc-08.pdf)
  - Kolev, Klodt, Brox, Cremers, continuous global optimisation (EMMCVPR **2007**, later IJCV). — [PDF](https://cvg.cit.tum.de/_media/spezial/bib/kkbc-07.pdf)
  - Kolev, Brox, Cremers, joint estimation of silhouettes and dense geometry (TPAMI, ~**2011/2012**). This is relevant because segmentation and shape are estimated together. — [PDF](https://cvai.cit.tum.de/_media/spezial/bib/kbc_pami11.pdf)
  - Kolev's dissertation. — [PDF](https://cvai.cit.tum.de/_media/spezial/bib/kolev-diss.pdf)
  - I did not open the last two, so their content is not verified here.
- **Carved visual hulls** (Furukawa & Ponce **2006/2009**) are the discrete counterpart: VH, then rims, then graph-cut photo-consistent carving. — [SIGGRAPH archive](https://history.siggraph.org/?p=99883)

### Inferences
- **Minimal area versus ghost for a coin (own calculation).**
  - True slab area ≈ 2πR²(1 + t/R) = **2.16 πR²**.
  - VH-like cone solid area ≈ πR²(1 + 1/cosθ + 2t/R) = **2.57 πR² at 45°**, 2.31 πR² at 30° and 2.22 πR² at 20°.
  - An area-minimising, silhouette-exact solver therefore prefers the true slab, but with only a 16%, 7% or 3% energy margin. Any photo-consistency weighting, or soft silhouette weights driven by noisy masks, can overturn it.
  - Expect convex silhouette-constrained min-surface methods to remove much of the coin and bar ghost at 45°, and less at lower elevations. I found no published numbers on thin plates.
- The silhouette constraint itself is exact and convex. Restricting voxels to the VH plus a minimal-area or Total Variation (TV) term is easy to prototype: a primal–dual TV solver with box constraints u = 0 outside the VH and "at least one occupied voxel per silhouette ray", for example as a penalty or with Cremers–Kolev's projection.
  - At 0.1 mm voxels the coin domain is about 24 × 24 × 10 mm ≈ 5.8 M voxels, the same order as the paper's 15–20 M, so runtime is seconds to minutes on GPU.
- **Minimal-volume silhouette-consistent shapes** are non-unique and biased low: any "spine" that still intersects every silhouette ray qualifies. A practical bracket is: lower bound = minimal-volume consistent shape, upper bound = VH, and a learned or regression blend between them. The current correction regressor could take both bounds as features. This is an untested inference.
- **Strong priors matter most:**
  - **Prism (extrusion) model** for coins and bars: V = A_top × t.
  - **Surface of revolution, or torus with a fitted profile**, for rings and bangles.
  - Each reduces the unknowns to 1–3 numbers that silhouettes and the rim band can constrain. See Q5.

### Gaps
- I found no published VH-versus-convex-prior *volume* error numbers, and no experiments with only about 6 views, mostly from above.
- I did not retrieve symmetry-prior or "shape from silhouette with smoothness" papers with quantitative results.

---

## Q4. Pose and silhouette joint refinement (epipolar tangency and frontier points), mask uncertainty (probabilistic VH), sub-pixel silhouettes, exact polyhedral VH (EPVH) versus voxels, and volume error from voxel size

### Takeaway
Silhouette-based calibration (frontier points on outer epipolar tangents; silhouette coherence) is mature and was used for stone volumetry by Forbes (2006–2007). Here it is best used to *refine* ChArUco poses, especially elevation, to which coin thickness is very sensitive. Replacing the hard "all-but-one" vote with Franco–Boyer probabilistic occupancy fusion is the most direct, cheap fix: in simulation the rule alone adds 20–45% of hull volume. Voxel size (0.4 mm) is negligible for the hull, but it is fatal for any refined thin-plate surface unless sub-voxel surfaces are used.

### Cited Findings
- **Frontier points and epipolar tangents.** The frontier points of the two *outer* epipolar tangents must lie on the convex hull of each silhouette. Sinha, Pollefeys & McMillan (CVPR **2004**) used RANSAC over epipole hypotheses to calibrate camera networks from silhouettes. — [Sinha et al. 2004 (PDF)](https://microsoft.com/en-us/research/wp-content/uploads/2016/07/SinhaCVPR2004.pdf)
- **Wong & Cipolla** used outer epipolar tangents for circular motion. Later work in this line exploits the whole silhouette contour and handles incomplete silhouettes. — [K.-Y. K. Wong PhD thesis](https://i.cs.hku.hk/~kykwong/publications/kykwong_phd.pdf); [BMVC 2009 paper](https://www.bmva-archive.org.uk/bmvc/2009/Papers/Paper306/Paper306.pdf)
  - Boyer (~**2005**) defined a dense distance between viewing cones, which he minimised for calibration. This is only mentioned in passing in the search results. — [arXiv 1704.04360](https://arxiv.org/pdf/1704.04360)
- **Forbes, Nicolls, de Jager & Voigt** (ECCV **2006**): one camera with two mirrors gives 5 silhouettes per image and is self-calibrated from silhouettes, for stone and diamond-ore shape analysis. — [PDF](https://www.dip.ee.uct.ac.za/~nicolls/publish/kf06-eccv.pdf)
  - Forbes' **2007** thesis reports that volume, flatness and elongation are inferred more accurately from merged silhouette sets, and that silhouette-based sieve emulation is more repeatable than mechanical sieving. — [UCT record](https://open.uct.ac.za/handle/11427/8903)
- **Franco & Boyer, "Fusion of multi-view silhouette cues using a space occupancy grid"** (ICCV **2005**, pp. 1747–1753): each camera pixel is treated as a statistical occupancy sensor, and all pixel observations are fused to infer where, and with what probability, matter is present. This replaces hard silhouette intersection and copes with segmentation noise. It was later extended to occlusions (Guan, Franco & Pollefeys). — [HAL inria-00349083](https://hal.archives-ouvertes.fr/inria-00349083); [mlanthology](https://mlanthology.org/iccv/2005/franco2005iccv-fusion)
- **EPVH**:
  - Franco & Boyer, BMVC **2003**: an exact polyhedral VH from polygonal image contours, built by walking along viewing-cone intersection boundaries. — [BMVC 2003 (PDF)](https://bmva-archive.org.uk/bmvc/2003/papers/18/paper018.pdf); [HAL](https://hal.archives-ouvertes.fr/inria-00349075)
  - Journal version, TPAMI 31(3):414–427 (**2009**): single pass, pixel-exact, watertight manifold polyhedra on all real datasets tested. — [catalog record](https://katalog.dhi-paris.fr/vufind/Record/NLM185783848/Description)
- Course material notes that the VH has no representation of concavities and is sensitive to silhouette errors. — [Utah CS6320 slides](https://www.sci.utah.edu/~gerig/CS6320-S2013/Materials/CS6320-S2012-Shape-from-Silhouttes-III.pdf)

### Inferences
- **All-but-one versus strict versus probabilistic.** Simulation numbers are in Q1: the coin goes 5.16× → 6.11× and the ring 1.17× → 1.70× at 45°.
  - A Franco–Boyer style fusion would use per-pixel foreground probabilities from the segmenter (soft masks), a per-view false-negative and false-positive model, and a posterior threshold calibrated on the 30-odd ground-truth items.
  - This keeps robustness to one bad mask without granting every voxel a free pass in one view. It is a low-effort change to the existing voxel code.
- **Elevation sensitivity of thickness from silhouettes.**
  - In a view at elevation θ, a disc's silhouette extent along the minor axis is 2R·sinθ + t·cosθ.
  - A 1 px (0.1 mm) error in that extent becomes a 0.14 mm thickness error, or **18% of 0.8 mm**.
  - A 0.1° error in θ becomes 2R·cosθ·0.00175 ≈ 0.025 mm of extent, about 0.036 mm of thickness, or **4.5%**.
  - So any silhouette-based thickness needs edges accurate to about 0.2 px and elevation to ≤ 0.1°. Two consequences follow:
    - Refine the per-view pose against the board *and* the object silhouette jointly; frontier-point or silhouette-coherence terms supply the second.
    - Refine mask boundaries to sub-pixel accuracy, for example with gradient-snapping or active contours on the raw 4K image, or alpha matting. IoU-0.92 masks have about 4 px of boundary error on a coin.
- **EPVH versus voxels.** With exact silhouettes and perspective cameras, the simulated coin hull volume was 5.166× / 5.158× / 5.160× at 0.4 / 0.2 / 0.1 mm voxels. Voxel size is therefore irrelevant to the hull's ghost, which is a geometric, not a discretisation, error.
  - For refined thin-plate shapes it matters a lot. A 0.8 mm slab voxelised at 0.4 mm can come out 0.8 or 1.2 mm thick depending on grid phase, up to ±25% (in the simulation, grid-aligned: 0.995×).
  - Use an EPVH or analytic polygonal hull, or occupancy probabilities with sub-voxel surface extraction, before any thickness inference.
- Silhouette coherence also offers a cheap **quality-control signal**: the per-view reprojection disagreement between each mask and the hull's projection flags bad masks or poses before volume estimation.

### Gaps
- I did not retrieve Hernández, Schmitt & Cipolla's silhouette-coherence calibration paper (PAMI 2007) or Boyer's ACCV paper, nor any numeric pose-accuracy improvement figures from silhouette calibration.
- I did not retrieve EPVH-versus-voxel volume comparisons. Only the simulation above is available.

---

## Q5. Differentiable silhouette rendering (SoftRas, PyTorch3D, nvdiffrast, Kaolin) and parametric or template fitting (sweeps or generalized cylinders for rings, cylinders for coins). How well does it recover thickness when only elevated views exist?

### Takeaway
The tooling is mature, but I found **no published accuracy for recovering thickness from elevated-only silhouettes**. Geometry says free-form silhouette fitting cannot beat the VH ambiguity (Q1). Parametric fitting helps because it turns the problem into fitting 1–3 parameters to the *rim band* of the elevated silhouettes, which is only 5–6 px for a coin. It needs sub-pixel edges and well-refined elevation (Q4), and should be combined with a photometric loss on the top face (Q2).

### Cited Findings
- **SoftRas** (Liu et al., ICCV **2019**) describes itself as the first truly differentiable, non-parametric rasterizer based on silhouettes, and it demonstrates image-based shape fitting. — [arXiv 1904.01786](https://ar5iv.labs.arxiv.org/html/1904.01786)
- **PyTorch3D** (Ravi et al., **2020**) provides a tutorial that fits a mesh to synthetic multi-view silhouettes with differentiable silhouette rendering. One later paper notes that PyTorch3D's SoftRas does not support mini-batch inputs during optimisation. — [arXiv 2007.08501](https://arxiv.org/pdf/2007.08501); [PyTorch3D tutorial fit_textured_mesh.ipynb](https://github.com/facebookresearch/pytorch3d/blob/main/docs/tutorials/fit_textured_mesh.ipynb); [arXiv 2110.05472](https://arxiv.org/pdf/2110.05472v2)
- **nvdiffrast** gives excellent performance through a triangle-specific CUDA implementation. In a silhouette pose-fitting test, a sampling-based method was up to **20× faster than PyTorch3D and Redner** and **within 2× of nvdiffrast**. — [Cole et al., ICCV 2021, arXiv 2108.04886](https://arxiv.org/pdf/2108.04886)
- Repositories: [nvdiffrast](https://github.com/NVlabs/nvdiffrast), [Kaolin](https://github.com/NVIDIAGameWorks/kaolin).

### Inferences
- **Coin or bar model.**
  - Take the footprint polygon from the top view (sub-pixel contour) and extrude it by t, with a small optional rim bevel and tilt.
  - Optimise t, a planar offset, and optionally per-view pose deltas of ≤ 0.2° and ≤ 0.2 mm, against soft silhouettes from all views. Add a photometric plane-sweep cost on the top face (Q2).
  - Expected thickness error from silhouettes alone is about 18% per pixel of edge error (Q4), so this only works with sub-pixel edges. The photometric term is the stronger cue.
- **Ring model.**
  - Use a swept profile (a 2D cross-section such as a D-shape or rectangle with rounded corners, with 3–5 parameters) around a circle or ellipse in the board plane. Inner and outer radii come from the top view; height and profile come from the elevated views, where the band's vertical walls *are* seen.
  - In simulation, a rectangular-profile ring's strict hull was only 1.12–1.22× of truth, so rings are well conditioned for silhouettes. A template fit should get within a few percent of the profile area, and the remaining error is the cross-section shape.
- **Bangle model.** Use the same sweep with a thin profile. The w²-type ghost (Q1) shrinks under a parametric profile constraint because the hull's triangular ghost cannot be represented by a convex rounded profile of the measured width. Hollowness remains undetectable.
- **Implementation.** nvdiffrast or PyTorch3D with Adam or Levenberg–Marquardt over fewer than 10 parameters. For parametric models, an *analytic* silhouette (a disc is a conic in each view) with sub-pixel edge distance-transform losses is simpler and more precise than mesh rasterization.

### Gaps
- I found no published study reporting thickness or volume accuracy of differentiable-silhouette or template fitting for thin objects from elevated views.
- I did not retrieve surface-of-revolution or generalized-cylinder-from-silhouettes papers (for example Wong, Mendonça & Cipolla) with quantitative results.

---

## Q6. Shape-from-shading, photometric stereo (for example with the phone flash), and shape from specular reflection or specular flow for gold

### Takeaway
Smartphone-flash near-light photometric stereo (PS) is demonstrated, and coin-relief PS is a well-studied cultural-heritage task: about 6 lights at a well-chosen elevation suffice. But PS yields *normals or relief*, not absolute thickness relative to the board. Use it to measure the embossing's mean height offset (a volume correction on top of area × rim thickness), not the slab thickness. Shape from specular flow is theoretically elegant (2007–2011) but depends on optical flow, which fails on real specular imagery, so it is not deployable here.

### Cited Findings
- **Smartphone near-light PS:** a sequence of phone photos lit by the phone's flash gives normal maps with near-light PS algorithms, at quality comparable to conventional PS. The setup needs a 3D-printed widget with crossed polarisers and uses Structure-from-Motion (SfM) to recover the flash position per shot. — [Northwestern Comp. Photo Lab (~2017)](https://compphotolab.northwestern.edu/wordpress/wp-content/uploads/2017/09/mobile_sfs_shape_compress_18.5MB.pdf); [near-light PS (~2015)](https://compphotolab.northwestern.edu/wordpress/wp-content/uploads/2015/07/NearLight_V10_Xiang_Publish.pdf)
- An earlier CVPR **2012** workshop paper moved one phone's flash while a second phone captured the images, all on off-the-shelf phones. — [CVPR 2012 W11_05](https://projet.liris.cnrs.fr/imagine/pub/proceedings/CVPR2012/data/papers/workshops/W11_05.pdf)
- A **2025** method (DMDPS) uses the phone *screen* as the light source and needs neither a dark room nor polarisers. — [arXiv 2502.05055](https://arxiv.org/pdf/2502.05055)
- **Coins:** a study of light setups over **22 coin models** found that 6 lights placed in a circle at an optimal elevation lose no significant quality compared with more lights. A related Roman-coin study combined PS (high-frequency detail) with laser scanning (low-frequency shape). — [Eurographics GCH 2018, pp. 203–206](https://diglib.eg.org/bitstream/handle/10.2312/gch20181362/203-206.pdf). This is from a search excerpt; the PDF returned HTTP 403.
- **Shape from specular flow:**
  - Adato, Vasilyev, Ben-Shahar & Zickler (ICCV **2007**) derived coupled nonlinear PDEs linking specular flow to the shape of a mirror surface under far-field illumination. The relation depends on the environment's relative motion, not its content.
  - Journal version: PAMI **2010**.
  - Multiple flows give dense shape (CVPR **2008**).
  - A linear reformulation recovers shape and motion from two or more flows (Canas et al., ICCV **2009**).
  - Adato & Ben-Shahar (BMVC **2011**) note that earlier methods rely on optical flow, which "present optical flow algorithms fail to reasonably perform" on real specular imagery.
  - Sources: [ICCV 2007](https://www.eecs.harvard.edu/~zickler/papers/ShapeFromSpecularFlow_ICCV2007.pdf); [PAMI 2010](https://www.eecs.harvard.edu/~zickler/papers/ShapeFromSpecularFlow_PAMI2010.pdf); [CVPR 2008](https://www.eecs.harvard.edu/~zickler/papers/ManySpecularFlows_CVPR2008.pdf); [ICCV 2009](https://www.eecs.harvard.edu/~zickler/papers/LinearSFSF_ICCV2009.pdf); [BMVC 2011](https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper24/paper24.pdf)

### Inferences
- PS integration gives relative depth up to a constant with low-frequency drift, which is why the Roman-coin work fused it with laser scanning. For volume:
  - V ≈ A_top × t_rim + ∫(relief − rim plane) dA, with t_rim from the plane sweep or rim band (Q2, Q4) and the relief integral from PS.
  - On thin bullion the relief term is probably a few percent of volume, but I found no measurements.
- Gold is a conductor with almost no diffuse component, so Lambertian PS is a poor model.
  - Crossed polarisers remove much of the single-bounce specular, but on bare metal they may leave little signal. That is an untested inference: the cited phone PS work used polarisers on general objects, not metal.
  - Specular-aware alternatives include fitting a microfacet BRDF per pixel, or **deflectometry**, which displays a pattern on the phone screen and observes its reflection. Deflectometry measures slopes of specular surfaces very well. I did not retrieve a citation for it in this session.
- The flash highlight position itself encodes normals. In each flash shot, the near-coaxial highlight marks points whose normal bisects the flash and camera directions. On a flat coin face, the highlight centroid across 6–7 views pins the face normal, and so tilt, but not thickness.

### Gaps
- I found no published accuracy figures for PS or SfS on gold or polished metal coins captured with a smartphone, and no specular-flow results on small handheld objects.
- I did not retrieve deflectometry-on-smartphone papers with numbers.

---

## Q7. Industrial and academic VH volume measurement results (agriculture, fruit, eggs, livestock, parts): percent error versus view count

### Takeaway
Published silhouette-volume metrology mostly involves rounded, convex-ish objects with many views. There the VH is within about 1–12% (spheres: 11.9% from 3 orthogonal views, about 1.4–7.6% in practice; less than 1% change beyond 20 turntable views). Nothing comparable exists for thin plates seen mostly from above, which is exactly the regime where the closed form above predicts 3–8× excess.

### Cited Findings
- Spheres: VH of a sphere from three orthogonal views is **+11.9%**. Measured VH volumes were **101.4–102.8%** of truth for a large sphere and **105.8–107.6%** for a small one. — [Forbes 2007 thesis](http://www.dip.ee.uct.ac.za/~kforbes/Publications/PhD_KF_ScreenResPart1of2.pdf)
- About **5.6% over with 18 views** for a sphere in an octree-from-perspective-silhouettes simulation (garbled table). — [Srivastava & Ahuja, CVGIP 1990](https://vision.ai.illinois.edu/html-files-to-import/publications/octree_perspective_silhouette_CVGIP_1990.pdf)
- About 20 turntable views were enough for volume within **<1%** of a 360-view model. — [TU Wien CVWW (~2002)](https://cvl.tuwien.ac.at/wp-content/uploads/2014/12/cvww021.pdf)
- Produce (Lee et al., Optical Engineering 45(2):027202, **2006**): a wire-frame model from multiple silhouettes measured four produce types, with three spheres used for system accuracy. Surface-area repeatability had a coefficient of variation below 3%. I could not retrieve the volume percent errors. — [SPIE record](https://spiedigitallibrary.org/journals/optical-engineering/volume-45/issue-2/027202/Area-and-volume-measurements-of-objects-with-irregular-shapes-using/10.1117/1.2166847.short)
- A fruit and vegetable volume method (Int. J. Food Properties, **~2016–2017**) reported about **11.9% error in general and 2% for rounded objects**. It used the VH of three silhouettes as a bounding comparison. The search excerpt was ambiguous about which bound is which. — [Taylor & Francis DOI 10.1080/10942912.2016.1236814](https://informahealthcare.com/doi/abs/10.1080/10942912.2016.1236814)
- Eggs (not VH-based, for context): a Kinect point-cloud method reached an average volume accuracy of **93.3%** (**2018**). Camera-based methods report above 96%, and a conical-frustum model about 3.2% error. — [PubMed 30060589](https://pubmed.ncbi.nlm.nih.gov/30060589/); [core.ac.uk egg study](https://core.ac.uk/download/481315272.pdf)
- Human body: VH volume against camera count is plotted in Mündermann et al. (**2006**), Fig. 2; I could not read the values. — [JNER figure](https://jneuroengrehab.biomedcentral.com/articles/10.1186/1743-0003-3-6/figures/2)

### Inferences
- The system's raw hull ratios (rings about 2.2×, coins 3.2–3.7×, bangles 4–4.8×) are one to two orders of magnitude worse than produce or stone metrology. This is consistent with the closed form: those applications have d̄/t ≈ 1 (round objects), whereas coins have d̄/t ≈ 4.
- Literature figures for "VH volume error" are therefore not transferable to flat jewelry. The relevant comparisons are the simulation table in Q1 and a method that measures thickness directly.
- Given the 7.75% median leave-one-object-out error after the learned correction, the most promising classical upgrades by expected gain, from my inference, are:
  1. Replace "all-but-one" with strict or probabilistic fusion plus sub-pixel mask refinement. In simulation this alone removes 20–45% of hull volume; it helps rings most.
  2. Use an item-type parametric model: prism for coins and bars, swept profile for rings and bangles.
  3. Add a constrained plane-sweep thickness measurement relative to the board for coins and bars.
  4. Add one or two low-elevation (15–20°) views: the coin ghost goes 5.2× → 2.6× and the bangle 1.8× → 1.3× in simulation.
  5. Add regressor features: the closed-form ghost prediction tanθ·d̄ (from the top-view footprint and per-view elevations), the minimal-volume lower bound, and the ratio of the measured to the expected rim band.

### Gaps
- I found no livestock, industrial-part or jewelry VH volume studies with error versus view count. The searches returned sphere, produce and egg work only.
- I found no study of VH volume for thin or flat objects at all. The thin-object numbers in these notes come from my own derivation and simulation and should be validated on the existing real captures, for example by comparing the predicted ratio 1 + tanθ·d̄/t with the measured hull ratios using per-photo elevations from ChArUco.
