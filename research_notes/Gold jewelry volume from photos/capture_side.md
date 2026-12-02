# Capture-side improvements for metric volume of small specular gold jewelry (smartphone + printed ChArUco board)

Scope: hardware, lighting, view protocol and phone sensors that would most tighten the volume estimate (0.1–0.9 cm³ items) in an Indian bank-branch setting. Research date: December 2026. Older sources are marked with their year. Sections with "Derivation" give my own geometry calculations, which are labeled as inference and not cited.

---

## Q1. View geometry: low-elevation views, number of views and elevations, turntable silhouette capture

### Takeaway
For flat items (coins, bars, flat pendants), the hull overestimate comes from view elevation, not from how many views there are. A first-principles derivation reproduces the team's observed ~4.8× for a 5 g coin at 45°, and shows the error only collapses near 0–3° elevation. Even 10° leaves about +75%. Published visual-hull studies show volume stops improving after roughly 16–20 views. So 36–72 turntable views mainly average out segmentation noise; they do not remove the systematic error. Extra elevation diversity, especially a true side view, matters much more than more azimuths.

### Cited Findings
- **Visual hulls always contain the true object.** They cannot recover concavities, so finite-view reconstructions overestimate volume. — [Dyer 2001, Foundations of Image Understanding (older)](https://ftp.cs.wisc.edu/computer-vision/repository/PDF/dyer.2001.fia.pdf); [Matusik et al., Image-Based Visual Hulls (older)](https://www.eecs.harvard.edu/~sjg/papers/ibvh.pdf)
- **Seipel & Jenke (SIGRAD 2011, older)** used synthetic ground truth. Volume estimates reached "a fairly constant size" at about 16–20 camera views and did "not significantly improve even with more camera views". For their concave gaseous structures, the hull leveled off at about 150% of true volume (+50%). The segmentation threshold moved absolute volume by up to ~100%. So segmentation quality can matter as much as view count. — [Seipel & Jenke 2011](https://ep.liu.se/ecp/065/011/ecp11065011.pdf)
- **Turntable silhouette/voxel fruit reconstruction (bioRxiv 2021):** R² > 0.97 and RMSE < 3 mm on axes, volume and surface area for objects *without locally concave regions*. Accuracy dropped on concave objects. — [bioRxiv 2021.09.30.462608](https://www.biorxiv.org/content/10.1101/2021.09.30.462608v1.full.pdf)
- **Lee et al. (Optical Engineering 2006, older):** a turntable rotated fruit at fixed angles, multiple silhouettes built a wire-frame model, and volume was found by surface fitting. Errors were similar across four fruit types. I could not access the exact percentages. — [Lee et al. 2006](https://spiedigitallibrary.org/journals/optical-engineering/volume-45/issue-2/027202/Area-and-volume-measurements-of-objects-with-irregular-shapes-using/10.1117/1.2166847.short)
- **Few silhouettes give view-dependent, inaccurate reconstructions.** View dependence shrinks as the number of viewpoints grows (face-modeling patent). — [US 7426292](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7426292)

### Inferences
**Derivation (mine, not from a source): hull excess for a thin slab viewed at elevation θ.**
- Take orthographic views from a full ring of azimuths at elevation θ, plus the board-plane constraint z ≥ 0. Over a convex flat item of thickness t, the hull top at footprint point p is t + d(p)·tanθ, where d(p) is the distance from p to the footprint edge. The extra volume is a "hip roof" of height d·tanθ.
- **Disc (coin).** Footprint radius R. V_hull/V_true = 1 + R·tanθ / (3t).
- **5 g 24K coin.** 259 mm³; t = 0.8 mm gives R ≈ 10.2 mm. The hull ratio by elevation is below. The 45° figure (~5.2×) matches the team's observed raw hull of up to 4.8×.

  | Elevation θ | Coin hull / true volume |
  |---|---|
  | 45° | ~5.2× |
  | 30° | 3.4× |
  | 20° | 2.5× |
  | 15° | 2.1× |
  | 10° | 1.75× |
  | 5° | 1.37× |
  | 3° | 1.22× |
  | 2° | 1.15× |
  | 1° | 1.07× |
  | 0° (true side view) | ~1.0× (exact for a prism) |

- **Rectangular 5 g bar** (15 × 22 × 0.8 mm). Hip-roof volume = tanθ·(a²b/4 − a³/12) ≈ 956·tanθ mm³ against 264 mm³ true. That gives ~4.6× at 45°, 1.32× at 5° and 1.13× at 2°.
- **With only 5–7 discrete azimuths** the cap is a polygonal pyramid that contains the cone, so real discrete-view hulls are a bit worse than the table.
- **Bangles and rings lying flat.** The local roof height is bounded by half the band's radial width (w/2). The excess is roughly 1 + w·tanθ/(4h) for band width w and height h, e.g. ~1.25× for a 3 × 3 mm band at 45°. This is much smaller than for coins, which fits the observed ~1.4× lower end.
  - Rings and bangles add a second error source: in any one view, a point above the near band can project onto the far band through the hole. Only other azimuths carve it away.
  - So **more azimuths (turntable) help rings and bangles**, while **lower elevation helps flat coins and bars**.
- **Practical consequence.** To get flat items within ~10–20% from silhouettes alone, you need views at ≤2–3° elevation. 5–20° views help (5.2× → 1.4–2.5×) but are not enough on their own.
  - At 25 cm range, 2° elevation means the lens is ~9 mm above the board plane, 5° means ~22 mm, and 10° means ~44 mm.
  - A phone standing on its edge, a 45° mirror, or a side camera on the jig can reach about 0–3°. Freehand capture realistically cannot.
- **Recommended protocol, given the plateau results:**
  - About 16–24 azimuths in total, spread over 2–3 elevation bands, for example 0–3° side band (8–12 views), ~30° band (8 views), and top-down (1–2).
  - Beyond ~24 views the gains are noise-averaging, not systematic. 36–72 views are only worth it if they are free, as on an automated turntable.
- **Segmentation dominates once geometry is fixed.** The SIGRAD finding that the segmentation threshold can swing volume by ~100% suggests that, after adding side views, mask quality (lighting, Q3) becomes the next bottleneck.

### Gaps
- I found no published study that measures visual-hull volume error against elevation angle for thin flat objects. The table above is an analytic derivation for ideal convex prisms and should be checked on real captures and synthetic renders.
- I found no turntable study that gives volume error at 36 vs 72 views for small (cm-scale) metal objects. The UCT MSc thesis on visual-hull volume estimation ([Phillip, UCT](http://www.dip.ee.uct.ac.za/publications/theses/MScPhillip.pdf)) could not be fetched (TLS certificate error) and may have percent-error-vs-views tables.

---

## Q2. Video orbit capture vs stills; ChArUco/ArUco detection limits at low elevation

### Takeaway
For a fixed phone on a jig with an ESP32 turntable, stop-and-shoot stills (rotate, settle, trigger) avoid motion blur and rolling-shutter error and keep full sensor resolution. Video is only worth it for freehand orbits, and then EIS should be off and shutter speed fast.

Printed horizontal ChArUco boards become unreliable at the very low elevations that flat items need. Marker detection and pose degrade steadily toward grazing angles (studies test up to 75–80° from the board normal, i.e. 10–15° elevation). Low/side views therefore need a different pose source: a vertical ChArUco backdrop (L-shaped board), or turntable-encoded angles with a fixed, pre-calibrated camera.

### Cited Findings
- **Rolling shutter.** In consumer drone cameras, uncorrected rolling shutter limited photogrammetric accuracy. Modeling it improved accuracy at higher speeds (8 m/s). — [Vautherin et al., FIG 2017 (older)](https://fig.net/resources/proceedings/fig_proceedings/fig2017/papers/ts02c/TS02C_vautherin_rutishauser_et_al_8517.pdf); [ISPRS Annals III-3 2016 (older)](https://isprs-annals.copernicus.org/articles/III-3/139/2016/isprs-annals-III-3-139-2016.pdf)
- **A 2026 ISPRS paper** reports that even imperceptible rolling-shutter artefacts can significantly degrade exterior orientation and 3D surface quality. — [ISPRS Archives XLVIII-2-W12-2026-495](https://isprs-archives.copernicus.org/articles/XLVIII-2-W12-2026/495/2026/isprs-archives-XLVIII-2-W12-2026-495-2026.pdf)
- **A 2024 ISPRS study** reportedly found video frames *reduced* reprojection error by 16% and calibration residuals by 36% compared with standard stills. I did not verify the object type or setup in the full text, so treat as directional. — [ISPRS Archives XLVIII-1-2024-573](https://isprs-archives.copernicus.org/articles/XLVIII-1-2024/573/2024/isprs-archives-XLVIII-1-2024-573-2024.pdf)
- **Practitioner guidance (commercial, not controlled data):** for video photogrammetry use ≥1/1000 s shutter and disable digital stabilization. Video frames have lower resolution than stills and no RAW. — [Pix-Pro blog](https://www.pix-pro.com/blog/video-photogrammetry)
- **iMarkers (2025):** printed-marker detection error rises steadily as viewing angle goes from 0° to 75° from the normal, and maximum detection range shrinks with angle, mainly from perspective distortion. — [arXiv 2501.15505](https://arxiv.org/pdf/2501.15505)
- **STag (2017, older):** ArUco and STag are both robust to hard viewing angles, but STag is significantly better from 80°. ArUco shows considerable jitter from unstable localization and pose ambiguity. — [arXiv 1707.06292](https://arxiv.org/pdf/1707.06292)
- **Camera-to-mocap calibration (2026):** "ArUco detection is inherently limited to moderate viewing angles". It recommends filtering detections by viewing angle for tight tolerances. — [arXiv 2604.22118](https://arxiv.org/pdf/2604.22118)
- **ChArUco study (Sensors 2026):** frontal views minimized mean error but had higher variability; oblique views reduced jitter but increased bias. This is from the search snippet only, because the full text returned HTTP 403. — [Sensors 26-01310 (UniFi repository)](https://flore.unifi.it/retrieve/fee712eb-e393-4ec4-96bc-b694d1f1e174/sensors-26-01310.pdf)

### Inferences
- **A horizontal board degenerates at grazing angles.** At 10° elevation, a board square's apparent height is foreshortened to sin(10°) ≈ 17% of its width; at 3°, ~5%. ArUco bit cells collapse to a few pixels, so detection will fail or become ambiguous exactly where flat items need views.
- **Pose sources for 0–5° views:**
  - **(a) Vertical/L-shaped ChArUco.** A second board stands upright behind or beside the item, or a folded 3-face "corner" board, seen near-frontally by side views. Calibrate the two boards' relative pose once, e.g. with a top-down photo that sees both.
  - **(b) Fixed, pre-calibrated camera on the jig plus turntable step angles.** Extrinsics come from geometry, and the board is used only to verify.
  - **(c) Phone IMU gravity vector.** Constrains camera pitch and roll when markers are poorly conditioned. Uncited; accuracy not researched here.
- **Turntable motion budget (estimate).** A 65 mm bangle at 1 rev/20 s moves ~10 mm/s at its rim. At 1/250 s that is ~0.04 mm of blur, under one pixel at ~0.09 mm/px. Phone rolling-shutter readout (~10–30 ms, uncited) would skew the rim ~0.1–0.3 mm. Hence **stop-and-shoot** is preferable: ESP32 steps → ~300 ms settle → trigger.
  - An ESP32 can act as a BLE HID keyboard and send "volume-up", which fires the shutter in stock camera apps. This is a common hobbyist technique, uncited.
- **Lock AE/AF/WB on the jig.** Per-photo refocusing changes focal length (focus breathing). Locking lets intrinsics be calibrated once and shared across all views, which is more stable than per-photo focal recovery.
- **Prefer stills (12–48 MP) over 4K video** for silhouettes. 0.8 mm coin thickness spans only ~9 px at 4K/25 cm (see Q6), so resolution matters.

### Gaps
- I found no controlled study of smartphone video frames vs stills for cm-scale objects. The aerial literature is only indirectly applicable.
- I found no published threshold (in degrees) at which OpenCV ChArUco corner interpolation fails. The team should measure detection rate and reprojection error against elevation on its own board, which takes about an hour.

---

## Q3. Lighting for specular gold: cross-polarization, diffuse tents/domes, backlit light boxes, matte scanning sprays

### Takeaway
Cross-polarization does **not** make bare gold texture-rich for photogrammetry. Metals preserve polarization in both specular and diffuse reflection, so under crossed polarizers gold goes **almost black**. That is exactly what makes it valuable for **segmentation**: the paper board scatters and depolarizes light, so it stays bright, highlights disappear, and gold becomes a dark, high-contrast silhouette.

Backlighting (item on a translucent, lit window) gives the most reliable silhouettes. Diffuse white tents make polished gold mirror the white surroundings, which can *reduce* contrast against a white board.

Matte scanning sprays (AESUB) are unacceptable for customer gold at a branch:
- they need hours to sublimate;
- independent tests found persistent residue;
- they raise consent, tampering-allegation and downstream-testing concerns.

They are acceptable only on the team's own reference pieces for building ground truth in the lab.

### Cited Findings
- **Conen, Hastedt, Kahmen & Luhmann (ISPRS Archives XLII-2, 2018), crossed polarizers on light and lens:**
  - Used a DSLR to the VDI/VDE 2634.1 standard. Filters had "no significant effect" on length-measurement error (LMEmax ~0.06–0.22 mm across setups, with and without filter).
  - Principal distance changed by only ~4 µm and principal point by 0.7–1.6 px. So calibrate with the filter in place.
  - On a shiny, wet specimen, reflections caused blunders >0.5 mm; the cross-polarized set had no specular reflections and the most complete point cloud.
  - **On metals:** "Any reflection, whether diffuse or directed, does not change its polarisation properties. Hence, polarised light reflected on a metallic surface is completely filtered by a crossed polarising filter resulting in almost black pixels." They propose using this to separate metal from non-metal.
  - — [Conen et al. 2018, doi:10.5194/isprs-archives-XLII-2-267-2018](https://doi.org/10.5194/isprs-archives-XLII-2-267-2018) (full text via [Semantic Scholar PDF](https://pdfs.semanticscholar.org/3b93/9d75b02986a3ccbf823d7f4a4c03a53487e9.pdf))
- **Cross-pol light cost:** roughly 1.3 stops of diffuse light is lost (bright LEDs compensate). Align by rotating the lens polarizer until a metal spoon's highlight vanishes. — [Paul Bourke, Cross polarisation in photography](https://paulbourke.net/miscellaneous/crosspolarisation/index.html)
- **Residual glare:** some specular reflection can persist after cross-polarized filtering on metal parts (directed-energy-deposition metrology, 2025). — [arXiv 2509.05268](https://arxiv.org/pdf/2509.05268)
- **Heritage workflow:** cross-polarized photogrammetry removes most specular reflections from reflective objects while keeping diffuse detail. Metal surfaces still show scratches and dents in the specular component. — [Digital Documentation of Reflective Objects (ResearchGate)](https://www.researchgate.net/publication/372547005_Digital_Documentation_of_Reflective_Objects_A_Cross-Polarised_Photogrammetry_Workflow_for_Complex_Materials)
- **Backlighting** produces a high-contrast silhouette suited to edge detection and dimensional gauging. — [Edmund Optics, Backlight Illumination for Machine Vision](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/backlight-illumination-for-machine-vision/)
- **AESUB Blue (manufacturer/retailer data):** sublimates in up to ~4 h, with ~1–2 h effective scan time; longer in cold conditions or on uneven surfaces. The manufacturer says it leaves no recognizable or measurable residue but does *not* guarantee complete sublimation. — [AESUB Blue TDS](https://test.3dmart.com.tw/en/upload/2020AESUBBlue/Technical_Datasheet_AESUB_blue.pdf); [3DJake listing](https://www.3djake.com/aesub/blue-scanning-spray)
- **Independent conservation study (Zenodo):**
  - AESUB Blue, Transparent and Yellow all left residue on glass. Residue accumulated with repeated application and, by preliminary tests, "will remain for several months".
  - FTIR showed hydrocarbons; Yellow possibly a carboxylic acid, which could degrade metals.
  - The authors urge caution on valuable objects.
  - — [The Potential Problems of AESUB Sublimating Scanning Sprays… (Zenodo 13368686)](https://zenodo.org/records/13368686)
- **Jewelry is hard for optical scanners.** Projected patterns are distorted by reflections, and temporary matte coatings are the usual fix. — [Aniwaa, jewelry 3D scanning guide](https://www.aniwaa.com/buyers-guide/3d-scanners/jewelry-3d-scanners/)
- **Polarizer film prices in India (scientific-grade Edmund Optics India):**
  - 50 × 50 mm XP38 film: ₹1,246
  - 50 × 50 mm XP42-18 film: ₹2,204
  - 600 × 450 mm XP42-200 plastic polarizer: ₹35,615
  - — [Edmund Optics India XP38 50×50](https://www.edmundoptics.in/p/50-x-50mm-38-transmission-linear-polarizing-film-xp38/47448/); [XP42-18 50×50](https://www.edmundoptics.in/p/50-x-50mm-linear-polarizing-film-xp42-18/52974); [XP42-200 600×450](https://www.edmundoptics.in/p/600x450mm-linear-plastic-polarizer-xp42-200/42775/)
- **A4 LED light pad (backlight) in India:** one import listing at ₹10,200, which includes duty and freight. — [Cart2India A4 LED light pad](https://www.cart2india.com/light-boxes/a4-rechargeable-led-bright-light-pad-portable-wireless-light-board-brightness-adjustable-light-pad-for-tracing-diamond-painting-sketching-drawing/00000000004390576008)

### Inferences
- **Cross-polarized LED ring plus a polarizer over the phone lens is the cheapest high-impact segmentation fix.**
  - The paper board (depolarizing, bright) is separated from the gold (polarization-preserving, near-black).
  - Specular hot-spots, which today can be mis-segmented as "white board", go away.
  - Note: because the whole item goes dark, cross-pol does *not* help multi-view stereo on gold. It helps silhouettes.
  - Real jewelry with engraving, stones, enamel or dirt will partly depolarize, so expect a dark-grey item rather than black.
- **Backlit "window" board design.**
  - Print the ChArUco markers as a frame around a central marker-free translucent window, e.g. frosted acrylic or tracing film over an LED pad.
  - The item sits on the window. Top-down and moderately elevated views then show a dark item on a glowing background, while the markers stay readable on the frame for pose.
  - Do not backlight the marker squares themselves: black squares behind the item would be indistinguishable from the item.
- **For side views, a vertical backlight panel behind the item** gives an optical-comparator-style profile (see Q6). The same LED pad can be stood upright.
- **Diffuse white tents/domes** suppress sharp highlights but turn polished gold into a mirror of white surroundings, so it can blend with a white board. If a tent is used, pair it with a dark or mid-tone item background, or with cross-pol.
- **Cost (estimate; consumer-grade prices uncited):**
  - local LED tracing pads and consumer polarizing film/phone clip-on polarizers are typically far cheaper than the import and scientific prices above;
  - a full cross-pol plus backlight kit should fit within ₹2,000–5,000 at consumer pricing.
- **Why AESUB is unacceptable at branch counters:**
  - hours of sublimation (the customer waits, or the item must be held);
  - documented persistent hydrocarbon residue;
  - risk of customer disputes ("you sprayed/tampered with my gold");
  - possible interference with later purity tests (touchstone/XRF);
  - coating thickness adds to measured volume.
  It is acceptable only on the team's own reference pieces for lab ground truth.

### Gaps
- I found no measured study of gold-alloy (18K/22K) depolarization under cross-polarized light, i.e. how dark real hallmarked jewelry becomes.
- No reliable AESUB coating-thickness figure was found.
- Indian consumer-grade prices for polarizing film and LED pads were not confirmed. Search results were dominated by import and scientific sellers.

---

## Q4. Phone depth sensors (iPhone LiDAR, TrueDepth, Android ToF)

### Takeaway
Phone depth sensors cannot resolve the sub-mm thickness that dominates volume error for flat jewelry.
- **Rear iPhone/iPad LiDAR** is unusable on objects this small (it failed outright on Lego bricks; detection limit ~5 cm; ~±1 cm on objects >10 cm).
- **Front TrueDepth** reaches ~0.4–1 mm form errors on small objects at ~30 cm, which is still about the full thickness of a coin.
- **Android ToF** has largely disappeared from flagships.

They are not worth integrating except perhaps as a coarse "flat vs thick" prior.

### Cited Findings
- **Vogt et al. (Technologies 2021, iPad Pro 2020 with Heges app, 300 mm, vs Artec Space Spider, Lego bricks):**
  - LiDAR "was not applicable for scanning small objects such as a Lego brick". No accuracy values could be obtained.
  - TrueDepth mean deviations against Artec: flatness 0.41 mm vs 0.14; straightness 0.44 vs 0.15; cylindricity 0.82 vs 0.17; position 1.03 vs 0.43; surface profile 1.13 vs 0.68 mm.
  - Black objects could not be scanned. The paper is internally inconsistent on one red-brick value.
  - — [Vogt et al. 2021, doi:10.3390/technologies9020025](https://doi.org/10.3390/technologies9020025)
- **Breitbarth et al. (SPIE 11144, 2019, older):** iPhone X TrueDepth is usable for measuring tasks "with accuracies in the millimeter range". Tested at 140–1000 mm, with surface roughness, reflectivity and color as influences. Per-distance numbers are paywalled. — [SPIE 11144 1114407](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/11144/1114407/Measurement-accuracy-and-dependence-on-external-influences-of-the-iPhone/10.1117/12.2530544.pdf)
- **Luetzenburg et al. (Sci. Rep. 2021, iPhone 12 Pro LiDAR, older):** objects >10 cm modeled to about ±1 cm absolute; precision worse below 10 cm; detection limit ~5 cm. Figures come from search-result summaries, because the full text redirected to a login. — [Sci. Rep. s41598-021-01763-9](https://www.nature.com/articles/s41598-021-01763-9)
- **Vendor claim (Structure.io blog):** TrueDepth accuracy "will fall off dramatically after 30 cm". — [Structure, TrueDepth vs LiDAR vs Structure Sensor 3](https://structure.io/blog/which-scanner-is-best-truedepth-vs-lidar-vs-structure-sensor-3-/)
- **Samsung dropped ToF depth sensors** from flagships starting with Note 20 / Galaxy S21, citing few use cases and Apple's LiDAR lead. — [LaptopMag](https://www.laptopmag.com/news/samsung-galaxy-s22-may-still-be-missing-a-key-camera-feature-found-on-iphone-12-pro); [Tom's Guide](https://www.tomsguide.com/news/samsung-galaxy-s21-may-skip-one-of-iphone-12s-key-camera-features)

### Inferences
- A 0.8 mm coin thickness against ~0.4–1 mm TrueDepth form error gives ≥50–100% thickness, and hence volume, error. Rear LiDAR is an order of magnitude worse.
- Specular gold will also bounce the IR dot pattern away from the receiver, causing dropouts. This is consistent with the black/reflective failures reported. Not tested on gold.
- Depth sensors also tie the solution to iPhone Pro / front-camera hardware. That conflicts with low-cost Android phones being the likely branch device.
- **Conclusion:** deprioritize. RGB silhouettes with proper side views (Q1, Q6) beat any phone depth sensor for this size range.

### Gaps
- I found no 2024–2026 peer-reviewed evaluation of iPhone 15/16/17 Pro LiDAR or TrueDepth at 20–40 cm on mm-scale objects. It is unknown whether newer generations improved small-object precision.
- I found no current (2025–2026) list of Android phones with ToF depth sensors.

---

## Q5. Structured-light / laser add-ons and low-cost desktop 3D scanners

### Takeaway
Consumer blue-light and blue-laser scanners quote 0.01–0.05 mm accuracy (Revopoint MINI 2, MetroY; Creality Raptor; Shining3D EinScan). They cost about US$700–1,900 (MINI 2 ≈ ₹1.96 lakh landed in India via import), which is 1–2 orders of magnitude over the "₹ few thousand" budget. Reviewers report that highly reflective objects still usually need spray, and handheld scanning needs operator skill and minutes per item.

They are not suitable for branch deployment. One unit is very worthwhile in the R&D lab to make ground-truth meshes (on sprayed reference pieces) for validating and training the correction regressor.

### Cited Findings
- **Revopoint MINI 2:**
  - dual-camera blue structured light, 2 MP, up to 16 fps;
  - 120–250 mm working distance;
  - single-frame precision up to 0.02 mm; single-frame accuracy up to 0.05 mm;
  - US$705 sale / $829 regular; UK £799 (trade-in page).
  - — [3D Printing Industry, MINI 2 specs & pricing](https://3dprintingindustry.com/news/a-closer-look-at-revopoints-new-mini-2-3d-scanner-technical-specifications-and-pricing-227920/); [Revopoint UK trade-in MINI 2](https://global.revopoint3d.com/en-uk/products/trade-in-mini-2)
- **Revopoint MINI 2 India import price:** ₹1,96,200, including duties, GST and freight. — [Cart2India MINI 2](https://cart2india.com/3d-scanners/revopoint-mini-2-3d-scanner-for-3d-printing-handheld-3d-printer-scanner-up-to-002mm-precision-industrial-blue-light-full-color-model-scan-for-small-objects-advanced/00000000004393548607)
- **Revopoint MetroY / MetroY Pro:**
  - blue laser cross-lines (30 or 34 depending on source); single-frame accuracy up to 0.02 mm, precision 0.01 mm;
  - reseller price US$1,319;
  - MetroY Ultra list price $1,899 (CMM edition 0.015 mm); MetroX $1,599 (0.03 mm).
  - — [MatterHackers MetroY](https://www.matterhackers.com/store/l/revopoint-metroy-3d-scanner/sk/MJ0ZST38); [Revopoint MetroY Ultra](https://www.revopoint3d.com/products/metroy-ultra-metrology-solution); [Top3DShop MetroY](https://top3dshop.com/product/revopoint-metroy-metroy-pro-3d-scanner)
- **A review of the Revopoint MetroX on shiny objects:** its laser modes give accurate results, "although more reflective objects will still require scanning spray". — [Creative Bloq MetroX review](https://www.creativebloq.com/3d/i-tested-the-revopoint-metrox-3d-scanner-against-black-shiny-objects)
- **Creality CR-Scan Raptor:**
  - blue-laser mode up to 0.02 mm at 100 mm; NIR mode up to 0.1 mm; 7 parallel blue laser lines;
  - minimum object ~5 × 5 × 5 mm;
  - US$879–1,349.99 depending on retailer.
  - Creality's RaptorX page claims black/metal scanning without spray. That claim is for a related model.
  - — [Stemfinity Raptor](https://stemfinity.com/collections/best-selling-collection/products/cr-scan-raptor-3d-scanner); [B&H Raptor](https://www.bhphotovideo.com/c/product/1833197-REG/creality_cr_scan_raptor_scanner.html); [MatterHackers Raptor](https://www.matterhackers.com/store/l/creality3d-cr-scan-raptor-3d-scanner/sk/MX425GDT); [Newegg Raptor $1,349.99](https://www.newegg.com/creality-cr-scan-raptor-project-lamp/p/050-01MM-00009); [Creality RaptorX](https://www.creality.com/eu/products/creality-cr-scan-raptor)
- **Shining3D EinScan (aggregator figures, lower confidence):** SP V2 0.05 mm single-shot accuracy; SE V2 0.1 mm; Rigil Lite 0.04 mm (dual blue lasers). No price found. — [3dprinting.com small-format scanners 2026](https://3dprinting.com/scanners/best-small-format-3d-scanners/)
- **Vendor claim:** blue lasers do better on reflective surfaces thanks to shorter wavelength and small, focused laser points. — [Shining3D, 3D scanning challenges](https://www.shining3d.com/3d-scanning-challenges-shiny-dark-colorful-)

### Inferences
- Spec-sheet "0.02 mm" is single-frame precision or accuracy on cooperative, matte surfaces. On polished gold without spray, expect holes and noise; sources consistently say reflective metal still needs spray.
- The quoted accuracies (0.02–0.05 mm) would give ~3–6% thickness error on a 0.8 mm coin even when they work. This is comparable to what a backlit side-view photo can achieve (Q6) at roughly 1/50th the cost.
- **Best use:** one MINI 2 or Raptor-class unit in the lab (~₹1–2 lakh) to scan sprayed reference items. This gives true meshes for validating the hull plus correction pipeline, and a ground-truth set beyond weighing/density.

### Gaps
- I found no independent test of any consumer scanner on unsprayed polished 22K gold jewelry.
- No official Indian distributor prices were found for Creality, Shining3D or Revopoint (only one import listing).

---

## Q6. Profile / shadowgraph measurement: side-view camera against a backlight

### Takeaway
An optical-comparator-style backlit side profile is the most direct way to get thickness. Industrial backlit systems reach ~0.1 px accuracy (µm-scale with telecentric optics).

With a phone (non-telecentric) at 25 cm, pixel footprint is ~0.04–0.09 mm. With realistic 0.5–1 px edge error, coin-thickness error is ~0.03–0.09 mm (4–11%). That drops to ~2–4% by using the 2–3× telephoto or closer range, and by putting a known-thickness reference shim next to the item to cancel perspective/scale error.

### Cited Findings
- **Backlit tool measurement (MVTec / TU München, QACV 1999, older):** ~1/10 pixel accuracy and ~1/25 pixel precision on real data. Residual radial distortion stays significant even with telecentric lenses, so calibration is required. — [Blahusch et al. 1999](https://iuks.in.tum.de/_media/members/steger/publications/1999/qacv-99-blahusch-etal.pdf)
- **Telecentric backlit gauging of micro parts (HIT):** mean absolute error 0.84 µm over a 2.1 mm range, with 0.7% relative magnification error. Credited to telecentric calibration and sub-pixel (Zernike-moment/Steger) edges. — [HIT, method for measuring geometric dimensions of micro parts](https://scholar.hit.edu.cn/en/publications/method-for-measuring-geometric-dimensions-of-micro-parts-based-on/)
- **Back-illuminated small-part gauging:** sub-pixel algorithms offset low resolution, but few-micron accuracy is limited by dust, fibres, diffraction and reflections. — [Acta Polytechnica 2000 (older)](https://doaj.org/article/f26930305e624188a3bd79c19bb94da5)
- **Industrial recommendation:** collimated backlight plus telecentric lens for sharp edge shadows, then sub-pixel edge algorithms. Telecentric field of view is limited by the objective size. — [Quality Magazine, More precise machine vision](https://www.qualitymag.com/articles/89495-more-precise-machine-vision)

### Inferences
**Resolution budget (estimate):**

| Setup | mm per pixel | 0.8 mm coin spans | Thickness error at 0.5–1 px |
|---|---|---|---|
| Phone main camera (~69° HFOV) at 250 mm, 4K/12 MP | ~0.09 | ~9 px | 0.045–0.09 mm (6–11%) |
| Same, 48 MP mode | ~0.045 | ~18 px | ~3–6% |
| 3× telephoto at 250 mm | ~0.03 | ~27 px | ~2–4% |

**Volume split for prism-like items** (coins, bars): V = A_top × t.
- Top-area error from a backlit top view with ~0.05 mm edge error is ~1% (perimeter ≈ 64 mm × 0.05 mm / 324 mm²).
- So **thickness from the side profile dominates the error budget**.

**Practical rig:**
1. Item on the edge of a glass or translucent stage.
2. LED pad stood upright behind it.
3. Phone lens at stage height (phone on its edge, or on a fixed bracket), focus locked.
4. A 0.50 or 1.00 mm feeler-gauge leaf, or a known coin, in the same plane as the item as an in-image scale reference. This removes perspective magnification error without a telecentric lens. Feeler gauge sets cost a few hundred rupees (uncited).

**Rotate the item** (turntable) for 8–12 side profiles. Combined with the top-down mask, this gives a near-exact hull for coins, bars and flat bangles.

### Gaps
- I found no published accuracy figure for smartphone-camera shadowgraph thickness measurement specifically. The numbers above are an error-budget estimate from pixel scale and sub-pixel literature, not a measured result.

---

## Q7. Mirror-based multi-view capture

### Takeaway
Two planar mirrors give five silhouette views in one snapshot, and the geometry can be self-calibrated from the silhouettes alone (Forbes et al., UCT, 2004/2006). Several snapshots can be merged.

For jewelry, the simplest use is a single 45° first-surface mirror beside the item. It puts a true 0° side view into the same photo as the top-down view, at negligible cost, and directly addresses the flat-item thickness problem in Q1. Pose is easiest if the mirror is fixed to the board at a known position.

### Cited Findings
- **Forbes, Voigt & Bodika (PRASA 2004, older):**
  - two mirrors produce five views (direct, two reflections, two reflections of reflections) in one snapshot;
  - epipolar constraints between silhouettes recover every view's pose in a common frame from outlines alone;
  - hardware is "two bathroom-style mirrors and a digital camera";
  - multiple five-view snapshots of a rigid object can be merged into a larger silhouette set to improve the hull.
  - — [Visual hulls from single uncalibrated snapshots using two planar mirrors (UCT Open)](https://open.uct.ac.za/items/8c0a9f02-207e-4011-b5f8-0ebc091bd486)
- **Forbes, Nicolls, de Jager & Voigt (ECCV 2006, older):** closed-form solutions for focal length, principal point, and mirror and camera poses directly from the object's silhouette outlines and its reflections. — [Shape-from-Silhouette with Two Mirrors and an Uncalibrated Camera, LNCS 3952](https://link.springer.com/doi/10.1007/11744047_13)
- **Generic silhouette limits:** no handling of concavities; sensitive to silhouette quality. — [Utah CS6320 Shape from Silhouettes III](https://www.sci.utah.edu/~gerig/CS6320-S2013/Materials/CS6320-S2013-Shape-from-Silhouttes-III.pdf)

### Inferences
- **Fixed mirror on the board.** With a known mirror-plane pose (a ChArUco strip printed on the mirror's frame, or a fixed bracket), each reflected view is a virtual camera = the real camera reflected through the mirror plane. No extra pose estimation is needed.
- **Use first-surface (front-silvered) mirrors.** Ordinary back-silvered glass adds a faint ghost edge offset by the glass thickness, which would bias sub-mm silhouette edges. Uncited optics knowledge.
- **Mirror-image resolution.** The mirror image is farther from the camera (longer optical path), so pixel scale is coarser. Combine with the telephoto, or place the mirror close to the item.
- **Combined design.** A backlit window under the item plus a vertical backlit panel seen via the mirror gives top and side silhouettes in one shot. This fits a freehand-plus-jig workflow without a second camera.

### Gaps
- Quantitative accuracy for the Forbes method was not retrieved: the ECCV PDF failed on a TLS certificate error.
- I found no jewelry- or cm-scale mirror visual-hull accuracy study.

---

## Ranked list of capture improvements (synthesis for the objective)

### Takeaway
Ranked by expected volume-accuracy gain per rupee for flat and thin gold items, with practicality at an Indian branch counter:
1. True side-view (≤3° elevation) backlit profiles: mirror or phone-on-edge, plus a vertical pose target.
2. Backlit translucent "window" board for clean top silhouettes.
3. Cross-polarized LED lighting for segmentation.
4. Automated turntable stop-and-shoot, ~16–24 views over 2–3 elevations, with fixed camera and locked focus.
5. In-image thickness reference shim.
6. Higher-resolution stills via 48 MP / telephoto.

Phone depth sensors, consumer 3D scanners and matte sprays are not recommended for branch use. One scanner is recommended for lab ground truth.

### Cited Findings
- **Elevation and view-count evidence:** [Seipel & Jenke 2011](https://ep.liu.se/ecp/065/011/ecp11065011.pdf); [bioRxiv 2021 turntable](https://www.biorxiv.org/content/10.1101/2021.09.30.462608v1.full.pdf)
- **Cross-polarization makes metals near-black and doesn't hurt calibration:** [Conen et al. 2018](https://doi.org/10.5194/isprs-archives-XLII-2-267-2018)
- **Backlit sub-pixel gauging accuracy:** [Blahusch et al. 1999](https://iuks.in.tum.de/_media/members/steger/publications/1999/qacv-99-blahusch-etal.pdf); [Edmund Optics](https://www.edmundoptics.com/knowledge-center/application-notes/illumination/backlight-illumination-for-machine-vision/)
- **Mirrors give extra calibrated views cheaply:** [Forbes et al. 2004](https://open.uct.ac.za/items/8c0a9f02-207e-4011-b5f8-0ebc091bd486)
- **Depth-sensor limits:** [Vogt et al. 2021](https://doi.org/10.3390/technologies9020025)
- **Scanner prices and spray needs:** [Cart2India MINI 2](https://cart2india.com/3d-scanners/revopoint-mini-2-3d-scanner-for-3d-printing-handheld-3d-printer-scanner-up-to-002mm-precision-industrial-blue-light-full-color-model-scan-for-small-objects-advanced/00000000004393548607); [Creative Bloq MetroX](https://www.creativebloq.com/3d/i-tested-the-revopoint-metrox-3d-scanner-against-black-shiny-objects)
- **Spray residue:** [Zenodo 13368686](https://zenodo.org/records/13368686)

### Inferences
Expected gains for flat items come from the Q1 derivation; for the rest they are estimates. All costs are estimates unless a citation is given in the sections above.

**1. Add true side views at 0–3° elevation, backlit.**
- **Gain:** coin/bar raw hull ~5× → ~1.1–1.2×. Combined with A × t from a dedicated profile measurement, thickness error ~2–6% gives volume error of a similar size. Bangles and rings gain less (raw 1.25–1.4× → ~1.05–1.1×), but the gain is still useful.
- **How:** a 45° first-surface mirror fixed to the board (₹100s), or phone-on-edge / side bracket on the jig, with an upright LED panel behind.
- **Pose:** from a vertical ChArUco strip or the fixed jig geometry, not the horizontal board.
- **Practicality:** high. This is the biggest single win.

**2. Backlit marker-free window in the board.**
- **Gain:** near-binary top-down masks; ~1% area error; removes gold-on-white confusion and shadows.
- **Cost:** LED pad plus frosted acrylic, ~₹1,000–3,000 at consumer pricing (one import listing ₹10,200).
- **Practicality:** high, and robust to branch ambient lighting.

**3. Cross-polarized lighting** (polarizer film on LEDs plus a polarizer over the phone lens).
- **Gain:** removes specular highlights; gold → dark against a bright board; segmentation becomes thresholding.
- **Cost:** polarizer film/clip ~₹500–2,500 consumer (scientific film ₹1,246–2,204 per 50 mm square at Edmund India).
- **Caveat:** recalibrate intrinsics with the filter on; it adds ~4 µm principal-distance change per Conen et al.

**4. ESP32 turntable stop-and-shoot with a fixed phone.**
- **Protocol:** ~16–24 views over 2–3 elevation bands; lock AF/AE; BLE-HID shutter trigger; turntable-encoded angles plus vertical ChArUco for pose.
- **Gain:** removes operator variability, motion blur and rolling shutter; reaches the ~16–20-view plateau; mainly helps rings, bangles and chains, where more azimuths carve cross-hole ambiguity.
- **Cost:** hardware already owned.

**5. Known-thickness reference** (feeler-gauge leaf or certified coin) in every side view.
- **Gain:** converts thickness to a ratio measurement and cancels perspective/scale and focal-recovery error.
- **Cost:** ~₹200–500 (uncited).

**6. Resolution: 48 MP stills or 2–3× telephoto at the same distance, instead of 4K video.**
- **Gain:** pixel footprint ~0.09 → 0.03–0.045 mm, i.e. thickness error ~11% → ~3–4%.
- **Cost:** zero, but it is phone-dependent; low-end phones may lack a telephoto.

**Not recommended for branches:**
- iPhone LiDAR / TrueDepth / Android ToF: mm-level error, iPhone-only, ToF mostly gone from Android.
- Consumer blue-laser/structured-light scanners: ₹1–2 lakh, spray usually needed on polished gold, slow and skill-dependent.
- AESUB/matte sprays: hours to sublimate, documented residue, customer-consent and tampering-dispute risk.

**Lab-only:** one Revopoint MINI 2 / Creality Raptor-class scanner, used with spray on the team's own reference pieces to produce ground-truth meshes for validation.

**Chains and other heavily concave items** will stay poorly served by any silhouette method, even with perfect capture (visual hulls cannot see concavities). Consider a non-optical volume measurement (e.g. hydrostatic/Archimedes weighing) as a fallback path. Its accuracy was not researched in this note.

### Gaps
- None of the ranked gains have been tested on the team's real captures. Gains for items 1–2 come from geometric derivation and industrial backlit-gauging literature, not from a smartphone-jewelry study.
- Consumer-grade Indian prices (LED pads, polarizing film, first-surface mirrors, feeler gauges) could not be confirmed. The search tool mainly returned import or scientific sellers.
- I found no study that quantifies ambient-light robustness (bank counters with overhead fluorescent/LED lighting) for backlit or cross-polarized phone capture.
