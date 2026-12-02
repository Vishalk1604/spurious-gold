# Analog Benchmarks and the Physical Gold Standard: Realistic Volume/Density Accuracy for Small Gold Items

Context for the report writer: the system under evaluation estimates the volume of 0.1–0.9 cm³ gold items from 6–7 ChArUco-posed phone photos (visual hull + learned correction). Its leave-one-object-out (LOOO) volume error is 7.75% median / 10.8% mean / p90 25% on 12 real objects. Labels are weight ÷ nominal karat density. All dates are relative to December 2026. Results from before 2024 are marked **[older]**.

Note on scale: almost every published analog measures objects 20–1,000× larger in volume than this project's items. Food benchmarks use 20–590 cm³ items. Seed and egg work is the only close match in absolute size, and only the seed work uses silhouette carving.

---

## Q1. Food volume estimation from few smartphone images (MetaFood 2024/2025, VolE, other 2024–2026 work)

### Takeaway
The best 2024 pipelines in the MetaFood CVPR 2024 challenge (SfM + SAM/XMem++ + NeuS2, scaled with a checkerboard) reached about 11% volume MAPE across all difficulty tiers. With about 30 views the top two teams scored roughly 5–8% mean error (median 2–6%), and with a single view about 19%. These numbers are for objects of 20–590 cm³. A later point-cloud method (VolE, 2025) reports about 3% on the same multi-view scenes and 1.2% with roughly 1,000 frames and AR-tracked scale. The 2025 monocular multi-food challenge winner was still at 21% MAPE.

### Cited Findings
**MetaFood CVPR 2024 challenge (arXiv 2407.09285, July 2024)**
- Setup: 20 food items in three tiers. Easy had about 200 video frames per item (8 items), medium had 30 images (7 items), and hard had one top-view image (5 items). 16 teams submitted in the final phase. Steak and chicken nugget were dropped for data-quality problems, which left 18 scored items. Scale came from a checkerboard/pattern mat with 12 mm squares. Ground truth was 3D-scanner meshes (MetaFood3D). Phase I scored volume MAPE and Phase II scored Chamfer distance. — [MetaFood CVPR 2024 report](https://arxiv.org/html/2407.09285v1)
- 1st place VolETA (Universitat de Barcelona) scored **MAPE 10.97%** over 18 items. Its pipeline: keyframe selection, PixSfM (SuperPoint+SuperGlue), SAM + XMem++ masks, NeuS2 (15k iterations), One-2-3-45 for the single-view tier. Scale was set manually from the measured checkerboard block length (0.012 m ÷ mean block length) and then fine-tuned with depth and masks. — [MetaFood CVPR 2024 report](https://arxiv.org/html/2407.09285v1)
- 2nd place ININ-VIAUN used COLMAP + DiffusioNeRF + NeRF2Mesh for multi-view, ZeroNVS for single view, and scale from checkerboard-corner projection on the COLMAP dense cloud. Its mean error was about 12.7% over 18 items (computed from the paper's Table 6). The "best mesh" award went to FoodRiddle (COLMAP + 2D Gaussian Splatting + TSDF/Poisson), which did not report a volume MAPE. — [MetaFood CVPR 2024 report](https://arxiv.org/html/2407.09285v1)
- Per-item ground-truth volumes ranged from **20.58 cm³ (shrimp)** to 589.83 cm³ (hotdog). The smallest multi-view item was a strawberry (38.53 cm³). VolETA measured it at 40.06 cm³ (3.97% error) from about 200 frames, and ININ-VIAUN at 44.51 cm³ (15.5%). The shrimp (single view) had 23.4% error for VolETA and 34.0% for ININ. — [MetaFood CVPR 2024 report, Tables 3 & 6](https://arxiv.org/html/2407.09285v1)
- Per-tier figures computed from the per-item tables in the same report:
  - VolETA: easy (~200 frames) mean 7.45% / median 5.8%; medium (30 images) mean 8.5% / median 5.7%; single image mean 19.1% / median 23.4%.
  - ININ-VIAUN: easy mean 13.7% / median 13.2%; medium mean 4.8% / median 1.9%; single image mean 19.2% / median 20.0%.
  - Individual multi-view items still reached errors of 18–35%, for example the cinnamon bun at 22.6% (VolETA) and the pork rib at 34.6% (ININ).
  - [MetaFood CVPR 2024 report](https://arxiv.org/html/2407.09285v1)

**VolE (arXiv 2505.10205, May 2025)**
- A point-cloud framework. On the MTF (MetaFood) easy+medium scenes, Table III gives MAPE of **VolE 3.08%** (SD 2.63%), VolETA 7.84%, FoodRiddle 10.26% and ININ 14.47%.
- The abstract and §IV-D2 say **2.22%** instead, an internal inconsistency in the paper.
- On the authors' own "Foodkit" set (21 foods, 48–350 ml, 715–1,209 images per object, water-displacement ground truth ±5 ml, scale from ARKit/ARCore camera poses with no reference object), VolE reports **1.22% MAPE**.
- [VolE](https://arxiv.org/html/2505.10205v1)

**MetaFood CVPR 2025 challenge (monocular multi-food) and follow-up paper (arXiv 2602.13041, Feb 2026)**
- 10 multi-food scenes with 24 objects. Each scene is a single image with only implicit scale (plates and utensils). — [Implicit-Scale 3D Reconstruction for Multi-Food Volume Estimation](https://arxiv.org/html/2602.13041)
- Volume MAPE by method:
  - **MDMS** (metric depth from Depth Pro + 6D pose alignment + web-mined plate/utensil size priors): **21% (SD 16%)**
  - SGPS (global plate/utensil scale): 31%
  - PSHS (per-object plate-diagonal scale): 46%
  - VLM baseline (GPT-5.2): 34%
  - All methods used Hunyuan3D as the image-to-3D backbone.
  - [arXiv 2602.13041](https://arxiv.org/html/2602.13041)
- Official 2025 challenge page; scoring was against 3D-scanner reference models. — [MetaFood 2025 challenge](https://sites.google.com/view/cvpr-metafood-2025/challenge-1)
- VolETA has a CVPR 2026 workshop version ("VolETA++", a depth-free radiance-field pipeline). The supplement located in search had no error figures. — [CVPRW 2026 supplement](https://openaccess.thecvf.com/content/CVPR2026W/MTF/supplemental/AlMughrabi_VolETA_A_Fully_CVPRW_2026_supplemental.pdf)
- VolTex (arXiv 2506.02895, 2025) is another multi-view neural-surface food volume method using text-guided segmentation. Its numbers were not extracted. — [VolTex](https://arxiv.org/html/2506.02895v1)

### Inferences
- The project's 7.75% median / 10.8% mean LOOO error from 6–7 views is in the same range as MetaFood 2024's winners with 30 views (VolETA medium-tier mean 8.5%) and ~200 frames (7.45%). The food objects were 20–590 cm³, roughly 100× the jewelry volumes. The jewelry result is therefore competitive for its view count, but the analogs say little about the long tail. Food pipelines also had per-item errors of 20–35%, consistent with the project's p90 of 25%.
- Dense capture alone does not guarantee better accuracy. In MetaFood 2024, ININ's 200-frame tier (13.7%) was *worse* than its 30-image tier (4.8%). The pipeline and segmentation matter more than frame count until capture is very dense and well scaled (VolE: about 1,000 frames → 1.2%).
- Scale was a major error source in every food pipeline (manual checkerboard measurement, corner projection, AR poses). The project already has a calibrated ChArUco board with known poses, which is an advantage over most food entries.
- Single-image or implicit-scale approaches (19–46% MAPE) are far too inaccurate for density screening, where brass vs 22K is a ~2× gap and 18K vs 22K is only ~13%.

### Gaps
- No quantitative NutritionVerse-3D multi-view volume errors were found. Nutrition5k (CVPR 2021, overhead RGB-D) reports mass/calorie errors rather than geometric volume, and its numbers were not retrieved.
- No 2024–2026 food paper using DUSt3R/MASt3R/VGGT for metric volume with reported MAPE was found. VolE does not evaluate them, and the 2025 challenge paper does not mention them.
- The first- and second-place teams and full scores of MetaFood 2025 (Kaggle) were not retrieved. Only the follow-up paper's method-category results were.

---

## Q2. Small-object photogrammetry / smartphone 3D scanning accuracy (1–7 cm), and shiny-metal problems

### Takeaway
Controlled studies find smartphone photogrammetry (Metashape) on small museum artefacts "only marginally inferior" to an SLR against a structured-light reference. Phone LiDAR is useless at this scale (±1 cm for objects larger than 10 cm). No study reporting volume % error on coin- or ring-sized metal objects was found. Matting sprays add 1–44 µm per surface. That is negligible for chunky items but a few percent of volume for a 0.8 mm-thick bar.

### Cited Findings
- **Kersten et al. (HafenCity Univ. Hamburg, ISPRS Archives XLVIII-2/W8, 2024):** tested Samsung S21+/S22/S23/S24 Ultra and iPhone 13 Pro/15 Pro Max on three small museum artefacts. Processing was in Agisoft Metashape, with Polycam for some iPhone 15 Pro Max sets, against an ATOS 5 structured-light reference. Deviations were "only marginally inferior" to SLR-derived models. Numeric deviations were not retrieved: the abstract has none and a full-text fetch timed out. — [Kersten et al. 2024](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/211/2024/)
- Smartphone LiDAR (iPhone 12 Pro, 2021 work cited in the above): ±1 cm absolute accuracy, and only for objects with side length above 10 cm. — [search summary of Kersten et al. 2024 citing earlier work](https://isprs-archives.copernicus.org/articles/XLVIII-2-W8-2024/211/2024/)
- A 2025 Czech comparison of Pix4Dcatch, Metashape and RealityScan against a Trimble X7 found that phone LiDAR/photogrammetry often lacks professional-scanner precision and is sensitive to lighting. — [ISPRS Archives XLVIII-M-9-2025](https://isprs-archives.copernicus.org/articles/XLVIII-M-9-2025/1167/2025/isprs-archives-XLVIII-M-9-2025-1167-2025.pdf)
- Cephalopod beaks (small, mm–cm scale) **[2021]**: photogrammetry models matched micro-CT with mean differences of 10⁻⁵–10⁻⁴ mm. Internal surfaces not visible to the camera cannot be reconstructed. — [Ecology and Evolution 2021 via DOAJ](https://doaj.org/article/e520c00a652740cd8165c7fd19e3f45f)
- Insect photogrammetry needs focus stacking at small scale, which makes it time-consuming. A 2025 cockroach paper proposes a pipeline without focus stacking. — [PMC12668519](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12668519/); a 2019 photogrammetry vs micro-CT vs laser comparison for small animals: [Springer 2019](https://link.springer.com/doi/10.1007/s11692-019-09478-6)
- **Scanning sprays (for shiny or metal surfaces):**
  - Matting coatings add roughly **1–30 µm**, "comparable to the accuracy achievable by coordinate measuring machines." — [MDPI Materials 2025](https://www.mdpi.com/1996-1944/18/15/3693)
  - Measured dental-study coatings: **Helling ≈16.1 µm**, **Digiscan ≈13.6 µm**. — [PMC10533109](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10533109/)
  - Chalk spray ≈44 µm, versus a TiO₂ airbrush coating about 10× thinner; sputter coatings (Au/Ag/Pt/C) are thinner and more accurate for small parts. — [search summary of Springer JTST 2023 and the UFRGS 2019 thesis](https://link.springer.com/article/10.1007/s11666-023-01656-5)
  - FARO says accuracy loss from powder spray is hard to quantify because it depends on how much and how evenly the spray is applied. — [FARO knowledge base](https://knowledge.faro.com/Hardware/FaroArm_and_ScanArm/FaroArm_and_ScanArm/Scanning_Accuracy_effects_on_Parts_When_Using_Powder_Spray)
  - A 2025 ISPRS Annals paper compared three anti-glare sprays on metal samples; its accuracy numbers were not retrieved. — [ISPRS Annals X-M-2-2025](https://isprs-annals.copernicus.org/articles/X-M-2-2025/157/2025/)

### Inferences
- Spray effect on volume, worked from the measured coating thickness:
  - A **15 µm coat on both faces of a 0.8 mm-thick coin/bar** adds about 30/800 = **≈3.75% volume**, plus edges.
  - On a ring of about 0.4 cm³ with about 4 cm² of surface, 15 µm adds about 0.006 cm³ (≈1.5%).
  - So spraying (often suggested for shiny gold) creates a systematic positive bias that matters most for exactly the thin items that are already hardest. In-field spraying of customer jewelry is also impractical in a gold-loan branch.
- For thin coins and bars, volume error is dominated by the thickness estimate. With an 18×18 mm, 0.8 mm-thick bar, a 0.05 mm thickness error is already ~6% volume error. Silhouette methods recover thickness only from grazing views, so 6–7 photos at mostly oblique angles will struggle. This is consistent with the project's long tail (p90 25%).
- Cross-polarized capture is commonly recommended for reflective objects, but no quantitative accuracy study for metal jewelry was found (see Gaps).

### Gaps
- No peer-reviewed study was found reporting **volume** % error for Polycam/RealityScan/Metashape on coins, rings or other objects under 3 cm. Kersten 2024 numeric deviations were not retrieved.
- No quantitative study was found on cross-polarization or polarizing filters for photogrammetry of polished gold.
- No dental-crown or tooth photogrammetry volume-vs-micro-CT figure was found in this pass.

---

## Q3. Jewelry-specific 3D scanning or weight/volume-from-image work (papers, patents, products)

### Takeaway
No peer-reviewed paper was found that estimates gold jewelry volume or weight from photos with quantified accuracy. The closest items are:
- a consumer app (Unvault, 2026) that claims to turn photos into "volumetric data" to estimate gold weight but publishes no accuracy;
- a 2025 US patent on optical weight estimation for gemstones.

The project appears to be ahead of any published jewelry-specific benchmark.

### Cited Findings
- **Unvault** (AI jewelry valuation platform): users upload photos, which the system converts to volumetric data. It estimates gold weight, diamond carat and gemstones, then prices the piece. For an actual sale, items are shipped in and authenticated with gold X-ray (XRF) and diamond testing, on film. In a KDKA/CBS Pittsburgh test (May 22, 2026), a jeweler judged both estimates too low. A Rolex Sky-Dweller was valued at $16–21k, against the jeweler's "close to 30,000 just in scrap." No formal accuracy figure is published. — [CBS News Pittsburgh, May 2026](https://www.cbsnews.com/pittsburgh/news/ai-appraising-gold-jewelry-accurate/)
- **US 12,456,219 B1** (granted Oct 28, 2025), "Optical weight estimation system": images a gemstone's top surface to find dimensions for weight estimation. It targets gemstones, not metal. — [USPTO Official Gazette](https://patentsgazette.uspto.gov/week43/OG/html/1539-4/US12456219-20251028.html)
- Related patents surfaced in search: "Systems and methods for estimating object weight using camera images" (US 12,272,087) — [USPTO](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12272087); The RealReal "Estimating gemstone weight in mounted settings" and an Engage Jeweler patent on ML analysis of ring characteristics, cited on — [Google Patents EP3602016A4](https://patents.google.com/patent/EP3602016A4/de). The claims were not reviewed in detail.
- No patent combining image-based gold weight estimation with fake-gold (density) detection was found. — [search, Dec 2026](https://patents.google.com/patent/EP3602016A4/de)

### Inferences
- The final report can say that, as of December 2026, no published benchmark exists for photo-based gold jewelry volume or density screening. Commercial photo-to-gold-weight claims (Unvault) are unvalidated, and Unvault itself relies on XRF before paying. The project's 12-object LOOO evaluation is therefore a novel data point, but it is too small to support strong generalization claims.

### Gaps
- Not found: an academic paper on jewelry volume or weight from images; a published accuracy for any jewelry appraisal app; India-specific gold-loan fintech using image-based density screening.

---

## Q4. Visual-hull / silhouette-based volume measurement in agriculture and industry (error vs view count)

### Takeaway
On convex objects with a precise turntable, shape-from-silhouette converges quickly:
- about +10% systematic over-estimate with 3 views;
- under 1% needs about 11–12 views (central projection);
- 0.1–0.2% with about 36 views on a 3 mm steel ball.

Agricultural image methods (eggs, oranges) reach about 2–7% volume error. The visual hull always over-estimates, and concavities are invisible to it.

### Cited Findings
- **Roussel et al. 2016, Frontiers in Plant Science, volume carving of seeds 0.2–12 mm** **[older]**:
  - Theoretical Monte-Carlo analysis (sphere r=1.5 mm, central projection): relative volume error **<1% requires N ≥ 11–12 images**; **<0.1% requires N ≈ 33–37**. N=10 is "much better" than N=5. With the real geometry (d=69.9 mm), N=36 gives a theoretical over-estimate of +0.1%.
  - Experimentally, a 3.00 mm bearing ball (14.137 mm³) measured 14.11 mm³ (**−0.19%**) at N=36. Errors were +0.06% at N=27 and −0.19% at N=36, with pose (TCP) error dominating at high N. A 2.45 mm ink-cartridge ball measured 7.83 mm³ against 7.70 ± 0.19 mm³ from calipers.
  - The authors say Archimedes displacement is "not accurate enough" for seeds.
  - [Roussel et al. 2016 (PMC4895124)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4895124)
- Cherepashkin et al. (ICCVW 2023) state that volume carving with **3 views has about +10% systematic volume error**, falling to about 0.1% with 35–36 images. The citation is attributed to prior work, probably Roussel 2016, but this was not confirmed. — [Cherepashkin et al. ICCVW 2023](https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/papers/Cherepashkin_Deep_Learning_Based_3d_Reconstruction_for_Phenotyping_of_Wheat_Seeds_ICCVW_2023_paper.pdf)
- A visual hull is "always bigger than the actual object," and concavities cannot be modelled. — [USPTO 7327362](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7327362); viewpoint dependency of hull accuracy falls as the number of views rises — [Springer MVA 2015](https://link.springer.com/article/10.1007/s00138-015-0727-5)
- **Oranges:** RMS volume error was **3% from a single image, falling to 1.9% with four images**. — [Determination of orange volume (agro.icm.edu.pl)](https://agro.icm.edu.pl/agro/element/bwmeta1.element.agro-article-2cb8c57d-cdf8-49b7-8c3e-8f2f9a22a05a/c/Determination_of_orange.pdf)
- Two-camera silhouette fruit reconstruction gave R² of 0.962 (lemon), 0.970 (lime), 0.985 (orange) and 0.959 (tangerine). A five-camera Monte-Carlo method showed high accuracy against water displacement. — [PMC7570801 search summary](https://pmc.ncbi.nlm.nih.gov/articles/PMC7570801); [Siswantoro et al., PMC4032738](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4032738/)
- **Eggs** **[older]**:
  - A Kinect v2 point-cloud system reached **93.3% average volume accuracy** (≈6.7% error). — [Sensors 2018, PMC6111257](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6111257/)
  - Earlier 2D camera methods had more than 84% of samples under 2% volume error.
  - A neural network + machine vision approach gave MAE 0.59 cm³ and max 1.69 cm³ (R² 0.99), on eggs of about 50–60 cm³.
  - [Sensors 2018 related-work summary](https://pubmed.ncbi.nlm.nih.gov/30060589/)
- Water displacement as ground truth has its own errors: porous objects absorb water, and the water level must be read by eye. — [PMC7570801](https://pmc.ncbi.nlm.nih.gov/articles/PMC7570801)

### Inferences
- With 6–7 views on a convex, matte object, the hull's raw systematic over-estimate should be a few percent to around 10%. That matches the theoretical curve between 3 views (+10%) and 11–12 views (<1%). This justifies the project's learned correction regressor, which mostly removes this predictable positive bias.
- Residual error then comes from things the regressor cannot see: hidden concavities (inner bangle and ring surfaces, chain-link interiors), thin-section thickness, segmentation of specular edges, and pose error. The project's 7.75% median is about what the agricultural and seed literature would predict for ~6–7 views on non-convex, specular objects, once small-object segmentation is accounted for.
- Rings and bangles have a through-hole that silhouettes can capture from near-axial views. Chains and nuggets have true concavities that no number of silhouettes can recover, so a per-category error floor is expected.

### Gaps
- No fish or livestock silhouette volume study with view-count ablation was retrieved in this pass.
- No visual-hull study on metallic or specular objects with volume ground truth was found.

---

## Q5. Physical gold standard: hydrostatic (Archimedes) weighing, assay standards, gold-loan practice, XRF

### Takeaway
Hydrostatic weighing is the physical reference for *volume*. Its precision for 2–15 g items is set almost entirely by balance repeatability:
- with a 0.001 g balance and good technique it gives about 0.2–1.3% volume or density precision;
- with a 0.01 g shop scale, about 2–12%.

Metrology labs reach 0.001 g/cm³. Shop densimeters are quoted at about 0.1 g/cm³ (about 0.6% at 17.7). In practice, uncontrolled density tests have misread karat badly: GIA in 1992 found a 14K yellow standard measured at 13.0 against about 14.9 g/cm³.

For *purity*, fire assay (IS 1418 / ISO 11426) is the reference at about ±0.05–0.1%. XRF is a surface screen (±5–15 ppt). Indian gold-loan rules (RBI 2025) require a standardized assaying procedure but prescribe no instrument, and lenders treat density only as a supporting check.

### Cited Findings
**Hydrostatic weighing accuracy and error sources**
- **GIA Gems & Gemology, Winter 1992 (Jurgens/Mercer, "Methods for Determining Gold Content of Jewelry Metals")** **[older]**:
  - 10 fire-assayed reference standards (8K–24K, yellow/white/red/green) were weighed in air and water four times each on a Mettler balance with a hydrostatic kit, using density = W_air / (W_air − W_water).
  - **8 of 10 measured densities indicated less gold than actually present.** The 14K yellow ±3 ppt range corresponds to 14.88–14.96 g/cm³, but the mean measured value was **13.0 g/cm³**.
  - Error sources listed: air bubbles clinging to the piece lower the apparent weight, water droplets on the suspension wires raise it, and the pan weight must be subtracted. More repeats help but are impractical. Stone-set items cannot be tested. Plated items filled with a metal of similar density cannot be detected.
  - Conclusion: hydrostatic weighing is "unsuitable for karatage determinations".
  - Comparison methods: XRF accurate to within **15 ppt** if the piece is flat, homogeneous and calibrated to a similar alloy; touchstone **10–20 ppt** (about 5 ppt with experience); capacitive-decay testers about ±2K.
  - [GIA G&G Winter 1992 abstract](https://gia.edu/gems-gemology/winter-1992-gold-content-mercer); [full PDF](https://gia.edu/doc/Methods-for-Determining-Gold-Content-of-Jewelry-Metals.pdf)
- **National Metrology Institute of Malaysia (NMIM):** the common densimeter method used by pawn shops and jewellers has an uncertainty of **0.1 g/ml**. An improved hydrostatic system using **tridecane** as the immersion liquid reached an expanded uncertainty of **0.001 g/ml**. The page now returns 404; figures are from the search-result snippet. — [NMIM "High Accuracy of Gold Density Measurement by Using Hydrostatic Weighing Method"](https://nmim.gov.my/index.php/publications/articles/purity-gold)
- Gemology reference: hydrostatic SG results are more accurate for larger objects. — [LibreTexts Gemology 11.10 Hydrostatic Balance](https://geo.libretexts.org/Bookshelves/Geology/Gemology/11%3A_Equipment_used_to_Identify_Gemstones/11.10%3A_Hydrostatic_Balance); history of the method: [GIA "Specific Gravity: Origins and Development of the Hydrostatic Method"](https://www.gia.edu/doc/Contributions-to-a-History-of-Gemology-Specific-Gravity-Origins-and-Development-of-the-Hydrostatic-Method.pdf)
- Density error from the gravimetric method is dominated by mass-measurement error. Ignoring air buoyancy causes about 0.0012 g/cm³ error, and bubbles in the liquid or on the sample must be avoided. — [Wiley/Mettler "Expert Insights: Gravimetric Analysis"](https://content.knowledgehub.wiley.com/wp-content/uploads/2023/01/PR2367-Expert-Insights-Gravimetric-Analysis.pdf)
- **Tungsten-core fakes defeat density tests:** tungsten's density is close to gold's, so Archimedes and dimension checks can fail. XRF reads only the surface. Ultrasound is the countermeasure, since the speed of sound in tungsten is about 2.28× that in gold. LBMA notes London vaults adopted ultrasonic probes. — [LBMA ultrasonic probe](https://www.lbma.org.uk/wonders-of-gold/items/ultrasonic-probe-and-display); [SilverBullion SG](https://www.silverbullion.com.sg/Articles/Detail/How-Ultrasound-Testing-is-Used-to-Authenticat/11706); [Evident UT application note](https://ims.evidentscientific.com/en/applications/ut-testing-gold-bars)

**Purity standards and XRF**
- Fire assay is set out in **IS 1418:2009**. **IS 15820** covers assaying and hallmarking centre competence (2024 version listed). **IS 18458:2023** covers ED-XRF testing of jewellery: XRF as a screen, plus a destructive route preparing the sample as for fire assay. — [BIS IS 18458 draft/standard PDF](https://services.bis.gov.in/tmp/MTD3322458_17112023_1.pdf); [BIS standard listing](https://www.services.bis.gov.in/php/BIS_2.0/bisconnect/knowyourstandards/Indian_standards/isdetails/MzAzMTY=)
- A BIS circular (Mar 2022) says XRF reads surface gold only, is preliminary and non-destructive, and cannot alone support a purity certificate. It gives a purity variance of ±5 for XRF, with the unit written as "ppt" (verify in the original). Fire assay is the most accurate method and needs about 300–500 mg of sample. — [BIS Circular 2022-03-09](https://services.bis.gov.in/tmp/Circular_2gNw_2022-03-09.pdf)
- Fire assay and ICP are about ±0.05–0.1% accurate on gold content. XRF calibration standards carry their own uncertainty. — [Evident gold testing guide](https://ims.evidentscientific.com/en/insights/gold-testing-webinar)
- Vendor claim: portable XRF typically within about 1/8 karat of fire assay (≈5 ppt). — [Thermo Fisher blog](https://www.thermofisher.cn/blog/metals/how-accurate-is-portable-xrf-compared-to-fire-assay-for-gold-analysis); [Thermo Niton app note](https://assets.thermofisher.com/TFS-Assets/CAD/Application-Notes/niton-xrf-v-fire-assay-app-note.pdf)
- BIS "green tests for yellow metal" explainer on hallmark testing methods: [BIS PDF](https://www.bis.gov.in/wp-content/uploads/2021/10/BIS-HALLMARK-–-GREEN-TESTS-FOR-YELLOW-METAL.pdf)

**Indian gold-loan practice**
- The RBI (Lending Against Gold and Silver Collateral) Directions, 2025 (RBI/2025-26/47; 6 June 2025, updated 29 Sept 2025) require lenders to have a board policy covering the **assaying procedure**, criteria for employing assayers/valuers, valuation standards and **standards of gold purity**. Eligible collateral is gold/silver jewellery, ornaments and coins. — [RBI notification](https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=12859); [RBI final directions PDF](https://website.rbi.org.in/documents/d/rbi/lendinggoldsilvercollateraldirections2025_01102025-1-)
- Collateral value is benchmarked to 22 carat, with lower purity converted to a 22K equivalent. — [EY analysis](https://ey.com/en_in/insights/strategy-transactions/rbi-gold-loan-guidelines-2025-impact-assessment-and-key-changes)
- Lender explainer (IIFL, 7 Sep 2026):
  - RBI requires a standardized assaying procedure (purity, gross weight, net gold, deductions) but **does not prescribe a single instrument**.
  - The borrower must be present during assaying, and the lender issues a certificate with image, purity, weights and deductions.
  - Coins are capped at **50 g aggregate per borrower**.
  - Methods listed: visual/hallmark check, XRF (surface/area-limited), **density/specific gravity "as a supporting check only"** because different compositions can give similar readings, magnet screening, and touchstone/acid.
  - [IIFL, Sep 2026](https://www.iifl.com/blogs/gold-loan/gold-coin-purity-testing-for-loans-how-it-works)
- Bank SOPs emphasize empanelled appraisers and officer verification. One bank valuation document (search snippet) states purity below 18K is not acceptable as collateral. — [Shivalik SFB Gold Pricing & Valuation Process](https://shivalik.bank.in/assets/upload/uploads/Gold-Pricing-and-Valuation-Process.pdf); [IDBI Methodology for Assaying & Valuation](https://www.idbi.bank.in/pdf/Methodology-Assaying-Valuation-Gold-Collateral.pdf) (fetch timed out; content not verified)

### Inferences
**Achievable hydrostatic volume precision (author's calculation, not from a source).**

V = m/ρ, and the buoyant "mass" is about V × 1 g/cm³. Volume uncertainty is σ_V ≈ √2·σ_bal / ρ_water, with σ_bal = balance repeatability. Assuming σ_bal equals one readability digit:

| Item | Volume | Buoyancy reading | 0.01 g balance | 0.001 g balance |
|---|---|---|---|---|
| 2 g 22K ring | 0.113 cm³ | ~0.113 g | **≈12.5%** volume/density error (1σ) | **≈1.25%** |
| 5 g 24K bar | 0.259 cm³ | — | ≈5.5% | ≈0.55% |
| 15 g 22K bangle | 0.85 cm³ | — | ≈1.7% | ≈0.17% |

- If only rounding error applies (σ = d/√12), these errors fall by about 3.5×.
- On top of this come bubbles (relative effect largest on small, intricate items like chains), wire meniscus and droplets, and water temperature (water density changes about 0.1–0.3% between 20 and 30 °C, from standard tables not fetched here).
- Practical consequence: **a 0.001 g balance with a density kit is the right gold standard for 2–15 g items**. A 0.01 g scale is too coarse for items under ~5 g. A carefully run hydrostatic test (0.2–1.3%) should beat any photo method by about 5–10×, but uncontrolled shop practice can be far worse, as the GIA 13.0 vs 14.9 g/cm³ result shows.
- **Screening thresholds:**
  - Brass (≈8.5) vs 22K (≈17.7): a ~52% density deficit, easily detectable even at 25% volume error.
  - 18K (≈15.2–15.6) vs 22K: ~12–14% deficit, not reliably separable at the current 10.8% mean / 25% p90 photo error, but separable by a 0.001 g hydrostatic test.
  - Partially hollow or core-filled items with less than ~25% density deficit sit in the ambiguous band for photo methods.
  - Tungsten-core fakes defeat both photo-density and hydrostatic screening and require XRF + ultrasound or assay.
- Positioning: the photo-density system is a triage screen that sits *below* hydrostatic weighing and XRF in the lender's evidence chain. It is not a replacement. This matches RBI's instrument-neutral rules and lenders' own framing of density as "supporting".

### Gaps
- ISO 11426 (fire cupellation for gold alloys) text and stated precision were not retrieved. The ±0.05–0.1% figure comes from Evident's general guide, not the ISO text.
- No Indian gold-loan document with a numeric specific-gravity threshold or SOP was found. Muthoot, Manappuram and RBI texts retrieved do not specify density procedures.
- The NMIM page (shop densimeter 0.1 g/ml) is now 404; values rest on the indexed snippet.
- No manufacturer specification (e.g., a Mettler/Sartorius density kit manual) for solid-density accuracy at 0.1–1 cm³ volumes was retrieved. The table above is a derived estimate.
- No source was found on the prevalence of tungsten-core versus brass/copper-core fakes in Indian gold-loan fraud.

---

## Q6. Typical density ranges of 22K/24K/18K gold alloys (bounding label noise)

### Takeaway
Theoretical 22K (916) density spans about **17.45–18.24 g/cm³** depending on the Cu/Ag balance (17.63 Cu-only, 17.73 Cu+Ag, 18.06 Ag-only). Labels computed with a nominal 17.7 therefore carry roughly −1.4% to +3% volume-label error from alloy choice alone. Finished ornaments run *lower* than theoretical because of solder and porosity, so true volume is likely larger than the label.

### Cited Findings
- Jewelry density table (theoretical, 20 °C, ±1%):
  - **K24 19.32**
  - **K22 (916): 17.63 (Cu) / 17.73 (Cu+Ag) / 18.06 (Ag); range 17.45–18.24**
  - K20 (834): 16.19 / 16.42 / 16.94; range 16.03–17.11
  - **K18 (750): 14.99 / 15.24 / 15.96; range 14.84–16.12**
  - K14 (584): 13.04 / 13.38 / 14.30; range 12.91–14.44
  - K10 (417): 11.54 / 11.91 / 12.96; range 11.42–13.09
  - 14K white gold 14.82
  - Elements: Cu 8.93, Ag 10.53, Zn 7.13, Ni 8.90, Pd 12.02
  - "Finished ornaments tend to show lower density than theoretical values."
  - [Jewelry Density Table (flume.de PDF, 2011)](https://www.flume.de/media/4b/38/62/1671071625/pimFile_0000006262.pdf)
- 18K with equal Ag and Cu: about 15.4–15.45 g/cm³; 22K about 17.7 g/cm³ (17.5–17.8 depending on alloy). — [LBMA density of gold](https://www.lbma.org.uk/wonders-of-gold/items/density-of-gold); [CAMEO yellow gold](https://cameo.mfa.org/wiki/Yellow_gold); [StoneX Bullion](https://stonexbullion.com/en/blog/density-of-gold/)
- One web table lists 22K at 15.6 g/cm³, which conflicts with all other sources and appears erroneous. — [search summary noting conflict](https://www.qcc.cuny.edu/biologicalSciences/faculty/RScal/gems/precmetal.html)
- Fineness conventions: 916 ≈ 22K, 750 ≈ 18K, 999 = 99.9%. — [IIFL 2026](https://www.iifl.com/blogs/gold-loan/gold-coin-purity-testing-for-loans-how-it-works)
- US plumb law allows ±3 ppt. A 14K item's ±3 ppt band equals 14.88–14.96 g/cm³, i.e. purity tolerance maps to a density band of only about ±0.3%. — [GIA 1992 PDF](https://gia.edu/doc/Methods-for-Determining-Gold-Content-of-Jewelry-Metals.pdf)

### Inferences
- Label noise floor. The true 22K density lies in [17.45, 18.24], and finished pieces are often lower still (solder, porosity, possible Zn/Cd solders in Indian KDM/916 jewelry). Label volume = m/17.7 is therefore off by about −1.4% (Cu-rich, ρ=17.45) to +3% (Ag-rich, ρ=18.24). Under-karated or porous items push the true volume above the label by several percent more.
- A realistic irreducible label-noise floor is ~1.5–3% for well-made 22K items and possibly more for older or repaired ornaments. A slice of the project's 7.75% median error may be label error rather than model error. Re-labelling the 12 objects with hydrostatic volumes (0.001 g balance) would remove this ambiguity and is cheap.
- 24K coins and bars (999) are tightly constrained (19.13–19.51 range per the table), so they are the cleanest calibration objects for labels.

### Gaps
- No source was retrieved on the actual composition spread (Cu/Ag/Zn/Cd) of Indian 916 jewelry or on measured density of finished Indian ornaments vs theoretical.

---

## Q7. Synthesis: what accuracy is realistic for (a) 6–7 photos, (b) dense video/turntable capture, (c) physical measurement

### Takeaway
- **(a) 6–7 calibrated photos: about 5–10% median, 10–25% tail** is state of the art for non-convex objects, even ones 100× larger. The project's 7.75% median / 10.8% mean / p90 25% sits at that level.
- **(b) Dense capture:** about 1–5% on large matte objects (VolE 1.2–3%, Roussel seeds 0.1–0.2% on spheres). Expect worse on small, specular, thin jewelry.
- **(c) Hydrostatic weighing with a 0.001 g balance:** about 0.2–1.3% for 2–15 g items, with lab systems at 0.001 g/cm³. Fire assay and XRF answer purity, not volume, at ±0.05–0.1% and ±5–15 ppt.

### Cited Findings
- Few views:
  - Silhouette carving gives about +10% bias at 3 views and under 1% only at 11–12 or more views (ideal convex case). — [Roussel et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4895124); [Cherepashkin et al. 2023](https://openaccess.thecvf.com/content/ICCV2023W/CVPPA/papers/Cherepashkin_Deep_Learning_Based_3d_Reconstruction_for_Phenotyping_of_Wheat_Seeds_ICCVW_2023_paper.pdf)
  - With 30 images, MetaFood 2024 winners scored about 4.8–8.5% mean volume error on 85–590 cm³ foods. — [MetaFood 2024](https://arxiv.org/html/2407.09285v1)
  - Oranges: 1.9% RMS with 4 images on a near-ellipsoidal fruit. — [orange volume paper](https://agro.icm.edu.pl/agro/element/bwmeta1.element.agro-article-2cb8c57d-cdf8-49b7-8c3e-8f2f9a22a05a/c/Determination_of_orange.pdf)
- Dense:
  - About 200 frames: 7.45% (VolETA), 13.7% (ININ). — [MetaFood 2024](https://arxiv.org/html/2407.09285v1)
  - VolE: 3.08% (MTF), 1.22% with about 1,000 frames and AR-scaled capture. — [VolE](https://arxiv.org/html/2505.10205v1)
  - 36-view turntable: −0.19% on a 3 mm ball. — [Roussel 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4895124)
- Single image or implicit scale: 19–46% MAPE. — [MetaFood 2024](https://arxiv.org/html/2407.09285v1); [arXiv 2602.13041](https://arxiv.org/html/2602.13041)
- Physical:
  - Lab hydrostatic system ±0.001 g/ml; shop densimeter ±0.1 g/ml. — [NMIM](https://nmim.gov.my/index.php/publications/articles/purity-gold)
  - Uncontrolled hydrostatic practice can be off by more than 10% (14K: 13.0 vs about 14.9 g/cm³). — [GIA 1992](https://gia.edu/doc/Methods-for-Determining-Gold-Content-of-Jewelry-Metals.pdf)

### Inferences
- **Suggested wording for the report:**
  - "Published few-view reconstruction on objects 100× larger achieves ~5–10% median volume error. Our 7.75% median on sub-cm³ specular jewelry is at that level, and the remaining long tail (p90 25%) matches the per-item outliers seen in every published benchmark."
  - "Dense or turntable capture could plausibly bring the median to ~2–5%, limited by specularity, thin-section thickness (a 0.05 mm error on a 0.8 mm bar is ~6%), and label noise (~1.5–3%)."
  - "Hydrostatic weighing on a 0.001 g balance (~0.2–1.3%) is the gold standard and should be used both to re-label the training set and as the confirmatory test for flagged items."
- Decision implication: at current error, the photo method reliably separates brass, copper or plated-base-metal fakes (about 50% density deficit) from 22K. It cannot reliably separate 18K from 22K (about 13% deficit) or partially hollow items, and it cannot detect tungsten-core fakes at all. Flagged items should escalate to hydrostatic weighing, XRF and, for bars and coins, ultrasound.
- Error budget at view count 6–7, in decreasing likely magnitude:
  1. Hidden concavities and thin thickness
  2. Specular segmentation
  3. Residual hull bias after regression
  4. Label noise (1.5–3%)
  5. Pose and scale (small with ChArUco)

### Gaps
- No study was found measuring sub-1 cm³ metallic objects with any image method against hydrostatic ground truth. The project's own data is likely the only such evidence.
- The view-count ablation in the literature is for convex objects. No published curve exists for ring/bangle/chain topologies.
