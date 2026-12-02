# Feed-forward multi-view / monocular geometry foundation models for sub-mm height of small specular gold items (as of Dec 2026)

Scope: can VGGT-class multi-view models, monocular depth/normal models, plane-anchored affine-depth alignment, or learned MVS networks give the thickness/height of a 0.8–15 mm gold item lying on a ChArUco board, from 6–7 calibrated 4K phone photos taken ~25–30 cm away (1 top-down + ~5 at ~45° elevation), running on an RTX 5060 laptop (8 GB, Windows 11)?

Back-of-envelope numbers used below (my own calculation, not from a source; it assumes a ~70° horizontal-FOV phone main camera at 3840 px width): focal ≈ 1920 / tan(35°) ≈ 2,740 px, so at Z = 300 mm one full-res pixel ≈ 0.11 mm on the board. A 0.8 mm coin is 0.27% of the camera distance. Downscaling the full frame to a 518 px long side (VGGT/MapAnything/Pi3) makes a pixel ≈ 0.8 mm, so the coin is about 1 network pixel thick.

---

## Q1. Multi-view feed-forward models (VGGT, DUSt3R, MASt3R, Fast3R, CUT3R, π3/Pi3X, MapAnything, Depth Anything 3, 2026 successors): conditioning on known cameras, DTU accuracy, licenses, resolution, VRAM

### Takeaway
Several current models can take **known intrinsics and/or poses as input**: MapAnything, Pi3X, Depth Anything 3 (pose-conditioned), WorldMirror/HunyuanWorld-Mirror, Pow3R and OmniVGGT. VGGT, VGGT-Ω, DUSt3R/MASt3R (as networks), Fast3R and CUT3R take images only. The best published DTU object numbers for feed-forward models are about **1.2–2 mm Chamfer** under the Depth Anything 3 protocol, even with ground-truth poses (DA3-Large 1.23 mm, VGGT 1.44 mm, Pi3 1.72 mm). VGGT's own paper reports a more favourable 0.38 mm under its own protocol. Classical/learned MVS with GT cameras reaches about 0.28–0.30 mm. All of these run at about 504–518 px, which works against sub-mm detail. Only a few checkpoints are licensed for commercial use: MapAnything-apache, DA3-Small/Base/Metric/Mono, VGGT-1B-Commercial (gated) and, possibly, Pi3 (conflicting licence labels).

### Cited Findings

**Conditioning on known cameras**
- **MapAnything (Meta, 3DV 2026):** inputs are images plus optional `intrinsics` *or* `ray_directions`, `depth_z` (requires intrinsics/rays), `camera_poses` (4×4 or quaternion+translation, OpenCV cam2world) and an `is_metric_scale` flag. Per-input `ignore_*` flags exist. If any view has a pose, the reference (first) view must have one too. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything)
- MapAnything two-view ablation, averaged over ETH3D, ScanNet++ v2 and TartanAir v2 (column alignment approximate, flattened table):

  | Inputs | Points rel | Pose AUC | Depth rel |
  |---|---|---|---|
  | Images only | 0.08 | 56.0 | 0.07 |
  | + Intrinsics | 0.07 | 64.7 | 0.06 |
  | + Intrinsics + Poses | 0.06 | 93.6 | 0.06 |
  | + Intrinsics + Poses + Depth | 0.02 | 94.8 | 0.02 |

  — [MapAnything arXiv 2509.13414v3](https://arxiv.org/html/2509.13414v3)
- MapAnything reports **no DTU or object-level results**. DTU was excluded from its robust multi-view depth benchmark because it is not metric. Training resizes so that the maximum dimension is **518 px**. The backbone is a DINOv2 ViT-G init with a 16-layer alternating-attention transformer. Its listed limitation is that it "does not explicitly account for noise or uncertainty in geometric inputs". — [MapAnything arXiv](https://arxiv.org/html/2509.13414v3)
- **Pi3X** (upgraded π³) supports optional injection of camera poses, intrinsics and depth. — [Pi3X HF model card](https://huggingface.co/yyfz233/Pi3X); [Pi3 GitHub](https://github.com/yyfz/Pi3)
- **Depth Anything 3 (DA3, ByteDance, Nov 2025; ICLR 2026):** if cameras are available, a lightweight MLP encodes FOV, quaternion rotation and translation into a per-view camera token that joins all attention layers. Otherwise a shared learnable token is used. Pose conditioning was enabled with probability 0.2 during training. — [DA3 arXiv 2511.10647](https://arxiv.org/html/2511.10647v1)
- DA3's model table marks "Pose Cond." for all any-view models (Small/Base/Large/Giant/Nested). DA3METRIC-LARGE and DA3MONO-LARGE are monocular. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md)
- **WorldMirror / HunyuanWorld-Mirror (Tencent, Oct 2025; ICML 2026 poster):** accepts optional calibrated intrinsics, camera poses and depth ("any-prior prompting").
  - Intrinsics (normalized focal and principal point) and poses (quaternion + normalized translation) each go through a 2-layer MLP into one token. Depth goes through a patch-size convolution and is added to the image tokens.
  - Each prior was dropped with p = 0.5 during training.
  - Supports 300–700 px inputs.
  — [WorldMirror arXiv 2510.10726](https://arxiv.org/html/2510.10726v1); [ICML 2026 poster](https://icml.cc/virtual/2026/poster/65052)
- **Pow3R (Naver, CVPR 2025):** a DUSt3R derivative that accepts any subset of intrinsics, relative pose and dense/sparse depth. Intrinsics become rays added to patches, and pose is embedded via a CLS token. A review reports that GT intrinsics give a ~19% relative improvement in MVS, while poses alone can sometimes degrade results. — [Pow3R CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Jang_Pow3R_Empowering_Unconstrained_3D_Reconstruction_with_Camera_and_Scene_Priors_CVPR_2025_paper.html); [Pow3R search summary / arXiv 2503.17316](https://arxiv.org/abs/2503.17316v1)
- **OmniVGGT (Nov 2025):** takes images plus an arbitrary number of camera parameters (poses, intrinsics) or depth maps. — [OmniVGGT arXiv 2511.10560](https://arxiv.org/html/2511.10560v2)
- **VGGT:** the paper does not describe accepting known cameras as input. Its camera head predicts cameras, and the DTU comparison stresses that VGGT runs without GT cameras. — [VGGT arXiv 2503.11651](https://arxiv.org/html/2503.11651)
- **VGGT-Ω (VGGT-Omega, CVPR 2026 Oral, released 18 May 2026):** the quick-start takes images only. Cameras (`pose_enc` → `encoding_to_camera`) and depth are outputs, and the README mentions no camera-conditioning input. — [VGGT-Omega GitHub](https://github.com/facebookresearch/vggt-omega); [arXiv 2605.15195](https://arxiv.org/abs/2605.15195); [CVPR 2026 oral page](https://cvpr.thecvf.com/virtual/2026/oral/40381)

**DTU (object-level) accuracy, in mm (DTU native units)**
- VGGT paper, Table 2 (VGGT's own protocol):

  | Method | GT cameras | Acc | Comp | Overall |
  |---|---|---|---|---|
  | Gipuma | yes | 0.283 | 0.873 | 0.578 |
  | MVSNet | yes | 0.396 | 0.527 | 0.462 |
  | CIDER | yes | 0.417 | 0.437 | 0.427 |
  | PatchmatchNet | yes | 0.427 | 0.377 | 0.417 |
  | MASt3R | yes | 0.403 | 0.344 | 0.374 |
  | GeoMVSNet | yes | 0.331 | 0.259 | 0.295 |
  | DUSt3R | no | 2.677 | 0.805 | 1.741 |
  | **VGGT** | no | 0.389 | 0.374 | **0.382** |

  — [VGGT arXiv](https://arxiv.org/html/2503.11651)
- DA3 benchmark (22 DTU scans, all 49 views per scene), Chamfer distance in mm:

  | Method | Without poses | With GT poses |
  |---|---|---|
  | DUSt3R | 7.60 | 7.97 |
  | Fast3R | 6.88 | 8.20 |
  | MapAnything | 7.91 | 3.97 |
  | Pi3 | 3.28 | 1.72 |
  | VGGT | 2.05 | 1.44 |
  | DA3-Giant | 1.85 | 1.85 |
  | **DA3-Large** | 2.08 | **1.23** |
  | DA3-Base | 2.87 | 2.36 |
  | DA3-Small | 5.83 | 2.49 |

  — [DA3 arXiv](https://arxiv.org/html/2511.10647v1)
- WorldMirror Table 1, DTU, using π³'s fixed sequence mapping (Acc mean/med, Comp mean/med; units and alignment not stated in the extraction):

  | Method | Acc mean | Acc med | Comp mean | Comp med |
  |---|---|---|---|---|
  | Fast3R | 3.340 | 1.919 | 2.929 | 1.125 |
  | CUT3R | 4.742 | 2.600 | 3.400 | 1.316 |
  | VGGT | 1.338 | 0.779 | 1.896 | 0.992 |
  | π³ | 1.198 | 0.646 | 1.849 | 0.607 |
  | WorldMirror, no priors | 1.017 | 0.564 | 1.780 | 0.690 |
  | WorldMirror + intrinsics | 0.977 | 0.542 | 1.762 | 0.682 |
  | WorldMirror + pose | 0.990 | 0.548 | 1.847 | 0.686 |
  | WorldMirror + depth | 0.831 | 0.506 | 1.022 | 0.599 |
  | WorldMirror, all priors | 0.735 | 0.461 | 0.935 | 0.550 |

  — [WorldMirror arXiv](https://arxiv.org/html/2510.10726v1)
- A 2026 analysis of VGGT uncertainty on DTU reports Chamfer distances of COLMAP 0.53, DUSt3R 1.74, VGGT point head 0.59 and VGGT depth head 0.97 mm. It states that MASt3R has a lower CD than both VGGT variants. The table extraction was garbled; verify against the PDF. — [arXiv 2606.16479](https://arxiv.org/pdf/2606.16479)
- ETH3D point-map accuracy (VGGT paper): DUSt3R overall 1.005, MASt3R 0.826, VGGT point head 0.709, VGGT depth+camera 0.677. — [VGGT arXiv](https://arxiv.org/html/2503.11651)

**Resolution, VRAM and runtime**
- **VGGT:** trained with a 518 px longer side. Runtime and peak memory on an H100 at 336×518 (backbone only, FlashAttention-3):

  | Frames | Time | Memory |
  |---|---|---|
  | 4 | 0.07 s | 2.45 GB |
  | 8 | 0.11 s | 3.23 GB |
  | 10 | 0.14 s | 3.63 GB |

  — [VGGT arXiv](https://arxiv.org/html/2503.11651)
- A 15 May 2026 VGGT fix freed redundant tensors, allowing about 2–3× more frames in the same memory. — [VGGT GitHub](https://github.com/facebookresearch/vggt)
- **VGGT-Ω checkpoints:** 1B-512 (512 px, "in-the-wild"), 1B-416-Reproduction (416 px, Sep 2026) and 1B-256-Text-Alignment. Peak memory at 624×416 on an A100, including model load: 6.02 GB for 1 frame, 6.67 GB for 10 frames. — [VGGT-Omega GitHub](https://github.com/facebookresearch/vggt-omega)
- **Default input sizes listed by MapAnything's wrapper:** MapAnything 518 px. VGGT, MoGe, Pi3 and Pi3X 518 px. VGGT-Omega, DUSt3R, MASt3R, MUSt3R and Pow3R 512 px. DA3 504 px. MapAnything's `memory_efficient_inference` and `minibatch_size=1` lower peak GPU memory. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything)
- **DA3:** base training resolution 504×504, with aspect variants up to 896×504. Throughput at 504×336 on an A100: DA3-Large 78 FPS, Giant 37.6 FPS, VGGT 34.1 FPS. — [DA3 arXiv](https://arxiv.org/html/2511.10647v1)
- **DA3METRIC-LARGE:** metric depth = focal × output / 300. DA3NESTED-GIANT-LARGE outputs metres directly. The `-1.1` checkpoints are retrained after a training-bug fix. DA3-Streaming runs in under 12 GB. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md)

**Licenses (code / weights)**
- **VGGT:** the code was relicensed on 29 Jul 2025 to allow commercial use (excluding military). `facebook/VGGT-1B` weights are CC-BY-NC-4.0. `facebook/VGGT-1B-Commercial` uses a custom "vggt-aup-license", is gated (manual/automated application form) and is reportedly about as good (Co3D AUC@30 90.37 vs 89.98). — [VGGT GitHub](https://github.com/facebookresearch/vggt); [HF VGGT-1B](https://huggingface.co/facebook/VGGT-1B); [HF VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) (license tag from HF API, queried Dec 2026); [README mirror with AUC numbers](https://huggingface.co/oxide-lab/VGGT-1B)
- **VGGT-Ω:** the repo LICENSE is the **FAIR Noncommercial Research License**, and the weights are gated on HF. — [VGGT-Omega LICENSE](https://raw.githubusercontent.com/facebookresearch/vggt-omega/main/LICENSE)
- **MapAnything:** code Apache 2.0. `facebook/map-anything-apache-v1` is Apache 2.0 (commercial-friendly). `facebook/map-anything-v1` (and the original `facebook/map-anything`) is CC-BY-NC 4.0. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything); [HF map-anything-apache-v1](https://huggingface.co/facebook/map-anything-apache-v1)
- **Depth Anything 3:** repo code Apache-2.0 (GitHub API). DA3-Small, DA3-Base, DA3METRIC-LARGE and DA3MONO-LARGE are Apache 2.0. DA3-Large(-1.1), DA3-Giant(-1.1) and DA3NESTED-GIANT-LARGE(-1.1) are CC BY-NC 4.0. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md); [HF DA3METRIC-LARGE](https://huggingface.co/depth-anything/DA3METRIC-LARGE)
- **π³ / Pi3X:**
  - GitHub README: code BSD-3-Clause, weights (Pi3 and Pi3X) CC BY-NC 4.0.
  - HF API license tags: Pi3X `cc-by-nc-4.0`, but the original `yyfz233/Pi3` carries `bsd-2-clause`.
  - The two sources conflict for the original Pi3 weights.
  — [Pi3 GitHub](https://github.com/yyfz/Pi3); [HF Pi3](https://huggingface.co/yyfz233/Pi3); [HF Pi3X](https://huggingface.co/yyfz233/Pi3X)
- **DUSt3R and MASt3R:** CC BY-NC-SA 4.0. — [DUSt3R](https://github.com/naver/dust3r); [MASt3R](https://github.com/naver/mast3r)
- **MUSt3R:** Naver custom **Non-Commercial License**. — [MUSt3R](https://github.com/naver/must3r)
- **Fast3R:** **FAIR Noncommercial Research License** (HF weights tagged `fair-nc`). — [Fast3R GitHub](https://github.com/facebookresearch/fast3r); [HF Fast3R](https://huggingface.co/jedyang97/Fast3R_ViT_Large_512)
- **CUT3R:** CC BY-NC-SA 4.0. — [CUT3R GitHub](https://github.com/CUT3R/CUT3R)
- **HunyuanWorld-Mirror:** custom "tencent-hunyuanworld-mirror-community" license (HF tag). Terms were not reviewed here. — [HF HunyuanWorld-Mirror](https://huggingface.co/tencent/HunyuanWorld-Mirror)

### Inferences
- For this pipeline the useful property is **metric pose + intrinsics conditioning**, because the ChArUco board already provides both. The commercially usable options are **MapAnything-apache-v1** (intrinsics + poses + optional depth) and **DA3-Base/Small** (pose conditioning; Apache). DA3-Large, which has the best DTU result with poses (1.23 mm), is CC BY-NC. Pi3X and VGGT-Ω are non-commercial. A gold-loan fraud screening product would be commercial use, so licensing rules out most of the top performers.
- **Even with GT poses, the best feed-forward DTU Chamfer is about 1.2–1.9 mm (DA3 protocol).** VGGT's own protocol gives 0.38 mm, but other protocols give 1.3–2 mm for the same network, so treat sub-0.5 mm claims as protocol-dependent. Errors of this size are larger than a 0.8 mm coin and about 10–20% of a 5–10 mm bangle profile. They are also average surface-distance errors, not systematic height bias, and they were measured on matte/textured DTU objects.
- Because these models run at 504–518 px, a full 4K frame is downscaled ~7×. The object must be **cropped** so the item fills the network input; that keeps the effective GSD near native (~0.1–0.2 mm/px). Crops shift the principal point, so only the intrinsics-aware models (MapAnything, Pi3X, WorldMirror, DA3 with FOV) can represent them consistently. Close-up crops of a 2–6 cm object are probably further out of distribution than DTU.
- VRAM is not the bottleneck: 6–7 views at about 518 px fit comfortably in 8 GB for VGGT (about 3 GB on H100 at 8 frames) and VGGT-Ω (about 6.7 GB at 10 frames, A100, 416 px). 1B-parameter models in fp16 are about 2 GB of weights.

### Gaps
- No published object-level benchmark for any of these models on small (<3 cm) metallic or specular items at 25–30 cm. DTU objects are matte/textured.
- No DTU numbers found for MapAnything with intrinsics + poses (its paper omits DTU; only DA3's benchmark of MapAnything with poses = 3.97 mm), for CUT3R in DA3's table, or for VGGT-Ω.
- WorldMirror DTU units and alignment protocol were not stated in the extracted text.
- DTU camera-to-object distance was not confirmed (dataset page gives 1600×1200 images, 49/64 positions). Error-per-distance scaling to the 30 cm setup is therefore approximate. — [DTU dataset page](https://roboimagedata.compute.dtu.dk/?page_id=36)
- VGGT-1B-Commercial's exact AUP terms (gated) were not readable without login.
- Pow3R's DTU MVS numbers were not retrieved, and Pow3R's weights licence was not checked (likely Naver non-commercial, unverified).

---

## Q2. Monocular metric/relative depth and normals (Depth Anything V2, Depth Pro, MoGe/MoGe-2, Metric3D v2, UniDepth V2, Marigold, StableNormal, DSINE, Lotus, 2026 models): licenses, fine detail, specular handling

### Takeaway
MoGe-2 (MIT code and weights) is the strongest **permissively licensed** monocular geometry model. Its affine-invariant relative depth error averages about 5.6% across 10 datasets; it is fast and light (≤1.3 GB fp16 at 3,600 tokens) and runs up to ~7,200 tokens (~1.4 MP). Depth Pro is sharper on some edge benchmarks, but its weights are **research-only**. On specular/transparent surfaces (Booster), even after per-image scale-shift alignment, Depth Anything V2's AbsRel on the specular/transparent regions is **0.081**, about 3× its error elsewhere (0.029). At 30 cm that is ~24 mm of mean error versus a 0.8–15 mm target. Monocular depth therefore cannot measure thickness at this scale. Normals models (StableNormal, Lotus: Apache) could at best help with relative relief shape.

### Cited Findings

**Licenses (from HF API tags / LICENSE files, queried Dec 2026)**
- **Depth Anything V2:** code Apache-2.0. **Small** weights Apache-2.0; **Large** CC-BY-NC-4.0. — [DA-V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2); [HF DA-V2-Large](https://huggingface.co/depth-anything/Depth-Anything-V2-Large); [HF DA-V2-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)
- **Depth Pro (Apple):** code under an Apple custom permissive licence. **Weights under the "Apple Machine Learning Research Model" licence, "for the sole purpose of scientific research"** (HF tag `apple-amlr`). — [ml-depth-pro](https://github.com/apple/ml-depth-pro); [HF apple/DepthPro LICENSE](https://huggingface.co/apple/DepthPro)
- **MoGe / MoGe-2 (Microsoft):** code MIT. HF weights `Ruicheng/moge-2-vitl`, `moge-2-vitl-normal` and `moge-vitl` are all tagged MIT; the normal-head card was updated Sep 2026. — [MoGe GitHub](https://github.com/microsoft/MoGe); [HF moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal)
- **Metric3D (v2):** code BSD-2-Clause. The HF weight repo carries no license tag. — [Metric3D GitHub](https://github.com/YvanYin/Metric3D); [HF JUGGHM/Metric3D](https://huggingface.co/JUGGHM/Metric3D)
- **UniDepth (V1/V2):** CC BY-NC 4.0 (repo LICENSE). — [UniDepth GitHub](https://github.com/lpiccinelli-eth/UniDepth)
- **Marigold:** code Apache-2.0. Depth v1-1, normals v1-1 and IID v1-1 weights are tagged **openrail++**. — [Marigold GitHub](https://github.com/prs-eth/Marigold); [HF marigold-depth-v1-1](https://huggingface.co/prs-eth/marigold-depth-v1-1); [HF marigold-normals-v1-1](https://huggingface.co/prs-eth/marigold-normals-v1-1)
- **StableNormal:** code and weights (v0-1) Apache-2.0. — [StableNormal GitHub](https://github.com/Stable-X/StableNormal); [HF stable-normal-v0-1](https://huggingface.co/Stable-X/stable-normal-v0-1)
- **Lotus:** code and weights (depth g-v2-1, normal g-v1-1) Apache-2.0. — [Lotus GitHub](https://github.com/EnVision-Research/Lotus); [HF lotus-normal-g-v1-1](https://huggingface.co/jingheya/lotus-normal-g-v1-1)
- **DSINE:** Imperial College software licence restricted to "**non-commercial, internal or academic research purposes**". Commercial use requires contacting Imperial. — [DSINE GitHub](https://github.com/baegwangbin/DSINE)
- **DA3METRIC-LARGE / DA3MONO-LARGE** (monocular members of DA3): Apache 2.0. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md)

**Accuracy, resolution and fine detail**
- **MoGe-2 (arXiv 2507.02546):** single image in, metric point map out; focal and shift are recovered post hoc. 326M parameters. Trained on 1,200–3,600 tokens, tested to 7,200. Latency and memory on an A100:

  | Tokens | fp16 latency | fp16 VRAM |
  |---|---|---|
  | 1,200 | 29 ms | 0.96 GB |
  | 3,600 | 55 ms | 1.3 GB |

  — [MoGe-2 arXiv](https://arxiv.org/html/2507.02546v1)
- MoGe-2 headline averages compared with other monocular models:

  | Metric | MoGe-2 | Depth Pro | UniDepth V2 | Metric3D V2 | DA V2 |
  |---|---|---|---|---|---|
  | Affine-invariant relative depth Rel (10 datasets) | 5.62 | 7.65 | 6.42 | 7.66 | 8.48 |
  | Metric point Rel (7 datasets) | 8.19 | 13.7 | 10.1 | – | – |
  | Metric point δ1 | 93.6 | 81.9 | 91.9 | – | – |
  | Boundary-F1 average rank (lower is better) | 1.75 | **1.50** | 3.75 | 5.25 | 3.75 |

  On boundary F1, Depth Pro leads on Sintel and Spring; MoGe-2 leads on iBims-1. — [MoGe-2 arXiv](https://arxiv.org/html/2507.02546v1)
- MoGe-2's stated limitations: it "struggles with capturing extremely fine structures, such as thin lines and hair", and metric-scale ambiguity can cause deviations out of distribution. The paper notes that SfM-based real training labels **miss reflective and metallic surfaces**, which motivated its data-refinement pipeline. — [MoGe-2 arXiv](https://arxiv.org/html/2507.02546v1)
- **Depth Pro:** produces "a 2.25-megapixel depth map in 0.3 seconds on a standard GPU". It needs no intrinsics and estimates focal length itself (v2, Apr 2025). — [Depth Pro arXiv 2410.02073](https://arxiv.org/abs/2410.02073)
- **DA3METRIC-LARGE** metric accuracy (δ1 / AbsRel): NYUv2 0.963 / 0.070, KITTI 0.953 / 0.086, ETH3D 0.917 / 0.104, DIODE 0.838 / 0.128. — [DA3 arXiv](https://arxiv.org/html/2511.10647v1)
- 2026 evaluations of monocular depth:
  - SpatialArena (tech report, 24 Nov 2026; 52 models, 23 datasets) finds single-image depth "close to saturation on public benchmarks". It also finds that fitting depth in the wrong space (depth vs disparity) nearly triples error, and that feed-forward multi-view models match or surpass monocular specialists. — [SpatialArena arXiv 2611.32816](https://arxiv.org/abs/2611.32816)
  - "What the Averages Hide" (arXiv 2611.20518, Nov 2026) argues that monocular metric models still fail in everyday scenes, mainly on **scale**. — [arXiv 2611.20518](https://arxiv.org/pdf/2611.20518)

**Specular / transparent benchmarks**
- **Booster** (Ramirez et al.): 4112×3008 indoor dataset of specular and transparent surfaces with dense GT disparity and material masks. Splits: 228 train, 191 stereo test and 187 mono test images, with test GT withheld. MiDaS fails on large transparent surfaces. — [Booster arXiv 2301.08245](https://arxiv.org/html/2301.08245v3)
- Zero-shot results on Booster (scale-shift-invariant evaluation), all pixels vs ToM (transparent/mirror) regions:

  | Model | AbsRel, all | AbsRel, ToM | δ1.05, all | δ1.05, ToM |
  |---|---|---|---|---|
  | Depth Anything V1 | 0.061 | 0.161 | – | – |
  | Metric3D | 0.078 | 0.148 | – | – |
  | DepthFM | 0.051 | 0.083 | – | – |
  | Depth Anything V2 | 0.034 | **0.081** | 0.802 | 0.644 |
  | DA-V2 fine-tuned on Hypersim with random tone-mapping and ToM-region guidance | 0.023 | **0.027** | – | 0.859 |

  For DA-V2, AbsRel on the non-ToM ("other") regions is 0.029. — [Zhang et al., arXiv 2408.06083](https://arxiv.org/pdf/2408.06083)
- The NTIRE 2025 challenge report (HR depth from images of specular and transparent surfaces) notes that recent foundation models such as Depth Anything V2 show "surprising effectiveness" on transparent or mirroring surfaces. The TRICKY 2024 challenge stated that reflective/transparent depth "remains largely unaddressed". — [NTIRE 2025 report arXiv 2506.05815](https://arxiv.org/html/2506.05815v1); [TRICKY 2024 (via search summary of the Zhang et al. paper)](https://arxiv.org/pdf/2408.06083)

### Inferences
- **Scale of error vs target.**
  - After *per-image GT-based* scale-shift alignment, the best zero-shot error on specular/transparent regions (DA-V2, AbsRel 0.081) is ~24 mm at 300 mm. The fine-tuned ToM model (0.027) is still ~8 mm.
  - A 0.8 mm coin needs about 0.27% relative depth, roughly 10–30× better than any reported monocular result.
  - For 10–15 mm items (bangle cross-section height, ring band width standing up), monocular depth might give a coarse ±several-mm height, useful at best as a weak prior.
- Booster's ToM class is glass/mirror. Polished gold is a coloured, strongly specular metal that also shows mirror reflections of the board and the phone/user, so Booster ToM numbers are the closest available proxy rather than a direct measure.
- **Normal estimators** (StableNormal, Lotus: Apache; Marigold-normals: openrail++; MoGe-2 normal head: MIT) could capture embossing orientation on coins/bars. Integrating normals gives relative relief up to a constant, not the absolute **edge thickness** of a flat coin. From the top view the coin rim/side wall is barely visible, and from 45° views it spans only a few pixels. Specular highlights would also bias the normals. They are not a route to absolute thickness.
- MoGe-2's light footprint (≤1.3 GB fp16) and permissive licence make it the practical monocular candidate. DA3METRIC/DA3MONO (Apache) are alternatives. Depth Pro and UniDepth are disqualified for commercial use, and DSINE is too.

### Gaps
- No benchmark found that evaluates monocular depth on **metallic/gold** objects at close range, or on sub-cm relief.
- Booster numbers for Depth Pro, MoGe-2, Marigold and DA3 on ToM regions were not found.
- I did not re-verify whether the Depth Pro and MoGe-2 inference APIs accept a known focal length / FOV as input. From memory, Depth Pro's README `infer(image, f_px=...)` and MoGe's `fov_x` argument suggest they do; this needs checking in the repos.
- No license tag was found on Metric3D's HF weights; Metric3D v2 weights terms are unclear.

---

## Q3. Aligning affine-invariant depth to metric using a known plane (the board): documentation and achievable precision

### Takeaway
Aligning affine-invariant depth with a least-squares or robust scale-and-shift fit is standard practice: it is how MiDaS, Marigold, Booster and SpatialArena evaluate. RANSAC plus closed-form least squares against sparse metric points is documented. **A board-plane-specific variant was not found in the literature**, though it is the same maths, with the ChArUco-derived per-pixel metric depth as the target. The precision you can reach is capped by the model's *non-affine* local errors near the object, not by the fit. On specular regions those errors are several percent of depth (Q2), i.e. ~10–25 mm at 30 cm.

### Cited Findings
- Fitting affine-invariant depth to sparse metric depth by minimizing a least-squares error in inverse-depth space is documented in "Relative Pose Estimation through Affine Corrections of Monocular Depth Priors". — [arXiv 2501.05446](https://arxiv.org/html/2501.05446v3)
- MDE-VIO (2026) uses RANSAC to pick inliers with a positive-scale constraint, then refines with closed-form least squares. — [MDE-VIO arXiv 2602.11323](https://arxiv.org/pdf/2602.11323)
- SPADE reports that when anchor points are spatially clustered, a joint scale-and-shift fit can overfit the shift and even yield a **negative scale** that inverts depth ordering. It falls back to a scale-only fit. — [SPADE arXiv 2510.25463](https://arxiv.org/pdf/2510.25463)
- SpatialArena: plain least squares is outlier-sensitive (it uses an IRLS robust loss). Fitting in the wrong space (depth vs disparity) "nearly triples" error, so fit in the model's native output space. — [SpatialArena arXiv 2611.32816](https://arxiv.org/abs/2611.32816)
- Robust median/MAD scale-shift normalization (MiDaS-style) is used for both training and evaluation. — [Zhang et al. arXiv 2408.06083](https://arxiv.org/pdf/2408.06083); [Marigold arXiv 2312.02145](https://arxiv.org/pdf/2312.02145)

### Inferences
- **Geometry of the board case.** A single plane spans a wide depth range only in the oblique (45°) views; in the top-down view the board pixels are nearly equidistant.
  - In the top-down view, scale and shift are poorly separable: nearly constant board depth is the "clustered anchors" degeneracy that SPADE describes. Expect an unstable fit there and use the 45° views.
  - In the 45° views the board gives a well-conditioned depth gradient, so the affine fit itself can be very precise. The fit residual on board pixels around the object is a direct, per-photo estimate of local model error and should be logged.
- Even a perfect affine fit leaves the model's local, content-dependent distortions. Monocular networks smooth small relief and are biased on specular pixels (Q2), so the object's predicted height above the plane inherits errors of the order of AbsRel × depth (several mm or more) rather than the fit residual.
- A more defensible use of plane anchoring is with **multi-view models that take the board-derived metric depth as an input prior** (MapAnything `depth_z`, WorldMirror depth prior, Pi3X depth, Pow3R sparse depth), with the object pixels masked out. The network then only has to infer the object's offset from the known plane. In WorldMirror, the depth prior gave the largest DTU gain of any single prior (Acc 1.017 → 0.831; Comp 1.780 → 1.022), though that prior covered all pixels, not just the background.

### Gaps
- No paper found that reports the precision of plane-anchored (ground-plane/board) affine alignment for measuring small object heights.
- No data on how far monocular depth is non-affine within a ~5 cm neighbourhood of a specular object.

---

## Q4. Multi-view stereo networks for objects (MVSNet family, MVSFormer++, GeoMVSNet, 2025–2026): DTU accuracy in mm and few-view behaviour

### Takeaway
Learned MVS with **known cameras** remains the most accurate route on DTU: GeoMVSNet 0.295 mm and MVSFormer++ 0.2805 mm overall, versus ≥0.38 mm (best case) to ~1.2–2 mm for feed-forward pose-free models. These networks normally use **1 reference + 4 source views**, similar to the 6–7 views here, and they consume the exact calibrated poses the ChArUco board provides. Their weakness is the photo-consistency assumption, which strongly specular gold violates. They are Apache-2.0 licensed.

### Cited Findings
- DTU overall (mm, GT cameras): GeoMVSNet 0.295, MASt3R (with GT cameras, triangulated) 0.374, PatchmatchNet 0.417, CIDER 0.427, MVSNet 0.462, Gipuma 0.578. — [VGGT arXiv Table 2](https://arxiv.org/html/2503.11651)
- MVSFormer++ (ICLR 2024; older result): full model on DTU, Acc 0.3090, Comp 0.2521, **Overall 0.2805**. Depth error ratios of 13.03 / 8.29 / 5.35 at 2 / 4 / 8 mm thresholds, from its ablation table. — [MVSFormer++ arXiv 2401.11673](https://arxiv.org/pdf/2401.11673)
- A 2025 AAAI paper (RRT-MVS) names GoMVS as the DTU state of the art before its own method. Exact numbers were not extracted. — [RRT-MVS AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/download/32418/34573)
- A Nov 2025 test-time-adaptation paper (MVS-TTA) evaluates MVSFormer++ and GeoMVSNet with relative-error metrics, which are not comparable with overall mm. — [MVS-TTA arXiv 2511.18120](https://arxiv.org/pdf/2511.18120)
- Licenses: MVSFormer / MVSFormer++ repo Apache-2.0 (active Nov 2026); GeoMVSNet Apache-2.0. — [MVSFormer GitHub](https://github.com/ewrfcas/MVSFormer); [GeoMVSNet GitHub](https://github.com/doubleZ0108/GeoMVSNet)
- DTU images are 1600×1200 from 49 or 64 robot-calibrated positions, with structured-light reference scans. — [DTU dataset page](https://roboimagedata.compute.dtu.dk/?page_id=36)

### Inferences
- **Geometric resolving power is not the limit; matching is.**
  - At full 4K resolution and ~0.11 mm/px GSD, two views ~45° apart triangulate a correctly matched point with ~0.5 px matching error to roughly 0.1 mm in height. That is enough in principle for a 0.8 mm coin. (My calculation: GSD × σ_px / sin(parallax angle) ≈ 0.11 × 0.5 / 0.7.)
  - Gold's view-dependent highlights and environment reflections break photo-consistency, so cost volumes on the object will be dominated by false matches. Matte DTU objects do not test this.
  - Possible mitigations, all untested here: cross-polarized capture, diffuse light tent, matte spray (not acceptable for customer collateral), or restricting MVS to the object's silhouette edges and board-contact points.
- A plane-sweep MVS anchored on the board plane (depth hypotheses = height above the board, 0–15 mm at ~0.05 mm steps) is a natural fit, because the hypotheses are known metrically.
- MVS networks are trained at ~1152×1600 crops, closer to the needed resolution than the 518 px feed-forward models.

### Gaps
- No MVS benchmark found for specular metallic objects (DTU contains some shiny scans, but no metric breakdown was found).
- No VRAM figures retrieved for MVSFormer++ or GeoMVSNet inference at 1.2–2 MP on an 8 GB GPU.
- No 2026 DTU state-of-the-art number retrieved, e.g. GoMVS or newer.

---

## Q5. Practical: Windows 11 + Blackwell (RTX 5060, sm_120), 8 GB VRAM, input-resolution limits vs needed resolution

### Takeaway
Blackwell is supported by official PyTorch builds from **2.7 (CUDA 12.8 wheels)** onward. The main friction on Windows is optional kernels (xformers, flash-attn) for sm_120. 8 GB is enough for 6–7 views at ~518 px with any of the 1B-class feed-forward models, and trivially enough for MoGe-2. The binding constraint is the **~504–518 px network input** (about 0.8 mm/px for a full frame), which requires tight crops around the item.

### Cited Findings
- PyTorch 2.7 (released 2025) added NVIDIA Blackwell support (prototype) with pre-built CUDA 12.8 wheels (`pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128`). Triton 3.3 adds Blackwell for `torch.compile`. The blog text names Linux x86 and arm64. — [PyTorch 2.7 blog](https://pytorch.org/blog/pytorch-2-7/)
- A user reports an RTX 5070 Ti working on Windows 11 with a cu128 PyTorch build. — [PyTorch forum: RTX 5070 Ti sm_120](https://discuss.pytorch.org/t/nvidia-geforce-rtx-5070-ti-with-cuda-capability-sm-120/221509)
- Older xformers builds raise NotImplementedError on compute capability 12.0. A community guide reports working xformers on an RTX 5070 Laptop with PyTorch 2.11 + cu128. — [PyTorch forum: xformers RTX50](https://discuss.pytorch.org/t/use-xformers-with-rtx50-series/224056)
- Building flash-attn from source for sm_120 reportedly crashes nvcc on backward kernels; community Windows wheels are version-pinned. — [flash-attention issue #2361](https://github.com/Dao-AILab/flash-attention/issues/2361)
- Some search-surfaced claims that "stable PyTorch lacked sm_120 as of early 2026" conflict with the official 2.7 release notes. Third-party packages such as "rtx-stone" make unverified claims and should be avoided. — [PyTorch 2.7 blog](https://pytorch.org/blog/pytorch-2-7/); [rtx-stone PyPI (unverified, avoid)](https://pypi.org/project/rtx-stone/)
- DA3's README links an issue about running on GPUs without xFormers support, and its Gaussian head needs a pinned gsplat commit. — [DA3 README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/main/README.md)
- The MapAnything README gives Linux-style conda/Python 3.12 setup and says nothing about Windows. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything)
- Memory data points:
  - VGGT, 8 frames at 336×518 (H100): 3.23 GB. — [VGGT arXiv](https://arxiv.org/html/2503.11651)
  - VGGT-Ω 512 checkpoint, 10 frames at 624×416 (A100, including model load): 6.67 GB. — [VGGT-Omega GitHub](https://github.com/facebookresearch/vggt-omega)
  - MoGe-2 at 3,600 tokens: 1.3 GB fp16. — [MoGe-2 arXiv](https://arxiv.org/html/2507.02546v1)
- Native resolutions:
  - Multi-view: MapAnything 518, VGGT 518, Pi3/Pi3X 518, DA3 504, DUSt3R/MASt3R/Pow3R/VGGT-Ω 512, WorldMirror 300–700 px. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything); [WorldMirror arXiv](https://arxiv.org/html/2510.10726v1)
  - Monocular: Depth Pro 2.25 MP. — [Depth Pro arXiv](https://arxiv.org/abs/2410.02073)
  - MoGe-2 up to ~7,200 tokens (≈1.4 MP). — [MoGe-2 arXiv](https://arxiv.org/html/2507.02546v1)

### Inferences
- **Resolution budget** (my calculation): a 2 cm ring cropped with ~25% margin spans ~25 mm. At 518 px that is ~0.05 mm/px, finer than native (~0.11 mm/px), so crops can preserve full sensor detail. A 6.5 cm bangle crop (~80 mm) at 518 px gives ~0.15 mm/px.
- Resolution is therefore not the fundamental blocker once crops are used. The blockers are (a) mm-level model error even on matte DTU, (b) specular failure and (c) licensing.
- 1B-parameter ViT-L/G models in fp16/bf16 on an 8 GB laptop GPU should handle 7 cropped views. Use PyTorch ≥2.7 cu128 and SDPA attention, and avoid xformers/flash-attn dependencies on Windows unless known-good wheels are pinned. WSL2 is a fallback if Windows-native builds fail.

### Gaps
- Not verified whether each repo (VGGT, MapAnything, DA3, Pi3, MoGe) runs natively on Windows without xformers. No official Windows statements were found.
- No first-hand 8 GB laptop benchmarks found for these models. Figures above are from A100/H100 and scale only roughly.

---

## Q6. Bottom-line feasibility: can any of these estimate the height of a 0.8–15 mm object above the board at ~30 cm?

### Takeaway
**Not to sub-millimetre precision, and not reliably for 0.8 mm coins/bars.**
- Feed-forward multi-view models conditioned on known poses reach about 1.2–2 mm Chamfer on matte DTU objects (DA3 protocol), and monocular models with board-plane alignment have several-mm to tens-of-mm errors on specular regions.
- For **5–15 mm items** (ring standing or lying, bangle cross-section, nuggets), pose-conditioned models (MapAnything-apache, DA3-Base; Pi3X / WorldMirror for research only) could plausibly supply a **coarse height/thickness prior (±1–3 mm)**. That prior could feed the existing correction regressor as a feature or bound the visual hull's vertical extent. It is not a final measurement.
- For flat 0.8 mm coins and bars, thickness is better taken from a known product spec (weight/denomination) or a purpose-built optical method than from these models.

### Cited Findings
- Best DTU Chamfer with GT poses: DA3-Large 1.23 mm, VGGT 1.44 mm, Pi3 1.72 mm, DA3-Giant 1.85 mm, MapAnything 3.97 mm. — [DA3 arXiv](https://arxiv.org/html/2511.10647v1)
- Learned MVS with GT cameras on DTU: 0.28–0.30 mm overall. — [MVSFormer++ arXiv](https://arxiv.org/pdf/2401.11673); [VGGT arXiv](https://arxiv.org/html/2503.11651)
- Monocular on specular/transparent regions (Booster, scale-shift aligned): DA-V2 AbsRel 0.081; specially fine-tuned model 0.027. — [arXiv 2408.06083](https://arxiv.org/pdf/2408.06083)
- In WorldMirror, providing depth/intrinsics/pose priors together improves DTU Acc from 1.017 to 0.735 and Comp from 1.780 to 0.935, the largest gain coming from the depth prior. — [WorldMirror arXiv](https://arxiv.org/html/2510.10726v1)

### Inferences
- **Errors relative to targets** (my arithmetic from the cited figures):
  - 1.2–2 mm average surface error is 150–250% of a 0.8 mm coin's thickness and ~10–20% of a 10 mm-tall item.
  - Volume error for flat items scales roughly with relative height error. Even the best case would leave ≥10% volume error on bangles and be useless on coins, compared with the current hull's 1.4–4.8× overestimate. So the models may still *reduce* the hull's gross overestimate for thicker items.
- **Most promising experiment** (if pursued; Apache-licensed parts only):
  1. Crop each of the 6–7 views tightly around the mask.
  2. Feed **MapAnything-apache-v1** the crop-adjusted intrinsics, board-derived metric poses and a `depth_z` prior equal to the board plane's metric depth on non-object pixels (object pixels zeroed/ignored).
  3. Read the object's predicted heights above the board plane.
  4. Validate against calipers on the real bangle/ring captures already in the repo.
  5. Run DA3-Base (pose-conditioned, Apache) as a second opinion.
  6. Log per-view board-plane residuals as an uncertainty signal.
- Expect specular highlights to cause "holes" or false depth (reflections of the board appear "inside" the metal at mirror depth). Consider using the masks plus confidence outputs (`depth_conf` in VGGT/DA3) to reject such pixels, and fall back to silhouette-only constraints there.
- For the thinnest items (coins/bars ~0.8 mm), an approach outside this feed-forward scope, such as a side/grazing view of the edge, shadow-based height or laser-line triangulation, would likely be needed. This is flagged for other researchers.

### Gaps
- No published experiment measures the height of a small specular object above a calibration board with any of these models. All feasibility statements here are extrapolations from DTU/Booster results plus my own geometric calculations.
- How model errors scale with camera distance and object size, and whether a 2 cm ring at 30 cm behaves like a DTU object, is unknown without a direct test on the project's real captures.
