# solweig 0.1.0b103: the GPU/CPU discrepancy

Date: 2026-11-17. Measured on a Linux machine with NVIDIA A100 GPUs (Vulkan backend) with solweig 0.1.0b103
(wgpu 27 / Vulkan). The scripts are in this folder; `runs/` (about 1.2 GB of npz files) and `logs/` are written by them
and are not part of the repository.

## Summary

* **GPU and CPU disagree: root cause found.** The GPU shadowing kernel (per-hour shadows and the SVF /
  shadow-matrix computation) **ignores every vegetation pixel whose trunk height (TDSM) is NaN**. Such a pixel casts
  no shadow, does not shade the ground under itself and does not block the sky. `SurfaceData.prepare` (array mode)
  sets TDSM to NaN wherever the trunk is under 1 m above ground. With TDSM = 0.25 x CDSM (as in `site_problem.py`),
  that is **all canopy 1-4 m tall**. The CPU kernel treats these pixels as a bush (crown down to the ground). That
  matches the analytic geometry and gives plausible Tmrt.

  | site | canopy >= 1 m (cells) | of which 1-4 m (NaN trunk) | Tmrt GPU - CPU (ground, mean 9-16 h) |
  |---|---|---|---|
  | athens | 5838 | 0 (0 %) | 0.000 K (shadows bit-identical) |
  | kronhuset | 2966 | 469 (16 %) | +0.57 K |
  | bilbao_w1 | 5210 | 2942 (56 %) | +2.37 K |
  | bilbao_w2 | 16628 | 6411 (39 %) | +3.63 K |

  Removing the 1-4 m canopy, or giving it a valid trunk, makes the two modes agree (≤ 0.01 K). Forcing NaN trunks on
  Athens (trunk ratio 0.10) creates a 1.2 K discrepancy there. **CPU mode is the correct one (high confidence).**
* **Consequence:** every GPU-mode number we have produced treats existing vegetation 1-4 m tall as missing: base Tmrt,
  `check()` cooling, the cached base shadow rasters that feed the TreePlanter surrogate and the greedy, and the policy
  rewards. Planted trees (trunk zone 2-3 m) are modelled the same in both modes; their background is not.

## Why GPU mode and CPU mode disagree

Scripts: `run_case.py` runs one base case with explicit backend toggles and input variants. It saves hourly
tmrt/shadow/kdown/kup/ldown/lup, all 15 SVF grids, the three bit-packed shadow matrices, walls and the DSM/DEM used.
Analysis scripts: `analyze_base.py`, `spatial.py`, `summary_tags.py`, `plausibility.py`, `synthetic.py`. Inputs are
identical to `SiteProblem._run_solweig`: full met day, TDSM = 0.25 CDSM, land cover when present.

### 1. Where the difference is

**Determinism.** Two separate processes per mode and site (gpu_a/gpu_b, cpu_a/cpu_b) are bitwise identical in every
array, for all three sites. Both modes are deterministic.

**Arrays (bilbao_w2, GPU vs CPU).**
* Identical: building SVF (total and four directions), building shadow matrix, walls, DSM/DEM.
* Vegetation SVF differs: `svf_veg` +0.033 and `svf_aveg` +0.040 on average over the ground. 44 % of pixels differ by
  more than 1e-4, by up to 0.97, with GPU showing more open sky. In the vegetation shadow matrices, 2.5 % (`vegshmat`)
  and 4.2 % (`vbshmat`) of bits differ.
* Hourly shadow: by day the GPU marks more ground as sunlit (+0.05 to +0.10; 5-11 % of ground pixels differ). At night
  the shadows are equal.

| hour (bilbao_w2) | sun alt | dTmrt | dShadow | dKdown W/m2 | dLdown | dLup |
|---|---|---|---|---|---|---|
| 0-5 | < 0 | -0.10 | 0 | 0 | -1.5 | 0 |
| 9 | 28.5 | +3.21 | +0.083 | +36 | -0.4 | +6.0 |
| 12 | 59.9 | +3.82 | +0.098 | +82 | +0.5 | +11.1 |
| 15 | 64.4 | +3.80 | +0.101 | +84 | +0.8 | +13.4 |
| 20 | 13.1 | +0.31 | +0.051 | 0 | +0.4 | +2.7 |

The night offset comes from the vegetation SVF (through Ldown). The daytime offset comes from missing vegetation
shade.

**Pixel classes** (window 9-16 h, GPU - CPU; `spatial.py`):

| class | bilbao_w2 | kronhuset | athens |
|---|---|---|---|
| ground under canopy | **+9.34 K** (dShadow +0.28) | **+3.37** | 0.000 |
| ground within 5 px of canopy | +2.81 | +1.37 | 0.000 |
| ground within 3 px of a building | +2.34 | +0.15 | 0.000 |
| open ground (other) | +0.47 | +0.03 | 0.000 |
| raster border (15 px) | +2.60 | +0.79 | 0.000 |
| slope > 5° | +4.71 | +1.41 | 0.000 |
| roofs | +0.11 | +0.00 | 0.000 |

All differences are positive (GPU warmer). In bilbao_w2, 12 % of ground pixels differ by more than 10 K, and the 99th
percentile is +29.6 K. The border and slope classes stand out only because they contain more vegetation; the
flat-DEM test below rules out terrain. Mapped per pixel, the hot spots line up with canopy 1-4 m tall, not with
canopy of 4 m or more.

### 2. Which component and which input

**What the source says.** `solweig.disable_gpu()` / `SOLWEIG_NO_GPU` turns off three Rust switches:
* `shadowing.disable_gpu()`, which covers the per-hour shadows **and** `skyview.calculate_svf` (SVF and shadow
  matrices, called from `SurfaceData.compute_svf`);
* `pipeline.disable_aniso_gpu()`;
* `pipeline.disable_gvf_gpu()`.

A fourth switch, `gvf_precompute_gpu`, is left on but dispatches nothing when the others are off. `run_case.py` sets
each switch separately.

| bilbao_w2 (S=shadow/SVF, A=aniso, G=GVF, P=GVF precompute; capital = GPU on) | Tmrt | minus CPU |
|---|---|---|
| default GPU (SAGP) | 49.216 | +3.629 |
| SOLWEIG_NO_GPU (sagP) | 45.588 | 0 |
| only shadow/SVF off (sAGP) | 45.588 | 0, **bit-identical to CPU** |
| only aniso off (SaGP) | 49.216 | +3.629 |
| only GVF + precompute off (SAgp) | 49.216 | +3.629 |
| only shadow/SVF on (Sagp) | 49.216 | +3.629 |
| GPU with SVF and shadow matrices injected from the CPU run | 48.534 | +2.946 |
| CPU with SVF and shadow matrices injected from the GPU run | 46.334 | +0.747 |

**The whole difference comes from the shadowing kernel:** about 0.7 K through the SVF and shadow matrices and about
2.9 K through the hourly shadows. The anisotropic-sky and GVF kernels agree between modes.

| input variant (both modes run) | bilbao_w2 GPU-CPU | kronhuset GPU-CPU | conclusion |
|---|---|---|---|
| base | +3.629 | +0.568 | |
| DEM flattened to its mean, nDSM kept | +3.656 | +0.552 | **not terrain relief** (athens has a 56 m DEM range and no difference) |
| float64 inputs | +3.629 | - | not precision |
| land cover removed | - | +0.602 | not land cover |
| isotropic sky | +3.110 | - | not the anisotropic model |
| `tile_size=256` (4 tiles) | +3.629, bit-identical to the untiled run in both modes | - | **not tiling**: untiled runs log `max_tile_side=7215 px` (no tiling) and the GPU budget is 40 GiB |
| **canopy < 4 m removed** | **+0.009** | **+0.002** | **cause = the 1-4 m canopy** |
| canopy < 1.3 m removed, trunk raised to ≥ 1.2 m (no NaN trunk anywhere) | **+0.001** | - | **cause = NaN trunk** |
| trunk raised to ≥ 1.0 m | +1.565 | - | float32 (DEM+1.0)-DEM < 1.0 on 2.5 % of pixels, which become NaN again |
| canopy < 1.3 m removed only | +2.200 | - | 1.3-4 m canopy still has NaN trunks |
| **athens with trunk ratio 0.10** (NaN trunks for trees < 10 m) | athens **+1.205** (was 0.000) | | the bug reproduces on the "clean" site |

**Mechanism.** In array mode, `SurfaceData.preprocess()` step 4 converts TDSM from relative to absolute heights. Any
pixel with `tdsm_abs - base < max(0.1, min_object_height=1.0)` is set to NaN, which the docstrings describe as
"absent". With trunk ratio 0.25, every crown below 4 m therefore gets a NaN trunk while its CDSM stays valid.

* The GPU kernel skips these pixels entirely. Presumably a comparison against the NaN trunk evaluates false in the
  shader; we could not confirm this because the Rust/WGSL source is not shipped.
* The CPU kernel treats them as vegetation reaching down to the ground (UMEP "bush" semantics).

With no NaN trunks the modes agree to within 0.001-0.009 K on area means. A residual remains: 0.003-0.03 % of pixels
still differ, at isolated crown-edge pixels of tall trees. The synthetic 12 m tree shows the same thing as ±5-10
shadow pixels. This residual is negligible for area means and was not investigated further.

### 3. Independent expectations

**Synthetic flat site** (`synthetic.py`): 200x200 m, ground at 5 m a.s.l., Gothenburg weather of 1997-06-06. Each
SOLWEIG shadow mask (shadow < 0.5) was scored by IoU against an analytic ray test. A ground point counts as shaded if
its ray towards the sun crosses the object footprint at a height between the trunk and the top; the trunk is 0 for a
building or a bush. Hours with sun altitude > 10° are included (`synthetic_compare.txt`):

| object | GPU | CPU |
|---|---|---|
| building 10 m | IoU 0.86-0.99, identical to CPU | 0.86-0.99 |
| tree 8 m / trunk 2 m | 0.73-0.97, identical to CPU | same |
| tree 12 m / trunk 3 m | 0.83-0.99 | 0.82-0.99 (5-10 px apart) |
| crown 3 m, trunk forced to 1 m | 0.83-0.96, identical to CPU | same |
| **bush 3 m (TDSM 0.75 → NaN)** | **0 shadow pixels at every hour** | **IoU 0.87-0.98 vs bush geometry** (06 h: 114 px, 111 expected) |
| **bush 2 m (TDSM 0.5 → NaN)** | **0 px** | 0.69-0.96 |

**Energy-balance check** (`plausibility.py`, hour of maximum sun altitude). Tmrt is in °C; "shadow" is the mean
shadow value (1 = sunlit).

| site, class | Tmrt GPU | Tmrt CPU | shadow GPU | shadow CPU |
|---|---|---|---|---|
| bilbao_w2, open ground in sun | 60.4 | 59.5 | 1.00 | 1.00 |
| bilbao_w2, building shade | 34.5 | 33.7 | 0.00 | 0.00 |
| bilbao_w2, **under 1-4 m canopy** | **53.8** | **31.2** | 0.81 | 0.03 |
| bilbao_w2, under canopy ≥ 4 m | 36.3 | 34.8 | 0.13 | 0.11 |
| kronhuset, open sun / building shade | 56.6 / 27.3 | 56.5 / 27.3 | | |
| kronhuset, **under 1-4 m canopy** | **40.2** | **23.7** | 0.53 | 0.03 |
| bilbao_w1, **under 1-4 m canopy** | **56.7** | **32.1** | 0.89 | 0.03 |

Sunlit Tmrt of about 55-60 °C and shaded Tmrt of about 25-35 °C on a clear summer day match the SOLWEIG literature
(Lindberg et al. 2008, Lindberg & Grimmond 2011). In CPU mode, ground under low vegetation (transmissivity 0.03) sits
at building-shade level. In GPU mode it sits near open-sun level.

**Verdict:** CPU mode is right, and GPU mode is wrong wherever a crown has a NaN trunk. Confidence is high, because:
* the cause was switched on and off in both directions;
* CPU matches the analytic bush geometry;
* CPU matches the documented meaning of NaN as "absent";
* building shadows are identical in both modes.

### 4. Upstream
* PyPI: 0.1.0b103 (2026-11-11) is the latest release, so no newer version exists; nothing was installed.
* GitHub issues (UMEP-dev/solweig): nothing about GPU/CPU parity or NaN TDSM. The nearest closed issues are #2 "GPU
  option for shadows" and #15 (anisotropic sky without vegetation).
* No changelog file was found (CHANGELOG.md returns 404).

The bug appears unreported. `synthetic.py` is a minimal reproduction: a 3 m CDSM disc with TDSM 0.75 m casts no
shadow in GPU mode.

A workaround that failed: passing an absolute TDSM equal to the DEM under low crowns (`--bush-abs-tdsm`) changes both
modes. bilbao_w2 CPU drops to 34.7 °C because `fill_nan` sets the TDSM of non-vegetation pixels to the DEM, and the
CPU kernel then over-shades. Do not use it.

## Recommendations
1. **Paper headline numbers: CPU mode** (`SOLWEIG_NO_GPU=1`), with the base and every design recomputed in the same
   mode.
2. **Training.** GPU rewards come from a world without 1-4 m vegetation. Base Tmrt is +0.6 to +3.6 K too high on our
   training sites, and shading areas that are already shaded in reality earns false credit. Options, best first:
   - (a) Use CPU-mode physics rewards. Each evaluation takes about 8 s; use many workers with
     `RAYON_NUM_THREADS` of 2-4.
   - (b) Explore in GPU mode, then re-rank and report in CPU mode.
   - (c) Change the vegetation input so that no crown has a NaN trunk, for example TDSM = max(0.25 CDSM, 1.2 m) with
     canopy below 1.3 m removed. The modes then agree (+0.001 K), but this is a different vegetation model: low crowns
     get an open trunk zone of 1.2 m. It would have to be used and stated for the paper too.
3. **Results already produced in GPU mode.**
   - All `multisite/cache/base_*.npz` files are GPU mode. Their base Tmrt and base shadow rasters treat 1-4 m
     vegetation as sunlit ground, which biases the TreePlanter surrogate objective and the greedy.
   - Cooling from `check()`, policy rewards and search results is biased on sites with low canopy: Bilbao tiles,
     Kronhuset and Järntorget (15 % of its canopy is under 4 m). The generated LiDAR sites (Amsterdam, Marseille) are
     probably affected too, but were not measured. Athens is unaffected because all its trees are at least 6 m tall.
   - Comparisons between methods share the same bias, so the ranking may hold. Absolute cooling values and the ratios
     to greedy are not CPU-equivalent (up to 10 % on Bilbao). Re-evaluate them in CPU mode before quoting.
4. Report the bug upstream with `synthetic.py` as the reproduction.

## Files
* `run_case.py`, `runjob.sh`, `jobs*.txt`, `batch1.sh` - the runs (write `logs/` and `runs/<site>/<tag>.{npz,json}`).
* `analyze_base.py`, `spatial.py`, `summary_tags.py`, `plausibility.py` - analysis.
* `synthetic.py`, `synthetic_compare.txt` - analytic shadow test (writes `runs/synthetic/`).
