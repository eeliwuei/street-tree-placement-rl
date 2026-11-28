# RESULTS: a LiDAR-trained correction of the global canopy layer (canopy_fix)

Summary: the global site generator originally used the Meta/WRI 1 m canopy height map v2 directly, and validation
showed it is the weakest layer. A correction model (ensemble of a U-Net and per-pixel gradient boosted trees; inputs
only globally available data: Meta CHM v1/v2, Sentinel-2, WorldCover, Overture buildings) was trained on 23 cities with
open airborne LiDAR (4 Koppen main classes). On 5 whole held-out test cities: canopy recall 0.41 → 0.71, IoU
0.31 → 0.40 (0.30 → 0.43 without Amsterdam, whose truth is leaf-off), 2–4 m low vegetation "found with height < 4 m"
0.06 → 0.32, height MAE 4.3 → 3.8 m. Physics transfer test (12 sites, pure CPU corrected mode): mean keep 0.83 → 0.85,
median 0.94 → 0.95, Spearman 0.53 → 0.61 (worst 0.13 → 0.37), trees of the global design on LiDAR non-ground
13.7 % → 8.7 %, Phoenix t0900_0300 0.36 → 0.73. Not solved: Phoenix t0000_0600 (0.54 → 0.37), small structures such as
carports (no global data recovers them, section 5), crown-top heights of tall trees (low against GEDI). The 460 sites
were regenerated with the corrected canopy as g2_ (new registry); the original g_ set is unchanged.

All numbers below were computed from the files in `globalgen/canopy_fix/`; copies of the tables are in `results/`. Physics runs are SOLWEIG 0.1.0b103 in pure CPU mode (`SOLWEIG_NO_GPU=1`).

## 1. Ground truth: 23 LiDAR cities (+ 1 replaced, 2 excluded by a quality rule)

2 km x 2 km windows (Minneapolis 1.2 km: 69 points/m²) around dense mixed districts; test cities keep the exact citygen
windows of VALIDATION.md. Truth rule = the citygen rule: canopy = LiDAR nDSM >= 2 m with LiDAR vegetation evidence
(USGS 3DEP point clouds: vegetation classes 3/4/5 if present, else multi-return share, else ground-return share, plus a
LiDAR-only roughness test: 5x5 plane-fit residual >= 0.4 m, added because dense tropical crowns return single echoes:
in San Juan 9 % of the window was "solid structure" with 67 % of it NDVI > 0.5; after the fix 0.6 %), outside
buildings (Overture footprints + LiDAR building class + LiDAR-only structures + 1 m edge ring), patches >= 4 cells.
Raster LiDAR (IGN LiDAR HD 0.5 m, LINZ 1 m): nDSM >= 2 m outside footprints. For point-cloud cities, 1-2 m wide linear
"vegetation" (wires, catenaries; visible as lines along streets) is removed (3x3 opening, 1-cell re-dilation; 5-27 %
of canopy cells in usable cities). Rule fixed after inspecting the truth maps and before the model comparison: a city
whose canopy is > 50 % such lines is excluded (Washington DC 2014-04, 96 %; El Paso 2014-12, 72 %: leaf-off and
low-density flights). Miami had no 3DEP EPT coverage downtown and was replaced by West Palm Beach.

| split | cities (Köppen; LiDAR date) |
|---|---|
| train (14) | West Palm Beach (Af; 2019-01), Las Vegas (BWh; 2016-05), Tucson (BSh; 2021-10), Denver (BSk; 2020-05), Los Angeles (Csa; 2015-12..2016-02), Seattle (Csb; 2021-04), Portland (Csb; 2019-05..08), Atlanta (Cfa; 2019-04), Houston (Cfa; 2018-03), New Orleans (Cfa; 2021-11), Lyon (Cfa; IGN LiDAR HD), Auckland (Cfb; LINZ 2024-04..06), Chicago (Dfa; 2017-04..05), Minneapolis (Dfa; 2022-05) |
| val (3): threshold, checkpoint, model choice | San Juan (Am; 2016-03), Albuquerque (BSk; 2018-03), Toulouse (Cfa; IGN LiDAR HD) |
| test (5): never used for training or any choice | Honolulu (As; 2023-01..03), Boston (Dfa; 2021-03..04), Amsterdam (Cfb; AHN), Marseille (Csa; IGN), Phoenix (BWh; 3DEP) |
| excluded | Washington DC, El Paso (rule above) |

4 Köppen main classes in training (A, B, C, D) and in the test set. Per-city truth statistics (dates, point density,
rule, canopy share, NDVI checks): `results/qa_truth.md`. Downloads: `MANIFEST.md` (21.7 GB of logged reads, 7.2 GB stored,
sha256 of all 31 938 stored files in `download/manifest_files.csv`; no account, no login; Earthdata not used).

Truth caveat that matters for reading the test table: AHN (Amsterdam) is flown leaf-off by specification, so the
Amsterdam "truth" misses part of the summer canopy and is too low (even raw Meta, from leaf-on imagery, is +4.5 m above
it). Boston (March-April) and several training cities are also early-spring flights.

## 2. Inputs and model

Inputs (all global, open, no account), on the generator's own 1 m grid (`features.py`, 30 channels): Meta CHM v2 and v1,
v2 3x3/5x5 context, generator building mask / height / distance to building, water, ESA WorldCover 2021 (8 classes),
Sentinel-2 L2A summer median composite (10 bands + NDVI/NDWI/NDBI; Element84 Earth Search, SCL cloud mask, up to 10
scenes; year = LiDAR year for truth cities, 2023 for the 46 global cities). Note: Earth Search items flagged
`boa_offset_applied=true` must not get the advertised -0.1 offset (found and fixed; first composites were discarded).

Methods (same splits; all outputs go through the generator's own post-processing: 1 m building ring, water, <= 30 m,
patches >= 4 cells):
* `raw` = the current generator (Meta v2 >= 2 m).
* `lin` = Meta v2 with threshold chosen on val + linear height rescale fitted on train LiDAR (h' = 0.62 h + 5.8 m).
* `lin_ndvi` = `lin` + NDVI rule (NDVI >= n0 on WorldCover tree/shrub/grass cells Meta misses; n0 and height from train/val).
* `xgb` = per-pixel XGBoost (presence + height; all channels + 3/11/31 m context), 6.4 M training pixels.
* `unet` = U-Net, ImageNet ResNet-34 encoder (torchvision weights), scSE decoder, 4 heads (presence, log height, low
  vegetation < 4 m, LiDAR-only structure), weighted BCE + Dice, EMA weights, 4x rotation TTA (`train_unet.py`).
* `ens` = mean of U-Net and XGBoost presence probabilities, heights from the U-Net (low-vegetation head).

Selection used val cities only: checkpoint and model by (val canopy IoU + 0.25 x val low-vegetation recall), threshold by
val IoU. Candidates: U-Net v2 (trained before the wire cleaning, 16 train cities), U-Net v3 (+ radiometric/height
augmentation), U-Net c (cleaned truth, 14 cities, augmentation) and their ensembles with XGBoost. On the cleaned val
truth: `ens_v2_xgb` 0.493 + 0.25 x 0.388 = 0.590, `ens_c` 0.495 + 0.25 x 0.305 = 0.571, `unet_c` 0.496 + 0.25 x 0.297.
**Deployed model: `ens_v2_xgb`** (U-Net v2 + XGBoost). Note: both members were trained before the wire cleaning,
on the 14 train cities plus Washington and El Paso with uncleaned truth; all scores in this file are against the
cleaned truth. (The height augmentation of v3/c made heights worse: test
height MAE 4.28 m vs 3.78 m.)

## 3. Held-out cities: before / after (cleaned truth; `results/tables_all.md`)

Pooled pixels per city. `low found<4` = share of LiDAR 2-4 m canopy cells predicted as canopy AND < 4 m (VALIDATION's
"found and < 4 m"); `low any` = predicted as canopy at any height.

| test city | method | IoU | recall | precision | h bias / MAE (m) | tall (>= 4 m) h bias | low any | low found<4 | canopy frac pred / true |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| Honolulu (As) | raw | 0.270 | 0.334 | 0.588 | -1.98 / 3.76 | -2.43 | 0.17 | 0.06 | 0.12 / 0.22 |
| | **corrected** | **0.407** | **0.622** | 0.540 | -1.38 / 3.13 | -1.91 | 0.49 | 0.39 | 0.25 / 0.22 |
| Boston (Dfa) | raw | 0.271 | 0.341 | 0.567 | -3.67 / 5.17 | -3.90 | 0.12 | 0.03 | 0.09 / 0.15 |
| | **corrected** | **0.432** | **0.864** | 0.463 | -0.75 / 3.47 | -0.98 | 0.53 | 0.30 | 0.28 / 0.15 |
| Marseille (Csa) | raw | 0.378 | 0.412 | 0.820 | -3.18 / 3.97 | -3.63 | 0.15 | 0.07 | 0.07 / 0.14 |
| | **corrected** | **0.522** | **0.652** | 0.723 | -2.04 / 3.29 | -2.69 | 0.40 | 0.33 | 0.12 / 0.14 |
| Phoenix (BWh) | raw | 0.273 | 0.345 | 0.570 | -2.67 / 3.31 | -2.97 | 0.13 | 0.06 | 0.07 / 0.12 |
| | **corrected** | **0.374** | **0.595** | 0.502 | -2.74 / 3.37 | -3.16 | 0.33 | 0.30 | 0.14 / 0.12 |
| Amsterdam (Cfb, leaf-off truth) | raw | 0.339 | 0.617 | 0.430 | +4.47 / 5.38 | +3.90 | 0.58 | 0.10 | 0.13 / 0.09 |
| | corrected | 0.273 | 0.818 | 0.291 | +5.08 / 5.68 | +4.47 | 0.88 | 0.30 | 0.25 / 0.09 |

| mean over test cities | IoU | recall | precision | h bias / MAE (m) | low any | low found<4 |
|---|---:|---:|---:|---|---:|---:|
| raw Meta v2 (5 cities) | 0.306 | 0.410 | 0.595 | -1.40 / 4.32 | 0.23 | 0.064 |
| lin (Meta + linear height) | 0.334 | 0.479 | 0.558 | +1.02 / 3.81 | 0.30 | 0.000 |
| lin_ndvi (+ NDVI rule) | 0.353 | 0.539 | 0.532 | +0.92 / 3.84 | 0.33 | 0.000 |
| xgb | 0.395 | 0.598 | 0.556 | +0.88 / 3.71 | 0.39 | 0.001 |
| unet_v2 | 0.386 | 0.709 | 0.491 | -0.39 / 3.78 | 0.53 | 0.329 |
| **corrected = ens_v2_xgb (5 cities)** | **0.402** | **0.710** | 0.504 | **-0.37 / 3.79** | **0.52** | **0.322** |
| raw, 4 cities without Amsterdam | 0.298 | 0.358 | 0.636 | -2.88 / 4.05 | 0.15 | 0.055 |
| **corrected, 4 cities without Amsterdam** | **0.434** | **0.683** | 0.557 | **-1.73 / 3.31** | **0.44** | **0.328** |

Validation cities (for completeness, they were used for selection): IoU 0.452 → 0.493, low found<4 0.10 → 0.39.
VALIDATION.md convention (30 citygen test sites, per-site mean; `make_val_sites.py`, same `compare_tile` code):
canopy IoU 0.313 → 0.377, recall 0.435 → 0.666, precision 0.589 → 0.499, low found<4 0.074 → 0.304, low any
0.283 → 0.528, tall-canopy bias -1.07 → -0.53 m; plantable-area IoU 0.573 → 0.538 (more canopy, Amsterdam
over-prediction); building IoU unchanged 0.831.

Reading: the learned models beat all simple baselines on every test city except leaf-off Amsterdam; the linear/NDVI
baselines fix part of the height bias but cannot produce low vegetation at all. Precision drops (the model predicts
more canopy than LiDAR in Boston and Amsterdam: both early-spring/leaf-off truths). XGBoost alone matches the IoU but
finds no low vegetation; the U-Net's low-vegetation head is what lifts the 2-4 m class.

### Independent check against GEDI (`gedi_check.py`, footprints of the satellite study, 25 m discs, `results/gedi_check_ens_v2_xgb.md`)

Milan and Madrid have no LiDAR anywhere in training/selection; Marseille is a test city.

| city | map | RH98 1-4 m: share with map P98 >= 1 m | RH98 1-4 m: bias / r | all: P98 - RH98 bias / RMSE / r | RH98 > 4 m: bias |
|---|---|---:|---|---|---:|
| Marseille (n = 229) | generator (Meta) | 0.22 | -1.03 / 0.21 | -4.00 / 6.73 / 0.57 | -4.33 |
| | corrected | **0.39** | -0.64 / 0.39 | -4.66 / 6.55 / 0.58 | -5.11 |
| Milan (n = 76) | generator (Meta) | 0.13 | -1.66 / 0.00 | -2.13 / 5.54 / 0.80 | -2.33 |
| | corrected | **0.26** | -0.59 / 0.29 | -3.03 / 5.50 / 0.82 | -4.09 |
| Madrid (n = 266) | generator (Meta) | 0.23 | -1.09 / -0.25 | -2.04 / 5.44 / 0.73 | -2.12 |
| | corrected | **0.27** | -1.52 / -0.42 | -4.12 / 6.14 / 0.76 | -4.35 |

Low-vegetation detection roughly doubles in Marseille and Milan and the correlation with GEDI improves, but the
**crown-top height (P98 in a 25 m disc) of tall trees is 1-2 m lower than Meta's** against GEDI, while against LiDAR
the tall-canopy bias improves (test cities -1.8 → -0.9 m, Marseille -3.6 → -2.7 m). The U-Net predicts a smooth
log-median height, which lowers crown peaks. Tried: using max(U-Net, XGBoost / Meta) for tall pixels (val/test tall
bias -2.37 → -1.65 / -0.85 → -0.45 m but MAE unchanged or worse), so not adopted. Remaining weakness (section 6).

(My Meta numbers here differ from satellite/RESULTS.md table G2 (-6.9 / -5.3 / -6.6 m): that table used a different
Meta product/resampling; the comparison above uses the generator's own Meta v2 layer on the same footprints.)

## 4. Physics transfer test (VALIDATION.md section 3 protocol, 12 sites, 10 small trees, 21 designs per site)

`phys_transfer.py` = globalgen `validate_physics.run()` with only the global-version site folder, output and base cache
redirected (`canopy_fix/cache_fix`, the shared caches untouched). The `best` row is a re-run of the original pipeline in
pure CPU mode; it reproduces VALIDATION.md exactly (regret per site 0.340, 0.029, ..., mean 0.174, rho 0.53).
keep = cool_A on LiDAR of the design optimised on the global version / cool_A on LiDAR of the design optimised on LiDAR.

| site | keep raw → corrected | Spearman raw → corrected | greedy trees on LiDAR non-ground (of 10) | base Tmrt G − L (K) |
|---|---|---|---|---|
| amsterdam_t0000_0000 | 0.660 → 0.675 | 0.41 → 0.50 | 3 → 1 | -2.96 → -10.12 |
| amsterdam_t0300_0300 | 0.971 → 0.957 | 0.72 → 0.91 | 0 → 0 | -1.44 → -6.99 |
| amsterdam_t0300_0900 | 0.973 → 0.951 | 0.81 → 0.86 | 0 → 0 | -0.45 → -5.53 |
| amsterdam_t0600_0600 | 0.940 → 0.951 | 0.78 → 0.70 | 0 → 0 | -3.05 → -11.00 |
| marseille_t0000_0000 | 0.952 → 0.952 | 0.82 → 0.69 | 0 → 0 | +4.75 → +2.36 |
| marseille_t0300_0000 | 0.837 → 0.728 | 0.49 → 0.60 | 0 → 1 | +5.16 → +1.76 |
| marseille_t0900_0300 | 0.677 → 0.774 | 0.56 → 0.42 | 2 → 1 | +6.16 → +0.93 |
| marseille_t1200_0000 | 1.064 → 1.099 | 0.50 → 0.67 | 0 → 0 | +4.93 → +2.57 |
| phoenix_t0000_0600 | 0.538 → **0.365** | 0.24 → 0.39 | 3 → 6 | +3.52 → +1.80 |
| phoenix_t0600_0300 | 1.002 → 1.089 | 0.13 → 0.69 | 0 → 0 | +4.60 → +1.34 |
| phoenix_t0600_0600 | 0.934 → 0.943 | 0.38 → 0.56 | 0 → 0 | +2.86 → -1.71 |
| phoenix_t0900_0300 | 0.364 → **0.728** | 0.48 → 0.37 | 6 → 2 | +4.42 → +0.75 |

| | keep mean | keep median | keep min | sites < 0.8 | Spearman mean / min | trees on LiDAR non-ground (all 21 designs) | base Tmrt bias Marseille + Phoenix (K) |
|---|---:|---:|---:|---:|---|---:|---:|
| raw Meta (g_ pipeline) | 0.826 | 0.937 | 0.364 | 4 | 0.53 / 0.13 | 13.7 % | +4.6 |
| **corrected** | **0.851** | **0.947** | 0.365 | 5 | **0.61 / 0.37** | **8.7 %** | **+1.2** |

`results/physics_best_ens2.md`. The main gains: score ranking (Spearman, worst site 0.13 → 0.37), fewer designs that
put trees on real canopy/roofs, and the hot bias of the global versions in Marseille and Phoenix (missing canopy) shrinks
from +4.6 K to +1.2 K. In Amsterdam the global version is now 5-11 K cooler than the LiDAR version because the model
predicts summer canopy that the leaf-off AHN truth lacks (the LiDAR site, not the global one, is the questionable side
there; design keep is unchanged). Mean keep moved 0.826 → 0.851, i.e. less than the raster gains suggest.

**Phoenix.** t0900_0300 (worst site before) is fixed: 6 of the 10 greedy trees stood on LiDAR canopy (street trees Meta
misses), now 2; keep 0.36 → 0.73. t0000_0600 got worse (0.54 → 0.37): the corrected map adds canopy elsewhere, the
greedy moves to open cells that are still LiDAR canopy (5 of 10 trees on canopy, 1 on a structure). So the remaining
Phoenix failure is still missed canopy, not structures.

## 5. Carports / small structures (`struct_check.py`, Phoenix, 10 LiDAR sites)

LiDAR-only structures (LiDAR building, not within 1 m of an Overture footprint, >= 10 cells) = 22 085 cells = 7.1 % of
LiDAR building cells. Recall of these cells by candidate global sources (outside Overture footprints):

| source | candidate cells | recall | precision (LiDAR building) |
|---|---:|---:|---:|
| GlobalBuildingAtlas polygons (all) | 1 853 | 0.036 | 0.52 |
| GBA polygons by the generator's gap-fill rule | 1 339 | 0.025 | 0.43 |
| Microsoft Global ML footprints, raw (not via Overture), area >= 0 / 5 / 10 / 20 m² | 22 272 | 0.259 | 0.57 |
| same, area >= 30 m² | 22 208 | 0.259 | 0.58 |
| Google 2.5D Temporal | n/a (no US coverage) | – | – |
| model structure head, p >= 0.3 / 0.5 | 2 504 / 549 | 0.031 / 0.014 | 0.32 / 0.56 |

A lower area threshold changes nothing (Microsoft polygons are all > 30 m²); raw Microsoft footprints recover only a
quarter of the structures at 57 % precision, the learned structure head almost none. Not added to the generator
(`cc_struct` option exists, default off). As shown in section 4, structures are not what drives the remaining Phoenix
failure.

## 6. Regenerated global sites

* Generator: `make_global_sites.py --canopy corrected --canopy-run <run> --prefix g2` (defaults unchanged: the g_ set is
  reproducible). `regen_v2.py --run ens_v2_xgb` rebuilt all 46 cities with the original windows, seeds, held-out flags
  and excluded tiles: **460 sites `multisite/sites/g2_*`, registry `multisite/generated_sites_global_v2.json`**
  (304 train / 156 test, identical tile set and roles as g_ in all 46 cities), quick-looks `globalgen/figs_g2/`,
  city documents `globalgen/cities_g2/`. Only CDSM differs from g_ (DSM/DEM/water identical). Mean canopy share of the
  sites rises from g_ to g2_ in most cities (e.g. Buenos Aires 0.047 → 0.168, São Paulo 0.099 → 0.179, Sydney 0.17 → 0.29;
  per city in `logs/regen_g2.status.json`).
* Physics check of the g2 sites (`verify_v2.py` = verify_global with the v2 registry, pure CPU mode):
  **all 460 build, greedy places 10 trees, cool_A > 0 everywhere (0.045-0.171 K, median 0.077; g_: 0.044-0.178,
  median 0.079); 0 failures, 0 errors** (`results/verify_results_g2.json`, `results/verify_g_vs_g2.md`):

  | Köppen | n | existing canopy share g → g2 | greedy cool_A median g → g2 (K) | base Tmrt mean g → g2 (°C) | candidate cells median g → g2 |
  |---|---:|---|---|---|---|
  | A | 150 | 0.155 → 0.228 | 0.0770 → 0.0760 | 46.1 → 42.7 | 23 991 → 19 564 |
  | B | 130 | 0.101 → 0.126 | 0.0733 → 0.0730 | 51.2 → 49.9 | 25 621 → 24 642 |
  | C | 130 | 0.116 → 0.201 | 0.0867 → 0.0821 | 41.0 → 37.2 | 25 202 → 18 652 |
  | D | 50 | 0.192 → 0.307 | 0.0783 → 0.0782 | 42.0 → 36.4 | 24 276 → 17 896 |
  | all | 460 | 0.133 → 0.200 | 0.0787 → 0.0774 | 45.6 → 42.5 | 24 884 → 20 426 |

  The reward scale for a policy is essentially unchanged (cool_A ratio g2/g median 0.994); the sites are 3 K cooler at
  baseline and have 18 % fewer plantable candidate cells, consistent with the validation finding that the g_ sites were
  2-6 K too hot in Marseille/Phoenix because canopy was missing.
* Registry `multisite/generated_sites_global_v2.json` (same schema as the g_ registry).

## 7. Status of running jobs / how to check

Run logs are written to `canopy_fix/logs/`. The ens_c physics comparison was completed in Part 2 (section 11). The
policy training uses the g3_ registry with the registry loading and noplant support of section 14 and a fix-mode export.

## 8. Remaining weaknesses (with what was tried)

* **Tall crown-top heights** are lower than Meta at GEDI footprints (-1 to -2 m more negative), though closer to LiDAR at
  the pixel level. Tried max-combinations with XGBoost/Meta heights (no MAE gain); height augmentation (v3/c) made height
  MAE worse (4.28 vs 3.78 m). Next step would be a quantile/peak-aware height loss.
* **Over-prediction where the truth is leaf-off** (Amsterdam, Boston): cannot be separated from truth error with the
  available LiDAR; a leaf-on truth city in Cfb/Dfb would settle it (AHN is always leaf-off).
* **Phoenix t0000_0600** keep 0.37: canopy still missed there.
* **Small structures**: no global source recovers them (best 26 % recall, raw Microsoft footprints).
* Truth quality varies (leaf-off spring flights, 3-4 points/m² in Albuquerque/Atlanta); US-heavy training set (14 train
  cities: 12 US, Lyon, Auckland). No Global South LiDAR without login was found.
* Mean physics keep improved only 0.826 → 0.851 (median 0.937 → 0.947); 5 of 12 sites still keep < 0.8.

## Files

`cf_common.py` (cities, splits), `fetch_inputs.py`, `s2.py`, `truth.py`, `qa_truth.py`, `features.py`, `make_dataset.py`,
`train_unet.py`, `baselines.py`, `predict.py`, `predict_xgb.py`, `ensemble.py`, `combine_global.py`, `evaluate.py`,
`evalcore.py`, `make_val_sites.py`, `phys_transfer.py`, `run_phys.sh`, `summarize_phys.py`, `gedi_check.py`,
`struct_check.py`, `regen_v2.py`, `verify_v2.py`, `run_verify_v2.sh`, `fig_compare.py`, `make_manifest.py`;
`results/` (all tables, `fig_compare_ens_v2_xgb.png`), `MANIFEST.md`. Large data (inputs, truth, models,
predictions) are not in the code release: `canopy_fix/{download,work,data,runs}`. Deployed model files: `runs/unet_v2/best.pt`,
`runs_v1/xgb/{clf,reg}.json`, `runs/ens_v2_xgb/params.json` (threshold 0.30); global predictions
`work/global/<key>/canopy_ens_v2_xgb.npz`.

---

# Part 2 (follow-up): the plantable mask, the cleaned-truth model, height calibration, leaf-off check, Hong Kong

All numbers below were computed with SOLWEIG in pure CPU mode. New scripts: `occupied.py`,
`valgreedy.py`, `phys_masked.py`, `run_phys_masked.sh`, `ms_footprints.py`, `height_calib.py`, `inventory_check.py`,
`hk_truth.py`, `eval_extra.py`.

## 9. Decoupling canopy and plantable area: a recall-oriented "possibly occupied" mask

The canopy raster given to SOLWEIG is unchanged (deployed `ens_v2_xgb`). Planting is additionally forbidden where
the cell may already be canopy or a small structure (`occupied.py`): max(U-Net, XGBoost) probability >= t_p (the IoU
threshold is 0.30), Meta v1/v2 >= t_m, Sentinel-2 NDVI of the 10 m pixel >= t_n, the U-Net structure output >= t_s, and
raw footprints of any size as exclusion only (Microsoft Global ML footprints downloaded for all 54 windows, 74 files,
4.5 GB; GlobalBuildingAtlas polygons; Google 2.5D presence >= 0.5 where covered), dilated by r cells. 960 combinations.
The <4 m head is already part of the U-Net probability; it was not added separately.

**Step 1, pixel trade-off on the 3 validation cities** (`results/occupied_curve.csv`): kept = share of LiDAR-plantable
cells still plantable; occ = share of the remaining plantable cells that are LiDAR canopy/building/structure. Without a
mask: kept 0.851, occ 0.064. The Pareto front is steep: occ 0.049 at kept 0.75, 0.030 at kept 0.50, 0.015 at kept 0.13.

**Step 2, tree-level choice on the validation cities** (`valgreedy.py`, `results/valgreedy.md`): 18 global-version
sites (6 per validation city, generator tile rule, rng 42), greedy 10 small trees per site for 16 points of the
front; share of trees whose trunk cell is LiDAR canopy/structure (180 trees per row, so steps of 0.6 %):

| mask (val) | params | pixel kept | trees on LiDAR canopy/structures | candidate cells (median) |
|---|---|---:|---:|---:|
| none | – | 0.851 | 7.8 % | 23 078 |
| 2 | NDVI10 >= 0.55, structure >= 0.2, footprints | 0.747 | 5.0 % | 20 971 |
| 6 | p >= 0.2, structure >= 0.2, footprints | 0.551 | 3.9 % | 16 746 |
| **8** | **p >= 0.15, footprints** | **0.428** | **1.7 %** | 13 913 |
| 9 | p >= 0.15, Meta >= 0.5, NDVI10 >= 0.45, footprints | 0.402 | 1.1 % | 13 135 |
| 14 | p >= 0.10, footprints, r = 2 | 0.130 | 0.0 % | 3 907 |

Operating point (target <= 3 % trees on occupied, maximum kept): **mask 8** (p >= 0.15 or any footprint, no dilation;
dilation only cost area at this tree count). Mask 2 was kept as a milder alternative. Pixel numbers on the 5 test
cities for mask 8: kept / occ, before → after: Honolulu 0.76 / 0.228 → 0.28 / 0.109, Boston 0.70 / 0.062 → 0.21 / 0.025,
Amsterdam 0.50 / 0.014 → 0.13 / 0.004, Marseille 0.90 / 0.076 → 0.50 / 0.021, Phoenix 0.86 / 0.087 → 0.50 / 0.039.
The mask is aggressive: it removes half or more of the truly plantable area, but the cost in cooling is small (below).

## 10. Physics transfer with the mask (12 sites, protocol of section 4; `phys_masked.py`, `results/physics_best_ens2_mask2_mask8_mask8f.md`)

How the mask enters the problem: through SiteProblem's planting area, which in TreePlanter (`include_outside=True`)
only restricts trunk positions; the objective still counts shade on all ground (checked: an explicit trunk-only
implementation, `noplant_patch.py`, gives bit-identical candidates and greedy designs on all 18 x 16 validation runs).
Added design: greedy on the LiDAR site restricted to the mask ("mask cost" = its LiDAR cooling / unrestricted LiDAR
greedy). keep is always relative to the unrestricted LiDAR greedy.

TreePlanter's greedy stops early when the window around the last tree has no candidate left, even if candidates
remain elsewhere ("Not enough space for all trees!"). With fragmented masks this happened in 2 test sites (6 and 7 trees).
`mask8f` = the same mask with a greedy that, in that case, re-scores all remaining candidates and continues
(`noplant_patch.greedy_full`; identical to TreePlanter's greedy whenever the early stop does not trigger). It is the
row to read; `mask8` (original greedy) is shown for completeness.

| site | raw Meta (g_) | corrected (g2_) | corrected + mask 2 | corrected + mask 8 | **corrected + mask 8, full greedy** |
|---|---|---|---|---|---|
| amsterdam_t0000_0000 | 0.660 | 0.675 | 0.675 | 0.953 | **0.953** |
| amsterdam_t0300_0300 | 0.971 | 0.957 | 0.957 | 0.959 | 0.959 |
| amsterdam_t0300_0900 | 0.973 | 0.951 | 0.951 | 0.943 | 0.943 |
| amsterdam_t0600_0600 | 0.940 | 0.951 | 0.951 | 0.567 (6 trees) | **0.690** (8 trees: no room for more inside the mask) |
| marseille_t0000_0000 | 0.952 | 0.952 | 0.952 | 0.952 | 0.952 |
| marseille_t0300_0000 | 0.837 | 0.728 | 0.728 | 0.816 | 0.816 |
| marseille_t0900_0300 | 0.677 | 0.774 | 0.774 | 0.965 | **0.965** |
| marseille_t1200_0000 | 1.064 | 1.099 | 1.099 | 1.117 | 1.117 |
| phoenix_t0000_0600 | 0.538 | 0.365 | 0.486 | 0.563 | **0.563** |
| phoenix_t0600_0300 | 1.002 | 1.089 | 1.089 | 1.085 | 1.085 |
| phoenix_t0600_0600 | 0.934 | 0.943 | 0.943 | 0.948 | 0.948 |
| phoenix_t0900_0300 | 0.364 | 0.728 | 0.728 | 0.656 | 0.656 |

| variant | keep mean | keep median | keep min | sites < 0.8 | Spearman mean / min | greedy trees on LiDAR roofs/canopy | all 21 designs | mask cost |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| raw Meta (g_) | 0.826 | 0.937 | 0.364 | 4 | 0.53 / 0.13 | 11.7 % | 13.7 % | – |
| corrected (g2_) | 0.851 | 0.947 | 0.365 | 5 | 0.61 / 0.37 | 9.2 % | 8.7 % | – |
| corrected + mask 2 | 0.861 | 0.947 | 0.486 | 5 | 0.55 / 0.23 | 7.5 % | 7.9 % | 1.004 |
| corrected + mask 8 (TreePlanter greedy) | 0.877 | 0.950 | 0.563 | 3 | 0.60 / 0.02 | 5.0 % | 4.6 % | 0.947 |
| **corrected + mask 8, full greedy (g3_)** | **0.887** | **0.950** | **0.563** | **3** | 0.60 / 0.02 | **5.0 %** | **4.6 %** | **0.989** |

* Before → after for the whole chain (raw g_ → g3_): keep mean 0.826 → 0.887, median 0.937 → 0.950, worst site
  0.364 → 0.563, sites below 0.8: 4 → 3, greedy trees on real canopy/structures 11.7 % → 5.0 % (all designs 13.7 % → 4.6 %).
* Cost of the mask: the LiDAR optimiser restricted to the mask keeps 98.9 % of its unrestricted cooling (1.1 % lost
  because good cells are excluded). amsterdam_t0600_0600 is the exception (mask leaves room for only 8 trees).
* Phoenix: t0000_0600 0.538 → 0.365 (g2) → 0.563 (g3), still 3 of 10 greedy trees on LiDAR canopy/structure, and the
  21 designs' scores no longer rank (Spearman 0.02); t0900_0300 0.364 → 0.728 (g2) → 0.656 (g3).
* The held-out tree-level rate (5.0 %) is above the validation operating point (1.7 %), so the ≤ 2-3 % target was not
  reached on held-out sites. Spearman is not improved by the mask (0.61 → 0.60).

## 11. Cleaned-truth model vs deployed (finished) and height calibration

Physics, 12 sites (corrected canopy, no mask): `ens_c` keep mean / median / min 0.852 / 0.919 / 0.548, sites < 0.8: 4,
Spearman 0.53 / 0.14, trees on LiDAR non-ground 8.4 %, base Tmrt bias +0.11 K (MAE 6.12) vs deployed `ens_v2_xgb`
0.851 / 0.947 / 0.365, 5, 0.61 / 0.37, 8.7 %, -1.98 K (6.99). Rasters, 6 held-out cities incl. Hong Kong:

| model | IoU | recall | precision | h bias / MAE (m) | low found<4 | tall bias (m) |
|---|---:|---:|---:|---|---:|---:|
| raw Meta | 0.332 | 0.451 | 0.597 | -1.21 / 4.28 | 0.071 | -1.59 |
| deployed ens_v2_xgb | 0.413 | 0.737 | 0.504 | -0.16 / 3.79 | 0.318 | -0.62 |
| ens_c (cleaned truth, 14 cities, augmentation) | 0.425 | 0.637 | 0.581 | +1.06 / 4.26 | 0.178 | +0.64 |

Val (selection rule IoU + 0.25 x low recall): 0.590 deployed vs 0.571 ens_c. **Kept the deployed model**: same mean
keep, better median, ranking, heights and low vegetation; ens_c is better calibrated in cover (precision, Tmrt bias) and
on Hong Kong (below). Neither dominates.

Monotone height calibration (`height_calib.py`, isotonic LiDAR-vs-predicted height for pixels >= 4 m, per Köppen main
class / global / per Meta-height bin, fitted on the 14 training cities):

| model | variant | val h MAE | test h MAE | test tall bias |
|---|---|---:|---:|---:|
| deployed | none | 3.40 | **3.79** | -0.85 |
| deployed | isotonic per class / global / Meta-bin | 3.35 / 3.33 / 3.35 | 3.96 / 3.97 / 3.97 | -0.42 / -0.35 / -0.42 |
| ens_c | none | 3.55 | 4.30 | +0.43 |
| ens_c | isotonic per class / global | 3.64 / 3.60 | 4.02 / 4.01 | -0.46 / -0.37 |

Held-out MAE gets worse for the deployed model (3.79 → 3.96 m), so calibration was **not adopted** (rule: keep only if
held-out MAE improves). For ens_c it helps (4.30 → 4.01) but stays worse than the deployed model.

## 12. Leaf-off truth (Amsterdam, Boston) against independent leaf-on references (`inventory_check.py`)

Inventories: Boston BPRD street/park trees (data.boston.gov, ODC-PDDL, 55 k points, 5 961 in the LiDAR window).
Amsterdam: the municipal `bomen` API answered every query with HTTP 500 on 2026-11-17; used OpenStreetMap
`natural=tree` instead (Overpass, ODbL; 220 points in the 10 validation tiles).

| city | trees | detected within 2 m: LiDAR / raw Meta / corrected | large (dbh >= 12 in): LiDAR / raw / corrected | canopy share within 4 m of trees: LiDAR / raw / corrected | canopy share > 10 m from any listed tree: LiDAR / corrected | corrected-only canopy cells within 5 m of a tree |
|---|---:|---|---|---|---|---:|
| Boston | 5 961 | 0.75 / 0.39 / 0.77 | 0.98 / 0.64 / 0.97 | 0.47 / 0.24 / 0.59 | 0.17 / 0.36 | 17 % |
| Amsterdam | 220 | 0.86 / 0.79 / 0.94 | – | 0.43 / 0.48 / 0.70 | 0.14 / 0.41 | 6 % |

Answer: the leaf-off LiDAR does **not** miss the listed trees (it finds 75-86 %, 98 % of large Boston trees). Around
listed trees the model's crowns are 25-60 % larger than the leaf-off LiDAR crowns (plausibly the leaf-on extent).
But most of the extra canopy lies > 10 m from any listed tree (Boston 0.36 vs 0.17 LiDAR; only 17 % / 6 % of the
corrected-only cells are near a listed tree). Inventories do not cover private gardens, so this part cannot be
confirmed either way; with the evidence available, **most of the "over-prediction" should be treated as real**.
(Sentinel-2 NDVI at 10 m was not used as the reference: it cannot separate lawns from tree crowns.)

## 13. Global South / non-US-EU LiDAR (item 6)

| place | what was tried | result |
|---|---|---|
| **Hong Kong (Sha Tin)** | Zenodo record 13311916 (CC BY 4.0, no login): 5 classified point-cloud tiles, 7.2 km² survey, 1.1 GB `validation.zip` | **used**. Tiles are in local coordinates; georeferenced by FFT cross-correlation of the building class with Overture footprints (EPSG:2326), IoU 0.59-0.73 per tile, all on one 750 x 600 m lattice. 2.4 km² window, Köppen Cwa, held out |
| São Paulo (GeoSampa MDS/MDT 2017/2020, 10 pts/m²) | portal page and documentation | data are free, but downloads only through the interactive portal, which sits behind F5 bot protection; not bypassed |
| Recife (PE3D) | http/https to pe3d.pe.gov.br | connection timeout (no response) |
| Hong Kong LandsD / CSDI | data.gov.hk, CSDI search | only a 5 m DTM and mesh 3D models; no open DSM tiles found |
| Cape Town | open-data portal, ArcGIS services | 5 m bare-earth DEM and LiDAR-derived building heights only; no DSM/canopy |
| Australia ELVIS | site reachable | ordering is through a request form; not tried (no forms/accounts) |
| Mexico INEGI, Japan GSI/PLATEAU, Singapore, Philippines, Belo Horizonte | not tried | not tried in the time available |

Hong Kong results (6th held-out city, never used for training or selection):

| method | IoU | recall | precision | h bias / MAE (m) | low found<4 | canopy pred / true |
|---|---:|---:|---:|---|---:|---|
| raw Meta | 0.461 | 0.658 | 0.606 | -0.23 / 4.09 | 0.106 | 0.18 / 0.17 |
| XGBoost (deployed member) | 0.521 | 0.693 | 0.677 | +1.99 / 3.90 | 0.001 | 0.17 / 0.17 |
| U-Net v2 (deployed member) | 0.404 | 0.905 | 0.422 | +0.73 / 3.78 | 0.362 | 0.35 / 0.17 |
| **deployed ens_v2_xgb** | 0.472 | 0.874 | 0.506 | +0.87 / 3.78 | 0.301 | 0.29 / 0.17 |
| ens_c | **0.545** | 0.773 | 0.649 | +1.98 / 4.01 | 0.175 | 0.20 / 0.17 |

Raw Meta is already decent in Hong Kong; the deployed model gains little IoU (0.461 → 0.472) because the U-Net
over-predicts canopy there (0.29 vs 0.17), the same pattern as Boston/Amsterdam. The cleaned-truth model generalises
better here. One city, so the "all validation is US/EU" gap is narrowed, not closed.

## 14. g3_: corrected canopy + recall-oriented plantable mask (460 sites)

* Built with `occupied.py apply mask8 8` (per global window `work/global/<key>/noplant_mask8.npz`) and
  `regen_v2.py --run ens_v2_xgb --prefix g3 --noplant-tag mask8`: **460 sites `multisite/sites/g3_*`, registry
  `multisite/generated_sites_global_v3.json`** (same windows, tiles, seeds, roles and held-out cities as g_/g2_; 304 train /
  156 test). DSM/DEM/CDSM/water are identical to g2_; the only addition is **`noplant.tif`** (float32, 1 = do not plant)
  and `site.json -> noplant` (tag, parameters, share, fallback history). g_ and g2_ untouched.
* Fallback: in 33 sites TreePlanter's greedy (the reward baseline of the policy training) could not place 10 trees
  with mask 8 (early stop on fragmented candidates). `g3_fallback.py` switched them to mask 2 (28 sites pass) and then to
  no mask (5 sites: ahmedabad_t0300_1200, cairo_t0300_0900, jakarta_t0900_0300, riyadh_t0000_0900, seoul_t0600_0300).
  Final: mask 8 in 427 sites, mask 2 in 28, none in 5.
* Physics check (`VERIFY_SET=v3 verify_v2.py`, CPU mode, TreePlanter greedy): **460 verified,
  0 failed, 0 errors**; greedy cool_A 0.044-0.169 K, median 0.078 (g_: 0.079, ratio g3/g median 0.998); median
  candidate cells 24 884 (g_) → 10 434 (g3_) (`results/verify_g_vs_g3.md`, `results/verify_results_g3.json`).

**Registry schema**: identical to `generated_sites_global.json` / `_v2.json` (kind, met_file, role, building, canopy,
water, city, heldout_city, koppen, met_month, label). Loading (3 lines, as for the g_ registry):

```python
for _n, _d in json.loads((HERE / "generated_sites_global_v3.json").read_text(encoding="utf-8")).items():
    SITES[_n] = dict(kind=_d["kind"], label=_d.get("label", _n), met="epw", met_file=ROOT / _d["met_file"],
                     month=int(_d.get("met_month", 7)))
```

**What differs: `noplant.tif` must be honoured, otherwise g3_ behaves exactly like g2_.** `multisite/site_problem.py`
applies it natively. The equivalent of what the checks here did (`noplant_patch.py`; identical to adding it to the
planting area because TreePlanter uses `include_outside=True`) is 3 lines in `site_problem.py`:

```python
# SiteProblem.__init__, next to the water.tif line (before super().__init__):
self.noplant_full = read_raster(data_dir / "noplant.tif")[0] > 0 if (data_dir / "noplant.tif").exists() else None
# SiteProblem._rasterize_planting_area, after the water line:
if getattr(self, "noplant_full", None) is not None: m[self.noplant_full] = 0.0
```
It only removes trunk candidates (greedy, hill-climber positions, random designs, area B); SOLWEIG inputs and area A are
unchanged. `policy/export_site.py` must then be re-run for g3_ so the exported candidate masks include it.

## 15. Summary of the follow-up (before → after)

| | raw Meta (g_) | corrected canopy (g2_) | corrected + mask (g3_) |
|---|---:|---:|---:|
| physics keep mean / median / min | 0.826 / 0.937 / 0.364 | 0.851 / 0.947 / 0.365 | **0.887 / 0.950 / 0.563** |
| sites keep < 0.8 (of 12) | 4 | 5 | **3** |
| greedy trees on LiDAR canopy/structures | 11.7 % | 9.2 % | **5.0 %** |
| Spearman mean / min | 0.53 / 0.13 | 0.61 / 0.37 | 0.60 / 0.02 |
| LiDAR-optimal cooling lost to the mask itself | – | – | 1.1 % |
| held-out canopy IoU (6 cities incl. Hong Kong) | 0.332 | 0.413 | (canopy as g2_) |

Not achieved: the 2-3 % trees-on-occupied target on held-out sites (5.0 %); Phoenix t0000_0600 still 0.56 with 3 trees
on canopy/structures; Spearman unchanged; height calibration did not help on held-out cities; the over-prediction in
leaf-off cities is mostly real; only one non-US/EU LiDAR city (Hong Kong) could be added without logins.
