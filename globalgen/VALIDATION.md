# VALIDATION: global-product sites vs LiDAR sites (Step 2)

All numbers below come from files written by the scripts in this folder (`globalgen/validation/`):
`raster_metrics.csv` (one row per site x variant),
`building_errors.csv` (per building), `physics/<variant>/<site>.json` (SOLWEIG runs), aggregated by
`summarize_validation.py` into `tables.md` / `summary.json` (full tables, all variants, all cities) and `figs/`.
This file quotes the main rows; `validation/tables.md` has everything.

## Set-up

* **Truth**: the 30 LiDAR sites of `citygen` (Amsterdam AHN 0.5 m, Marseille IGN LiDAR HD 0.5 m, Phoenix USGS 3DEP
  point cloud; 10 sites each, 300 m x 300 m, 1 m). Their footprints are OSM; building height = LiDAR DSM - DTM
  (real roof shapes); canopy = LiDAR nDSM >= 2 m outside buildings (Phoenix: plus a ground-return test and
  LiDAR-only structures such as carports counted as buildings).
* **Global version**: `make_global_sites.py` run on exactly the same window and CRS as each LiDAR city
  (`validate_rasters.py`), cut into the same 300 m tiles. Same EPW file as the LiDAR site in all physics runs, so
  only the geometry differs.
* **Variants** (`validation/variants.json`): a first-pass baseline (`default`: Meta CHM v1, CopDEM ground
  filter 60 m) and one-factor changes of it; `best` = the final pipeline (CHM v2, CopDEM Gaussian 150 m);
  `best_no_osm` = final pipeline with all OSM/Overture heights and floor counts removed (proxy for cities without
  OSM heights; in these three cities that means GBA heights, since Google 2.5D does not cover Europe/US).
* **Physics** (`validate_physics.py`, SOLWEIG 0.1.0b103 **fix mode** = CPU shadow/SVF kernels; GPU mode drops
  1-4 m canopy, see `../backend_debug/REPORT.md`): 4 sites per city drawn with `default_rng(42)`
  (Amsterdam t0000_0000, t0300_0300, t0300_0900, t0600_0600; Marseille t0000_0000, t0300_0000, t0900_0300,
  t1200_0000; Phoenix t0000_0600, t0600_0300, t0600_0600, t0900_0300), small trees, 10 trees, hours 9-16,
  SiteProblem's July day. Per site: base runs of both versions, greedy design on each version, 20 random feasible
  designs drawn on the global version, every design evaluated on both versions (44 SOLWEIG reruns per site).
* **Caveat on what this validation can show**: the three LiDAR cities are in Europe and the US, where Overture
  footprints are OSM and OSM heights are plentiful (Amsterdam 91 % of buildings, Phoenix 97 %; in Amsterdam OSM
  heights are partly imported from LiDAR-derived 3D BAG data, so the "real height" result there is optimistic).
  Google 2.5D could not be validated (no coverage). Footprint agreement is mostly OSM vs OSM-plus-LiDAR-structures.
  `best_no_osm` is the closest proxy we have for a data-poor city, and it is still an optimistic one (complete OSM
  footprints).

## 1. Raster agreement (30 sites, final pipeline `best`)

| city | building frac G / L | building IoU | building height px bias / MAE / r (m) | canopy frac G / L | canopy IoU | canopy recall / precision | canopy height bias / MAE (m), r | plantable frac G / L | plantable IoU | DEM rel. RMSE (m) | water IoU |
|---|---|---:|---|---|---:|---|---|---|---:|---:|---:|
| Amsterdam | 0.403 / 0.440 | 0.852 | +2.98 / 4.17 / 0.42 | 0.127 / 0.089 | 0.333 | 0.60 / 0.43 | +4.35 / 5.28, 0.28 | 0.132 / 0.130 | 0.560 | 0.73 | 0.93 |
| Marseille | 0.443 / 0.496 | 0.855 | +0.06 / 5.11 / 0.57 | 0.068 / 0.135 | 0.370 | 0.41 / 0.82 | -3.37 / 4.09, 0.45 | 0.228 / 0.144 | 0.554 | 1.73 | 1.00 (no water) |
| Phoenix | 0.303 / 0.346 | 0.787 | +0.62 / 7.54 / 0.64 | 0.071 / 0.117 | 0.236 | 0.30 / 0.52 | -2.64 / 3.29, 0.24 | 0.370 / 0.268 | 0.605 | 0.43 | 0.25 |
| **all** | 0.383 / 0.428 | **0.831** | +1.22 / 5.61 / 0.54 | 0.089 / 0.114 | **0.313** | 0.44 / 0.59 | -0.56 / 4.22, 0.32 | 0.243 / 0.181 | **0.573** | 0.96 | 0.65 |

(G = global, L = LiDAR; "plantable" = TreePlanter candidate rule for small trees without the shade filter: ground,
no canopy, no water, eroded 3 cells, 5 % edge buffer.) Building precision 0.96, recall 0.86: the global sites miss
~14 % of LiDAR building cells (the 1 m wall ring that citygen adds, LiDAR-only structures in Phoenix, parts not in
OSM) and add almost nothing that is not there.

### Low vegetation (canopy < 4 m in the LiDAR site; it matters in fix mode)

| city | LiDAR low-canopy frac | global canopy <4 m frac | LiDAR low canopy found (any height) | ... found AND < 4 m | height bias / MAE on found low canopy (m) | tall canopy (>= 4 m) bias / MAE (m) |
|---|---:|---:|---:|---:|---|---|
| Amsterdam | 0.031 | 0.026 | 0.571 | 0.099 | +5.66 / 5.78 | +3.68 / 5.03 |
| Marseille | 0.031 | 0.018 | 0.146 | 0.066 | +1.80 / 2.16 | -3.82 / 4.28 |
| Phoenix | 0.021 | 0.023 | 0.132 | 0.058 | +1.41 / 1.77 | -3.07 / 3.48 |
| all | 0.028 | 0.022 | 0.283 | 0.074 | +2.96 / 3.23 | -1.07 / 4.26 |

The canopy product finds 28 % of the LiDAR low-canopy cells, but only 7 % with a height under 4 m: low shrubs and
young street trees are either missed or merged into taller crowns (+3 m bias). Tall canopy is underestimated by
~1 m on average (Marseille -3.8 m, Amsterdam +3.7 m). This is the weakest layer.

### Which product / option per layer (30 sites, mean; one change at a time from the first-pass baseline)

| choice | building IoU | bld h bias / MAE / r (px, m) | canopy frac G | canopy IoU | canopy h bias / MAE (m) | low-canopy recall | canopy on LiDAR roofs | DEM rel. RMSE (m) | water IoU | plantable IoU |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| baseline (CHM v1, CopDEM ground 60 m) | 0.831 | +1.22 / 5.61 / 0.54 | 0.054 | 0.237 | -1.50 / 4.87 | 0.172 | 0.023 | 1.25 | 0.645 | 0.548 |
| canopy: **Meta CHM v2** | | | 0.089 | **0.313** | -0.56 / 4.22 | **0.283** | 0.029 | | | 0.573 |
| CHM v2, no 1 m building ring | | | 0.099 | 0.295 | -0.56 / 4.22 | 0.284 | **0.093** | | | 0.573 |
| CHM v2, 2 m ring | | | 0.079 | 0.299 | -0.50 / 4.24 | 0.249 | 0.025 | | | 0.572 |
| CHM v2, threshold 3 m | | | 0.077 | 0.294 | -0.19 / 4.12 | 0.243 | 0.028 | | | 0.571 |
| CHM v2, threshold 1.5 m | | | 0.095 | 0.322 | -0.76 / 4.30 | 0.303 | 0.028 | | | 0.573 |
| CHM v2, threshold 1 m | | | 0.103 | 0.331 | -0.99 / 4.39 | 0.329 | 0.029 | | | 0.572 |
| canopy = max(CHM v1, v2) | | | 0.097 | 0.324 | -0.71 / 4.44 | 0.306 | 0.027 | | | 0.571 |
| terrain: CopDEM ground filter 100 / 150 / 250 m | | | | | | | | 1.17 / 1.09 / 1.11 | | |
| terrain: CopDEM Gaussian 60 m / **150 m** | | | | | | | | 1.29 / **0.96** | | |
| terrain: flat | | | | | | | | 1.16 (Amsterdam 0.45, Marseille 2.68) | | |
| water: WorldCover class 80 | | | 0.057 | | | | | | 0.100 | 0.508 |
| water: Overture or WorldCover | | | | | | | | | 0.549 | 0.546 |
| footprints: GBA polygons + GBA heights | 0.823 | -0.39 / 5.85 / 0.48 | | | | | | | | 0.546 |
| footprints: Overture + GBA polygons not in Overture | 0.831 | +1.22 / 5.60 / 0.54 | | | | | | | | 0.548 |

(empty = same as baseline.) Decisions: **CHM v2** (best canopy IoU and low-canopy recall at the LiDAR rule's own
2 m threshold; 1-1.5 m thresholds gain little IoU and were not adopted, to keep the same canopy definition as the
LiDAR sites), **1 m building ring** (without it 9 % of the canopy sits on LiDAR roofs), **CopDEM Gaussian 150 m**
(lowest relative DEM error overall; the explicit ground filter was worse, flat is better in flat Amsterdam/Phoenix
but much worse in hilly Marseille), **Overture water** (WorldCover misses canals and narrow water), **Overture
footprints** (GBA polygons are not better, and adding GBA-only polygons changes nothing here). GEDTM30 (bare-earth
30 m DTM) would have been the natural terrain candidate but could not be read (MANIFEST.md).

## 2. Building heights per building (Overture footprints with >= 20 px in a site and >= 10 LiDAR building px)

Truth = median LiDAR nDSM over the footprint's LiDAR building pixels. `building_errors.csv`, `figs/building_heights.png`.

| pipeline / source | n | bias (m) | MAE (m) | RMSE (m) | r | median abs. rel. error |
|---|---:|---:|---:|---:|---:|---:|
| final chain, all buildings | 5102 | +1.39 | 3.32 | 5.05 | 0.71 | 0.19 |
| ... of which OSM/Overture `height` | 2743 | +1.78 | 2.54 | 4.55 | 0.79 | 0.15 |
| ... of which `num_floors` x 3 m | 275 | -2.30 | 3.82 | 5.15 | 0.75 | 0.22 |
| ... of which GBA (fallback) | 2082 | +1.35 | 4.26 | 5.61 | 0.61 | 0.29 |
| no OSM heights/floors (GBA for all) | 5102 | -0.09 | 3.74 | 5.37 | 0.61 | 0.23 |
| GHSL ANBH 100 m only | 5102 | +5.80 | 7.19 | 9.46 | 0.20 | 0.40 |
| one constant height (pixel level, from raster table) | – | -9.63 | 10.24 | – | 0.00 | – |

Per city (final chain): Amsterdam MAE 2.37 m (bias +2.05: OSM `height` is the roof top, LiDAR median is lower for
pitched roofs), Marseille 4.30 m, Phoenix 3.79 m (RMSE 9.3 m: a few towers). Floors x 3 m underestimates by 2.3 m
(storeys are taller than 3 m or roofs are added). GHSL at 100 m carries almost no per-building information
(r = 0.20) and is only a last resort.

**Global South cross-check (no LiDAR there)**: `validation/height_crosscheck.json` compares the fallback sources
with OSM `height` / `num_floors` where those exist in the 46 cities (a weak reference: mapped values). Google 2.5D
agrees better with OSM than GBA in most covered cities (e.g. Bangkok vs OSM height: Google MAE 4.2 m, r 0.96; GBA
6.1 m, 0.89; Kuala Lumpur 7.2 m / 0.76 vs 8.4 m / 0.71; Lima 4.8 / 0.58 vs 6.0 / 0.29; São Paulo 8.0 / 0.80 vs 11.5 /
0.49; vs floors: Singapore 5.0 / 0.80 vs 7.3 / 0.34), but not everywhere (Johannesburg, Bogotá, Santiago: Google
+11 to +15 m above OSM heights; GBA closer). GBA strongly underestimates high-rises where OSM has them (Dubai
-51 m, Hong Kong -46 m, Seoul -30 m, Tokyo -25 m bias). Hence the order OSM height > floors > Google > GBA > GHSL.

## 3. Physics consequences (12 sites, SOLWEIG fix mode)

`validation/physics/best/*.json`, `validation/physics/best_no_osm/*.json`.

| site | base Tmrt (all ground, 9-16 h) G / L (°C) | ΔTmrt common ground mean / MAE (K) | candidate IoU | cool_A greedy-on-G scored on G | cool_A greedy-on-L on L | cool_A greedy-on-G on L | regret | Spearman rho (21 designs) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| amsterdam_t0000_0000 | 38.58 / 42.00 | -2.96 / 6.67 | 0.52 | 0.0806 | 0.0808 | 0.0533 | 0.340 | 0.41 |
| amsterdam_t0300_0300 | 38.65 / 40.82 | -1.44 / 5.48 | 0.57 | 0.0806 | 0.0814 | 0.0791 | 0.029 | 0.72 |
| amsterdam_t0300_0900 | 43.14 / 44.24 | -0.45 / 3.95 | 0.74 | 0.0836 | 0.0850 | 0.0827 | 0.027 | 0.81 |
| amsterdam_t0600_0600 | 33.79 / 37.49 | -3.05 / 6.51 | 0.51 | 0.1199 | 0.1369 | 0.1287 | 0.060 | 0.78 |
| marseille_t0000_0000 | 50.87 / 46.96 | +4.75 / 6.04 | 0.67 | 0.1149 | 0.1226 | 0.1167 | 0.048 | 0.82 |
| marseille_t0300_0000 | 48.81 / 44.43 | +5.16 / 7.26 | 0.56 | 0.1036 | 0.1145 | 0.0958 | 0.163 | 0.49 |
| marseille_t0900_0300 | 48.34 / 42.96 | +6.16 / 8.59 | 0.45 | 0.1125 | 0.1151 | 0.0779 | 0.323 | 0.56 |
| marseille_t1200_0000 | 57.32 / 52.98 | +4.93 / 6.11 | 0.74 | 0.0949 | 0.0830 | 0.0884 | -0.064 | 0.50 |
| phoenix_t0000_0600 | 62.88 / 59.65 | +3.52 / 5.51 | 0.64 | 0.0606 | 0.0678 | 0.0365 | 0.462 | 0.24 |
| phoenix_t0600_0300 | 61.54 / 57.37 | +4.60 / 6.28 | 0.65 | 0.0994 | 0.0906 | 0.0907 | -0.002 | 0.13 |
| phoenix_t0600_0600 | 59.40 / 57.72 | +2.86 / 6.26 | 0.59 | 0.0824 | 0.0717 | 0.0670 | 0.066 | 0.38 |
| phoenix_t0900_0300 | 57.48 / 53.32 | +4.42 / 7.30 | 0.53 | 0.0718 | 0.0796 | 0.0290 | 0.636 | 0.48 |

regret = 1 - cool_A_L(greedy designed on G) / cool_A_L(greedy designed on L) (negative: the G design happened to
beat the L greedy on L; greedy is not optimal). rho = Spearman between G-scores and L-scores of the greedy-G design
and the 20 random designs drawn on G.

| group | pipeline | mean ΔTmrt (K) | cool_A ratio G/L (greedy, own version) | regret mean / median / max | rho mean / min | regret of picking the best of 20 random designs by its G score | regret of a typical random design (context) | share of G-design trees on LiDAR non-ground |
|---|---|---:|---:|---|---|---:|---:|---:|
| Amsterdam | best | -1.97 | 0.96 | 0.114 / 0.044 / 0.340 | 0.68 / 0.41 | 0.059 | 0.316 | 0.05 |
| Marseille | best | +5.25 | 0.99 | 0.118 / 0.106 / 0.323 | 0.59 / 0.49 | 0.148 | 0.398 | 0.16 |
| Phoenix | best | +3.85 | 1.01 | 0.290 / 0.264 / 0.636 | 0.31 / 0.13 | 0.100 | 0.367 | 0.19 |
| **all 12** | **best** | +2.38 | **0.99** | **0.174 / 0.063 / 0.636** | **0.53 / 0.13** | 0.102 | **0.360** | 0.14 |
| all 12 | best_no_osm | +2.51 | 0.98 | 0.232 / 0.135 / 0.916 | 0.54 / -0.12 | 0.082 | 0.355 | 0.15 |

(Last column: mean over designs of the share of the 10 trunk cells that are building or existing canopy in the
LiDAR version, `trees_on_lidar_nonground` in `physics/*/<site>.json`. Per-site cool_A ratio G/L of the own greedy:
0.88-1.15 for `best`.)

Scatter plots of all 21-22 designs per site: `validation/figs/design_transfer_best.png` (and `_best_no_osm`).
Random designs score systematically higher on the global version than on the LiDAR version in Marseille and
Phoenix (less existing canopy -> more sun to shade; trees that fall on LiDAR canopy/roofs are masked out).

What drives the errors (inspection of the worst sites, `figs/lidar_vs_global_sites.png`):
* **Phoenix t0900_0300 (regret 0.64), t0000_0600 (0.46)**: 34 % / 19 % of the trees of the global designs stand on
  cells that are building or canopy in the LiDAR site: carports / shade structures that are in neither OSM nor
  Overture (LiDAR-only structures in citygen's Phoenix rule) and street trees that the canopy product misses.
  On the global site those cells look like the best open, sunny spots.
* **Marseille t0900_0300 (0.32)**: 26 % of global-design trees on LiDAR canopy/buildings; the CHM finds 41 % of
  Marseille's canopy cells.
* **Amsterdam t0000_0000 (0.34)**: OSM heights are roof tops (+2-3 m), which moves building shadows; the greedy
  design on the global version is shifted into cells that are shaded in reality.
* Base Tmrt: the global versions are 2-6 K too hot where canopy is missing (Marseille, Phoenix) and 1-3 K too cool
  where OSM heights overstate building height (Amsterdam). Per-cell MAE of the window-mean Tmrt is 4-9 K.

## Verdict

* **Good enough to train on: yes, as a distribution of realistic urban scenes.** Building layout (IoU 0.83,
  precision 0.96), building fractions, plantable area (IoU 0.57) and, most importantly, the physics scale are
  right: the cooling a greedy planner achieves on the global version of a site equals what it achieves on the LiDAR
  version to within a few percent on average (ratio 0.99; per site 0.88-1.15), and the greedy design made on the
  global version still beats all 20 random designs when scored on the LiDAR version in 9 of 12 sites (7 of 12
  without OSM heights; `figs/design_transfer_best.png`). A policy trained on global sites sees
  the same kind of problems with the same reward magnitudes. Heights from OSM/Overture where available, otherwise
  Google 2.5D / GBA, are within ~3-4 m MAE per building; GHSL alone is not acceptable (MAE 7.2 m, r 0.20).
* **Not good enough as a site-specific digital twin.** A design optimised on the global version of a given site
  keeps on average 83 % (median 94 %) of the cooling of the design optimised on LiDAR, compared with 64 % for a
  typical random feasible design; but design scores only rank moderately (Spearman 0.53 on average, 0.13-0.82), and
  2 of 12 sites lose 46-64 %. Without OSM heights (`best_no_osm`) the median loss doubles (13.5 %) and one Phoenix
  site loses 92 %.
* **Where it fails**: (1) canopy: the Meta CHM finds only 44 % of LiDAR canopy cells and 7 % of the low (< 4 m)
  canopy with the right height; street trees and shrubs are missed (worst in Marseille and Phoenix); (2) structures
  missing from the footprint data (carports, shade roofs, informal additions) look like open plantable ground;
  (3) flat LoD1 roofs at the OSM roof-top height overstate shading in pitched-roof cities; (4) 30 m terrain:
  relative DEM error 0.4-1.7 m within a site (Marseille's slopes are flattened, relief 6.9 m vs 16.3 m).
* **Consequence for the research claim**: "a policy learned from global open data" is supportable for *training*;
  claims about real-world cooling of its designs must be evaluated on LiDAR (or surveyed) sites, e.g. the 30
  citygen sites kept as an external test set, and the global-vs-LiDAR gap above should be reported next to them.

## Known weaknesses (beyond the validation numbers)

* Validation covers Europe and the US only; Global South data quality (missing footprints in informal areas,
  Google 2.5D heights, dense tree cover over roofs) is checked only indirectly (`google_qc` in every site.json:
  share of Google building-presence cells without a footprint, share of canopy on probable roofs).
* SiteProblem always simulates a **July** day (`epw_pick_day(month=7)`); for the 11 southern-hemisphere cities
  this is the cool season (Sydney, Buenos Aires, Santiago, Johannesburg: winter). The registry carries
  `met_month` (1 for those cities) for a hemisphere-aware rule, which needs a change in `site_problem.py`.
* EPW = nearest TMYx station (0.8-20 km away, mostly airports), not the city centre; a few stations only have
  older periods (e.g. Jakarta 2004-2018).
* Canopy products and footprints have different dates (CHM v2 imagery dates per site in `provenance.canopy_dates`;
  Overture 2026; Google 2023; GBA ~2019; Copernicus DEM 2011-2015).
* GBA heights are CC BY-NC 4.0; 369 of 460 sites contain at least one GBA-derived building (mostly a few
  buildings; GBA is the main height source (> 50 % of building pixels) in the cities without Google 2.5D coverage
  and with few OSM heights: Istanbul 98 %, Riyadh 96 %, Shanghai 96 %, Tehran 89 %, Beijing 84 %, Madrid 76 %,
  Montréal 72 %, Baghdad 97 % incl. gap filling, Tokyo 61 %, Almaty 57 %, Seoul 54 %; CITIES.md). Marked in `site.json` (`uses_nc_data`, `licence_note`).
* Physics check of the city set: all 460 sites build in SiteProblem and the greedy 10-tree design cools
  (cool_A 0.044-0.178 K, median 0.079 K; `verify_results.json`), so no site had to be dropped for physics reasons.
  Sites were changed only by the gap-filling / stadium rules described above (applied before the final check).
* **Missing footprints** (found when inspecting the quick-looks, e.g. downtown Cairo had ~half of its buildings
  missing from Overture): gap filling from Google 2.5D presence (or GBA polygons where Google does not cover) is
  applied in 6 cities (README.md). The rule's threshold was set from the Overture/Google agreement in well-mapped
  cities (presence >= 0.5 vs Overture footprints: precision 0.79-0.89, recall 0.63-0.77 in São Paulo, Mexico City,
  Johannesburg, Singapore, Santiago, Bangkok; candidate area > 3 m from any footprint = 1.4-6.8 % of the footprint
  area there, 99 % in Cairo, 41 % in Delhi). It is **not validated against LiDAR** (no Google coverage in the
  validation cities; the GBA variant `fp_overture_gba` added nothing there). Filled buildings are 4 m-resolution
  blobs with Google heights, not polygons. Kolkata (0.14) and Lima (0.13) are just below the 0.15 trigger.
* Stadium polygons mapped as filled outlines are dropped (they would be solid 10-40 m blocks over the pitch); ring
  stadiums are kept (`provenance.dropped_filled_stadiums`).
