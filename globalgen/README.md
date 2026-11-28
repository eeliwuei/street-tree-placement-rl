# globalgen: benchmark sites for any city from global open data

`globalgen` builds 300 m x 300 m, 1 m sites for the tree-placement benchmark (same files and `site.json` fields as
`citygen/make_city_sites.py`: `DSM.tif`, `DEM.tif`, `CDSM.tif`, optional `water.tif`) for any city centre, using
only products that can be read anonymously worldwide, no city LiDAR. It was validated against the 30 LiDAR sites
of Amsterdam, Marseille and Phoenix (VALIDATION.md) and then run for the city set in CITIES.md.

Downloads (1.9 GB), raw caches (`work/`) and site rasters are written below the data root (`TREE_RL_DATA`,
default: the repository root; see `tree_rl_paths.py`). They are not part of the code release and are rebuilt by the
commands below. The registries in `multisite/` point to EPW files under `globalgen/download/epw/` (paths relative to
the data root).

## Pipeline (final; choices justified in VALIDATION.md)

| layer | source (fallbacks in order) | processing |
|---|---|---|
| building footprints | Overture Maps buildings, release 2026-10-21.0 (OSM + Microsoft ML + Google Open Buildings + Esri), anonymous S3 GeoParquet | pixel-centre rasterisation at 1 m (as citygen); underground parts and filled stadium outlines dropped |
| footprint gap filling | Google 2.5D Temporal 2023 building presence (Global South); else GlobalBuildingAtlas polygons | where buildings are visibly missing from Overture: Google presence >= 0.5 and Google height >= 2 m, 3x3-opened, > 3 m from any footprint, >= 25 m², height = median Google height; applied only when this adds > 15 % of the footprint area of the window (well-mapped cities: 1-9 %). Without Google coverage: GBA polygons with >= 80 % of their area outside Overture, same 15 % rule. Applied in Ho Chi Minh City, Cairo, Ahmedabad, Delhi, Buenos Aires (Google) and Baghdad (GBA) |
| building height | 1 Overture `height` (mostly OSM `height`) -> 2 Overture `num_floors` x 3 m -> 3 Google Open Buildings 2.5D Temporal 2023 (median of the 4 m-effective height raster inside the footprint; Global South only) -> 4 GlobalBuildingAtlas LoD1 height (median inside footprint; CC BY-NC 4.0) -> 5 GHSL GHS-BUILT-H ANBH 2018 (100 m) -> 6 default (median of real heights in the window, else 6 m) | flat roofs: DSM = DEM + height inside the footprint |
| canopy | Meta / WRI canopy height map v2 (DINOv3, ~1 m, AWS) | bilinear to 1 m; canopy = height >= 2 m, not within 1 m of a building, not water, <= 30 m, patches < 4 cells removed (as citygen); CDSM = canopy height |
| terrain | Copernicus DEM GLO-30 (a DSM; AWS COG) | resampled to 10 m, Gaussian smoothing with 150 m scale (removes buildings/trees from the radar surface; best relative DEM error over the 30 validation sites), bilinear to 1 m |
| water | Overture base/water polygons (OSM) | rasterised; `subtype == ocean` marks the coast |
| weather | nearest climate.onebuilding.org TMYx EPW (2009-2023 file preferred) | SiteProblem picks the July day with the largest daily GHI |
| climate class | Beck et al. 2023 Köppen-Geiger 1 km, 1991-2020 | centre pixel and 5 km mode |

Tile rule (unchanged from citygen): the window (1500 m around the centre, 2100 m if fewer than 10 tiles pass) is cut
into 300 m tiles; a tile passes if building fraction (DSM - DEM >= 2 m) is 0.10-0.60, DEM relief <= 40 m, water
<= 20 % and it does not touch the ocean; 10 passing tiles are drawn with `numpy.random.default_rng(42)` and 2 of
them become `test`. Held-out cities: all sites `test`, `heldout_city: true`.

## Files

| file | what |
|---|---|
| `gg_common.py` | grid, windowed COG reader with byte accounting, download manifest, source/licence table |
| `gg_sources.py` | readers: Overture (parquet row-group index), GBA, Google 2.5D, GHSL, Meta CHM v1/v2, WorldCover, CopDEM, onebuilding EPW, Köppen |
| `make_global_sites.py` | the generator (one city) |
| `cities.py` | the city set (name, centre, expected Köppen class, region, held-out flag) |
| `run_cities.py` | driver: `fetch`, `crosscheck`, `build` phases for all cities, status in `status/cities.json` |
| `verify_global.py` | physics check of every global site (SiteProblem + greedy + SOLWEIG) |
| `validate_rasters.py`, `validate_physics.py`, `summarize_validation.py` | Step 2 validation against the LiDAR sites |
| `make_docs.py` | writes MANIFEST.md and CITIES.md |
| `VALIDATION.md`, `CITIES.md`, `MANIFEST.md` | documents |
| `figs/<city>.png` | quick-look per city: classes + tiles, heights, height source per building + DEM contours |
| `cities/<city>.json` | per city: window, Köppen, EPW station, tile statistics, rejected tiles, provenance, fetch log |
| `status/cities.json` | driver status per city (fetch / build, window size used) |
| `validation/` | metrics tables (csv/md) |

## How to run

From the repository root:

```bash
source globalgen/env.sh                                 # thread limits
PY="${TREE_RL_PY_GLOBAL:-python3}"                      # numpy, scipy, rasterio, pyproj, shapely, matplotlib, pyarrow
PYS="${TREE_RL_PY_SOLWEIG:-python3}"                    # solweig environment
# one city
$PY -u globalgen/make_global_sites.py --city lagos --lat 6.50 --lon 3.36 [--extent-m 1500 --n-sites 10 --n-test 2 --seed 42 --heldout-city]
# the whole set
$PY -u globalgen/run_cities.py fetch && $PY -u globalgen/run_cities.py build
# physics check (fix mode, 4 processes x 4 threads)
for i in 0 1 2 3; do MS_SOLWEIG_MODE=fix RAYON_NUM_THREADS=4 \
   $PYS -u globalgen/verify_global.py --part $i --parts 4 & done; wait
$PYS globalgen/verify_global.py --collect
# replace sites that fail: rebuild the city without them
$PY -u globalgen/run_cities.py build --only <city> --exclude g_<city>_tXXXX_YYYY
$PY globalgen/make_docs.py
```

Licences: 369 of the 460 sites contain at least one building whose height (or, in Baghdad, footprint) comes from
GlobalBuildingAtlas (CC BY-NC 4.0); `site.json` -> `uses_nc_data` / `height_source_shares` say which. Everything
else is ODbL (Overture/OSM) or CC BY 4.0 / Copernicus licence.

Environment used for the global data build (`TREE_RL_PY_GLOBAL`): numpy 2.5.5, scipy 1.18.1, rasterio 1.5.2,
pyproj 3.8.0, shapely 2.2.0, matplotlib 3.11.2, pyarrow 26.0.1.

## Using the sites

The sites are registered in `multisite/generated_sites_global.json` (same schema as `generated_sites.json`, plus
`city`, `heldout_city`, `koppen`, `met_month`). `multisite/site_problem.py` loads `generated_sites.json`,
`generated_sites_global.json` and `generated_sites_global_v3.json` and applies `noplant.tif`.

`met_file` points to `globalgen/download/epw/*.epw` (relative to the data root). `met_month` is the summer month of
the city's hemisphere (1 for southern-hemisphere cities), used by SiteProblem's day rule.

## Corrected canopy (2026-11-18, `canopy_fix/`)

The Meta CHM canopy layer was replaced by a LiDAR-trained correction model (inputs: Meta CHM v1/v2, Sentinel-2 L2A
summer composite, WorldCover, the generator's buildings/water; trained on 16 LiDAR cities, threshold chosen on 3
validation cities, tested on 5 fully held-out cities). See `canopy_fix/RESULTS.md`. Generator options added (defaults
unchanged, so the original `g_` set is reproducible):

```bash
$PY -u globalgen/make_global_sites.py --city lagos ... --canopy corrected --canopy-run <run> --prefix g2
# or all 46 cities with identical windows / tiles / roles as the g_ set:
$PY -u globalgen/canopy_fix/regen_v2.py --run <run>
```
`--prefix g2` writes `multisite/sites/g2_*`, `multisite/generated_sites_global_v2.json`, `figs_g2/`, `cities_g2/`;
the original `g_*` sites, `generated_sites_global.json`, `figs/` and `cities/` are never touched.
`--noplant-tag mask8` (with `canopy_fix/occupied.py apply`) additionally writes `noplant.tif` (recall-oriented
"possibly occupied" mask, trunk candidates only); the g3_ set (`generated_sites_global_v3.json`) uses it and
SiteProblem honours it (canopy_fix/RESULTS.md section 14).
