# Data sources and licences

Every source below was read anonymously (no account, key or click-through) with a generic User-Agent. The
generators log each network read (URL, bytes, licence) to `download/manifest.jsonl` below the data root; the
summaries `globalgen/MANIFEST.md` and `globalgen/canopy_fix/MANIFEST.md` list versions, URL patterns and volumes
(5.09 GB of reads for `globalgen`, 26.60 GB for `canopy_fix`). Downloaded files are parsed as data only.

The code in this repository is GPL-3.0. Data you build with it keep the licences of their sources. Two of them
restrict reuse of the derived blocks: Overture Maps and OpenStreetMap data are ODbL 1.0 (attribution and
share-alike for derived databases), and GlobalBuildingAtlas heights, which enter 369 of the 538 blocks, are
CC BY-NC 4.0 (non-commercial). For this reason the site rasters are not distributed; `site.json` of each open-data
block records `uses_nc_data`, `licence_note` and `height_source_shares`.

## Open-data blocks (460 blocks in 46 cities; `globalgen/`)

| Layer | Source and version | Licence | Used for |
|---|---|---|---|
| Building footprints | Overture Maps Foundation, buildings theme, release 2026-10-21.0 (contains OpenStreetMap, Microsoft ML, Google Open Buildings and Esri data), anonymous S3 GeoParquet | ODbL 1.0 | footprints, heights from `height` and `num_floors` |
| Water and coast | Overture Maps base theme, type water, release 2026-10-21.0 | ODbL 1.0 | `water.tif`, ocean contact of tiles |
| Building height fallback 1 | Google Open Buildings 2.5D Temporal v1, epoch 2023-06-30 (Global South) | CC BY 4.0 or ODbL 1.0 (user's choice) | heights; footprint gap filling in Ho Chi Minh City, Cairo, Ahmedabad, Delhi and Buenos Aires |
| Building height fallback 2 | GlobalBuildingAtlas LoD1 (Zhu et al. 2025), Parquet copy on Source Cooperative | CC BY-NC 4.0 (OSM and Microsoft parts ODbL) | heights; footprint gap filling in Baghdad |
| Building height fallback 3 | GHSL GHS-BUILT-H R2023A, average net building height 2018, 100 m | CC BY 4.0 (European Commission JRC) | heights |
| Canopy height | Meta Canopy Height Maps v2 (`dinov3_global_chm_v2_ml3`) and Meta/WRI v1 (`alsgedi_global_v6_float`) | CC BY 4.0 | canopy layer and correction-model inputs |
| Land cover | ESA WorldCover 10 m 2021 v200 | CC BY 4.0 | correction-model input |
| Multispectral imagery | Sentinel-2 L2A cloud-optimised GeoTIFFs via the Element84 Earth Search STAC (summer composite; 2023 for the global windows) | Copernicus Sentinel data, free and open | correction-model input |
| Raw building footprints | Microsoft Global ML Building Footprints, 2026-02-03 | ODbL 1.0 | occupancy mask only |
| Terrain | Copernicus DEM GLO-30 | Copernicus DEM licence (free, including commercial use) | DEM (smoothed) |
| Weather | climate.onebuilding.org TMYx EPW, nearest station, 2009-2023 file where available | climate.onebuilding.org terms (derived from NOAA ISD) | simulation day and weather |
| Climate class | Beck et al. 2023 Köppen-Geiger 1 km maps V2, 1991-2020 (figshare 21789074 v2) | CC BY 4.0 | Köppen class of each city |

The canopy correction was trained on airborne LiDAR canopy from the cities listed in
`globalgen/canopy_fix/cf_common.py` (`CITIES`) and evaluated on five whole cities withheld from fitting and model
selection (Honolulu, Boston, Amsterdam, Marseille, Phoenix):

| LiDAR source | Licence |
|---|---|
| USGS 3DEP point clouds (EPT, AWS bucket `usgs-lidar-public`) | public domain |
| IGN LiDAR HD MNS/MNT (WMS-Raster; Lyon, Toulouse, Marseille) | Licence Ouverte / Open Licence 2.0 |
| LINZ `nz-elevation` 1 m DSM/DEM (Auckland) | CC BY 4.0 |
| AHN DSM/DTM 0.5 m via PDOK WCS (Amsterdam) | CC0 |
| Hong Kong Annotated Airborne LiDAR Point Clouds, Zenodo record 13311916 (Sha Tin; original LiDAR of the Hong Kong Government, CEDD; read by `globalgen/canopy_fix/hk_truth.py`) | CC BY 4.0 |
| torchvision ResNet-34 ImageNet weights (U-Net encoder) | BSD-3-Clause (torchvision) |

## LiDAR and demonstration blocks (78 blocks in 6 cities)

| Block set | Source | Licence | Script |
|---|---|---|---|
| Amsterdam (10) | AHN 0.5 m DSM/DTM (PDOK WCS) and OpenStreetMap footprints, water, bridges (Overpass API) | CC0; ODbL 1.0 | `citygen/make_city_sites.py --city amsterdam` |
| Marseille (10) | IGN LiDAR HD 0.5 m (Géoplateforme WMS-Raster) and OpenStreetMap | Licence Ouverte 2.0; ODbL 1.0 | `citygen/make_city_sites.py --city marseille` |
| Phoenix (10) | USGS 3DEP point cloud `AZ_MaricopaPinal_1_2020` (EPT) and OpenStreetMap | public domain; ODbL 1.0 | `citygen/make_city_sites.py --city phoenix` |
| Weather of these three cities | climate.onebuilding.org TMYx EPW | climate.onebuilding.org terms | downloaded by `citygen` |
| Bilbao (43 tiles and 2 windows), Athens (1) | demonstration rasters and EPW files distributed with the `solweig` package (`bilbao`: BDSM, CDSM, DEM, `bilbao_2021.epw`; `athens`: DSM, DEM, `trees.gpkg`, `athens_2023.epw`) | terms of the distributors; redistribution not checked, not included | `multisite/gen_bilbao_tiles.py`, `site_problem.prepare_site` |
| Gothenburg Kronhuset (1) | UMEP / SOLWEIG demonstration data (DSM, DEM, CDSM, land cover of `Goteborg_SWEREF99_1200`) and met file `gbg19970606_2015a.txt` | cite Lindberg et al. 2008 and Lindberg et al. 2018 (`solweig_demos/data/Goteborg_SWEREF99_1200/CITATION.md`); only the met file is included | `site_problem.prepare_site` |
| Gothenburg Järntorget (1) | UMEP TreePlanter test data (DSM, DEM, CDSM, `planting_area.shp`, `metfile.txt`; Wallenberg et al. 2022) | terms of UMEP; only `metfile.txt` is included | `treeplanter/tp_problem.py` |

## Field check (Los Angeles schoolyards; `satellite/`)

| Data | Source | Licence | In the repository |
|---|---|---|---|
| Cart measurements (240 one-minute stops at three schools, six-directional radiometers) | Levinson et al., Zenodo, doi:10.5281/zenodo.23433299, file "Transect measurement stats at 1 min + coded transects + open-meteo weather + shade + LSH.csv" | CC BY 4.0 | `satellite/download/insitu/lausd/transects.csv` with `record.json` (file names, checksums) |
| Weather of the three measurement days | Open-Meteo historical archive API (ERA5-based), 2025-09-06, -07 and -14 | CC BY 4.0 | `satellite/download/insitu/openmeteo_*.json` |
| Surfaces | USGS 3DEP point cloud `CA_LosAngeles_1_B23` (EPT) | public domain | no (provenance of `lausd_he` in `satellite/work/p3/lausd_he/ept_stats.json`) |
| Vegetation index | USDA NAIP 4-band imagery via the Microsoft Planetary Computer STAC | public domain | no (items used for `lausd_he` in `satellite/work/p3/lausd_he/naip_items.json`) |
| Buildings and water | OpenStreetMap via the Overpass API (live query) | ODbL 1.0 | water of one site only; buildings are fetched again |

## Files of this repository derived from the data

The registries (`multisite/generated_sites*.json`, `policy/registry_all_v3.json`), the per-block `site.json` files,
the per-city documents (`globalgen/cities/`, `globalgen/cities_g3/`) and the result files contain block windows,
coordinates, summary statistics and design positions, not source rasters. The result tables of the canopy
correction (`globalgen/canopy_fix/results/`) and of the raster validation (`globalgen/validation/`) are statistics
over LiDAR and open-data layers. Attribution for these files follows the sources above.

## Citations of the main data sources

- Overture Maps Foundation, release 2026-10-21.0, https://overturemaps.org
- OpenStreetMap contributors, https://www.openstreetmap.org/copyright
- Zhu, X. X. et al. (2025). GlobalBuildingAtlas: an open global and complete dataset of building polygons, heights and LoD1 3D models. Earth System Science Data 17, 6647.
- Sirko, W. et al. (2021). Continental-scale building detection from high resolution satellite imagery (Google Open Buildings).
- Pesaresi, M. (2023). GHS-BUILT-H R2023A, GHS building height (2018). European Commission, Joint Research Centre.
- Brandt, J. et al. (2026). CHMv2: Improvements in global canopy height mapping using DINOv3. Scientific Data.
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200.
- Drusch, M. et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services.
- European Space Agency (2021). Copernicus Global Digital Elevation Model GLO-30.
- Lawrie, L. K. and Crawley, D. B. (2026). Development of Global Typical Meteorological Years (TMYx), https://climate.onebuilding.org
- Beck, H. E. et al. (2023). High-resolution (1 km) Köppen-Geiger maps for 1901-2099. Scientific Data 10, 724.
- Hong Kong Annotated Airborne LiDAR Point Clouds. Zenodo, record 13311916 (CC BY 4.0).
- AHN (2026), Actueel Hoogtebestand Nederland; IGN (2026), LiDAR HD; U.S. Geological Survey (2026), 3D Elevation Program.
- Lindberg, F., Holmer, B. and Thorsson, S. (2008). SOLWEIG 1.0. International Journal of Biometeorology 52, 697-713.
- Lindberg, F. et al. (2018). Urban Multi-scale Environmental Predictor (UMEP). Environmental Modelling & Software 99, 70-87.
- Wallenberg, N., Lindberg, F. and Rayner, D. (2022). Locating trees to mitigate outdoor radiant load of humans in urban areas using a metaheuristic hill-climbing algorithm: introducing TreePlanter v1.0. Geoscientific Model Development 15, 1107-1128.
- Levinson, R. et al. (2026). Influence of land cover and shade on the thermal environments of schoolyards in Los Angeles. Zenodo, doi:10.5281/zenodo.23433299.
