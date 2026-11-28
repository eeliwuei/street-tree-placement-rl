# -*- coding: utf-8 -*-
"""canopy_fix shared settings: city list (truth source, split), paths, download log.

Why this folder exists: the global site generator uses the Meta/WRI 1 m canopy height map v2 as the existing
vegetation layer, and validation showed it is the weakest layer (canopy IoU 0.31, low vegetation almost missing,
tree heights 5-7 m too low). A correction model is trained here: inputs = open data available worldwide (Meta CHM
v1/v2, Sentinel-2, WorldCover, Overture buildings), target = 1 m canopy height from airborne LiDAR. It is tested on
whole held-out LiDAR cities and then used to regenerate the global sites (g2_/g3_ prefix, new registry).

New city windows are 2 km x 2 km (the citygen test cities keep their original LiDAR windows, for comparison with
VALIDATION.md).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # globalgen/canopy_fix
GG = HERE.parent                                       # globalgen
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402

MULTI = ROOT / "multisite"                             # site registries
SITES = data_path("multisite", "sites")                # site rasters
DL = data_path("globalgen", "canopy_fix", "download")  # downloaded raw data (untrusted, read only)
WORK = data_path("globalgen", "canopy_fix", "work")    # intermediate results per city window
DATA = data_path("globalgen", "canopy_fix", "data")    # training features + truth (one file per city)
GG_WORK = data_path("globalgen", "work")               # raw-layer caches of the global generator (read only here)
CACHE_FIX = data_path("globalgen", "canopy_fix", "cache_fix")   # SOLWEIG base-run cache of the canopy_fix checks
RUNS = HERE / "runs"                                   # model training results
OUT = HERE / "results"                                 # evaluation tables, figures
MANIFEST = DL / "manifest.jsonl"
UA = "Mozilla/5.0 (compatible; open-data-research-bot/0.1)"

sys.path.insert(0, str(GG))

# ------------------------------------------------------------------------------------------------
# Cities. provider:
#   ept       USGS 3DEP point cloud (public AWS bucket usgs-lidar-public, EPT format, public domain)
#   ign       IGN LiDAR HD MNS/MNT 0.5 m (Geoplateforme WMS-R, Licence Ouverte 2.0)
#   linz      LINZ New Zealand DSM/DEM 1 m (public AWS bucket nz-elevation, CC BY 4.0)
#   citygen   existing citygen LiDAR sites (Amsterdam AHN, Marseille IGN, Phoenix 3DEP), test only
# split: train / val (threshold choice, early stopping) / test (whole city held out, never used for training or selection)
# ------------------------------------------------------------------------------------------------
CITIES = {
    # ---- tropical A ----
    "westpalmbeach": dict(s2_year=2019, provider="ept", project="FL_Peninsular_FDEM_PalmBeach_2019", lon=-80.060, lat=26.705, koppen="Af", split="train"),  # central Miami has no EPT coverage (the FL Keys project stops at the shore), so West Palm Beach
    "sanjuan":     dict(s2_year=2017, provider="ept", project="USGS_LPC_PR_PuertoRico_2015_LAS_2018", lon=-66.060, lat=18.440, koppen="Am", split="val"),
    "honolulu":    dict(s2_year=2023, provider="ept", project="HI_NOAAMauiOahu_2_B20", lon=-157.830, lat=21.300, koppen="As", split="test"),
    # ---- arid B ----
    "lasvegas":    dict(s2_year=2017, provider="ept", project="USGS_LPC_NV_LasVegas_QL1_2016_LAS_2018", lon=-115.150, lat=36.155, koppen="BWh", split="train"),
    "tucson":      dict(s2_year=2021, provider="ept", project="AZ_PimaCo_2_2021", lon=-110.955, lat=32.230, koppen="BSh", split="train"),
    "elpaso":      dict(s2_year=2017, provider="ept", project="USGS_LPC_TX_RioGrand_FTWhit_2014_LAS_2016", lon=-106.480, lat=31.775, koppen="BWh", split="train"),
    "albuquerque": dict(s2_year=2018, provider="ept", project="NM_MRCOG_B1_2018", lon=-106.640, lat=35.090, koppen="BSk", split="val"),
    "denver":      dict(s2_year=2020, provider="ept", project="CO_DRCOG_2_2020", lon=-104.970, lat=39.730, koppen="BSk", split="train"),
    # ---- temperate C ----
    "losangeles":  dict(s2_year=2017, provider="ept", project="USGS_LPC_CA_LosAngeles_2016_LAS_2018", lon=-118.310, lat=34.075, koppen="Csa", split="train"),
    "seattle":     dict(s2_year=2021, provider="ept", project="WA_KingCo_1_2021", lon=-122.310, lat=47.620, koppen="Csb", split="train"),
    "portland":    dict(s2_year=2019, provider="ept", project="OR_OLCMetro_2019", lon=-122.650, lat=45.520, koppen="Csb", split="train"),
    "atlanta":     dict(s2_year=2018, provider="ept", project="GA_Statewide_B2_2018", lon=-84.370, lat=33.770, koppen="Cfa", split="train"),
    "houston":     dict(s2_year=2018, provider="ept", project="TX_Coastal_B1_2018", lon=-95.390, lat=29.745, koppen="Cfa", split="train"),
    "neworleans":  dict(s2_year=2021, provider="ept", project="LA_2021GNO_1_C22", lon=-90.090, lat=29.940, koppen="Cfa", split="train"),
    "washington":  dict(s2_year=2017, provider="ept", project="USGS_LPC_MD_VA_Sandy_NCR_2014_LAS_2015", lon=-77.030, lat=38.920, koppen="Cfa", split="train"),
    "lyon":        dict(s2_year=2022, provider="ign", lon=4.850, lat=45.755, koppen="Cfa", split="train"),
    "toulouse":    dict(s2_year=2022, provider="ign", lon=1.440, lat=43.600, koppen="Cfa", split="val"),
    "auckland":    dict(s2_year=2024, provider="linz", lon=174.760, lat=-36.870, koppen="Cfb", split="train"),
    # ---- continental D ----
    "chicago":     dict(s2_year=2017, provider="ept", project="USGS_LPC_IL_4County_Cook_2017_LAS_2019", lon=-87.655, lat=41.920, koppen="Dfa", split="train"),
    "minneapolis": dict(s2_year=2022, provider="ept", project="MN_CentralMissRiver_4_B22", lon=-93.270, lat=44.960, koppen="Dfa", split="train", extent=1200),  # about 78 points/m2; a 2 km window exceeds the download limit, so smaller
    "boston":      dict(s2_year=2021, provider="ept", project="MA_CentralEastern_1_2021", lon=-71.085, lat=42.340, koppen="Dfa", split="test"),
    # ---- existing citygen LiDAR sites: whole-city test (also the cities of the 12 physics-transfer sites) ----
    "amsterdam":   dict(s2_year=2020, provider="citygen", epsg=28992, window=(119700, 486300, 121200, 487500), koppen="Cfb", split="test"),
    "marseille":   dict(s2_year=2021, provider="citygen", epsg=2154, window=(893400, 6245700, 895200, 6246900), koppen="Csa", split="test"),
    # ---- extra whole-city test: Hong Kong Sha Tin (Zenodo 13311916 classified point cloud, CC BY 4.0; window from
    #      georeferencing that point cloud) ----
    "hongkong":    dict(s2_year=2020, provider="zenodo", epsg=2326, window=(838250, 826400, 839750, 828800), koppen="Cwa", split="test"),
    "phoenix":     dict(s2_year=2020, provider="citygen", epsg=32612, window=(399600, 3701400, 401100, 3702900), koppen="BWh", split="test"),
}
# s2_year: year of the Sentinel-2 composite = LiDAR flight year (2017 for earlier flights; the L2A archive is complete
# only from 2017). San Juan: canopy before Hurricane Maria (September 2017), season limited to 2017-01..08 (S2_SEASON).
S2_SEASON = {"sanjuan": ("2017-01-01", "2017-08-31")}
GLOBAL_S2_YEAR = 2023                                  # year used for the 46 global cities
EXTENT = 2000                                          # window side of the new cities (m)


def split_of(split):
    return [c for c, s in CITIES.items() if s["split"] == split]


def window_grid(city):
    """1 m Grid (gg_common.Grid) of the city window. IGN uses Lambert-93, LINZ uses NZTM, the others UTM."""
    from gg_common import Grid, utm_epsg
    s = CITIES[city]
    if s["provider"] in ("citygen", "zenodo"):
        return Grid(s["epsg"], *s["window"])
    epsg = {"ign": 2154, "linz": 2193}.get(s["provider"]) or utm_epsg(s["lat"], s["lon"])
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(s["lon"], s["lat"])
    ext = s.get("extent", EXTENT)
    x0 = int(round((x - ext / 2) / 100.0) * 100)
    y0 = int(round((y - ext / 2) / 100.0) * 100)
    return Grid(epsg, x0, y0, x0 + ext, y0 + ext)


def wkey(city, g):
    return f"{city}_{g.epsg}_{int(g.x0)}_{int(g.y0)}_{int(g.x1)}_{int(g.y1)}"


def log(source, url, nbytes, note="", city="", kind="range", licence="", sha256=""):
    """Download log (appends one JSON line)."""
    row = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), source=source, url=url, bytes=int(nbytes), kind=kind,
               note=note, city=city, licence=licence, sha256=sha256)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def use_own_manifest():
    """Make the globalgen readers log into this folder's manifest (instead of globalgen/download/manifest.jsonl)."""
    import gg_common
    gg_common.MANIFEST = MANIFEST


def jdump(obj, path):
    from gg_common import jdump as _j
    _j(obj, path)
