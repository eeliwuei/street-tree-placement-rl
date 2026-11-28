# -*- coding: utf-8 -*-
"""City site generator: builds N 300 m x 300 m sites for one city window from open data that needs no account
and no API key.

    python citygen/make_city_sites.py --city amsterdam
    python citygen/make_city_sites.py --city marseille
    python citygen/make_city_sites.py --city amsterdam --bbox 4.868 52.362 4.891 52.376 --n-sites 10

Data sources (official open endpoints; requests carry only a generic User-Agent, no personal data):
  * DSM / DTM: Netherlands AHN (PDOK WCS, 0.5 m, CC0); France IGN LiDAR HD (Geoplateforme WMS-Raster, 0.5 m,
    Licence Ouverte 2.0)
  * Building footprints, water, bridges, coastline: OpenStreetMap (Overpass API, ODbL)
  * Weather: TMYx EPW from climate.onebuilding.org

Steps:
  1. City window (lon/lat) -> projected coordinates, snapped inwards to the 300 m grid; 0.5 m DSM and DTM are
     downloaded in 600 m chunks.
  2. 2x2 mean resampling to 1 m; DTM no-data (under buildings, water) filled by inverse-distance interpolation.
  3. nDSM = DSM - DTM. Inside a building footprint -> building (DSM keeps its height); outside and nDSM >= 2 m ->
     vegetation (CDSM = nDSM, DSM falls back to DTM); elsewhere DSM = DTM, CDSM = 0. Cells on OSM bridge decks are
     ground (not vegetation).
  4. OSM water polygons -> water.tif (1 = water); SiteProblem excludes water from the plantable area.
  5. Site selection: building fraction 0.10-0.60, relief <= 40 m, water fraction <= 0.2, no coastline; if more than
     N tiles pass, N are drawn with a fixed seed; 2 are marked test, the rest train. Only non-overlapping base tiles
     are used, so train and test do not overlap.
  6. Writes multisite/sites/<name>/ (DSM.tif, DEM.tif, CDSM.tif, water.tif, site.json) and only adds entries to
     multisite/generated_sites.json (names start with the city name; existing entries are never changed).
Downloaded files are only read as raster / JSON / text; nothing in them is executed.

Arid city phoenix (code paths and outputs of the two other cities are unchanged):
  * The US has no ready DSM raster service, so DSM / DTM are gridded here from the USGS 3DEP point cloud (EPT in the
    public AWS bucket usgs-lidar-public, public domain, no account); see ept_grid() and RULE_EPT. Needs laspy + lazrs.
  * Download and gridding can write to a separate staging folder (--work-root); the sites are then registered with
    make_city_sites.py --city phoenix --register-existing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import ROOT, DATA_ROOT, data_path  # noqa: E402

MULTI = data_path("multisite")
SITE_DIR = MULTI / "sites"
REGISTRY = ROOT / "multisite" / "generated_sites.json"
DL_BASE = data_path("citygen")                       # manifest paths are relative to this folder
DOWNLOAD = DL_BASE / "download"
FIGS = data_path("citygen", "figs")
DOC = HERE                                           # location of sites_<city>.json and MANIFEST.md (--work-root changes it)
UA = "citygen-research/0.1"
T = 300                                              # site side length (m)
CHUNK = 600                                          # side length of one download chunk (m)
MAX_SIDE = 2100                                      # maximum side of the city window (m), limits the download
OVERPASS = "https://overpass-api.de/api/interpreter"

CITIES = {
    "amsterdam": dict(
        label="Amsterdam", provider="ahn", epsg=28992,
        bbox=(4.868, 52.362, 4.891, 52.376),          # W, S, E, N (about 1.5 km x 1.5 km: south Jordaan / Oud-West / Leidseplein)
        epw_url="https://climate.onebuilding.org/WMO_Region_6_Europe/NLD_Netherlands/NH_Noord-Holland/"
                "NLD_NH_Amsterdam-Schipol.AP.062400_TMYx.2009-2023.zip"),
    "marseille": dict(
        label="Marseille", provider="ign", epsg=2154,
        bbox=(5.3795, 43.2830, 5.4080, 43.2975),      # inland side (La Plaine / Castellane / Baille / Le Camas), away from the coast
        epw_url="https://climate.onebuilding.org/WMO_Region_6_Europe/FRA_France/PR_Provence-Alpes-Cote_d-Azur/"
                "FRA_PR_Marseille.Provence.AP.076500_TMYx.2009-2023.zip"),
    # Arid climate (Koppen BWh). The US has no ready DSM raster service; DSM / DTM are gridded here from the USGS 3DEP
    # point cloud (EPT on AWS), see ept_grid(). Window = EPSG:32612 399600-401100 x 3701400-3702900 (1.5 km x 1.5 km:
    # Downtown / Roosevelt / Evans Churchill / Garfield). About 22 points/m2, about 350 MB for this window.
    "phoenix": dict(
        label="Phoenix", provider="usgs_ept", epsg=32612,
        bbox=(-112.0804, 33.4471, -112.0640, 33.4612),
        ept_project="AZ_MaricopaPinal_1_2020",
        epw_url="https://climate.onebuilding.org/WMO_Region_4_North_and_Central_America/USA_United_States_of_America/"
                "AZ_Arizona/USA_AZ_Phoenix-Sky.Harbor.Intl.AP.722780_TMYx.2009-2023.zip"),
}

PROVIDERS = {
    "ahn": dict(
        short="AHN",
        name="AHN (Actueel Hoogtebestand Nederland), PDOK WCS, 0.5 m",
        licence="CC0 1.0 (PDOK / Rijkswaterstaat)",
        url=lambda kind, x0, y0, x1, y1: (
            "https://service.pdok.nl/rws/ahn/wcs/v1_0?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
            f"&COVERAGEID={'dsm_05m' if kind == 'dsm' else 'dtm_05m'}&FORMAT=image/tiff"
            f"&SUBSET=x({x0},{x1})&SUBSET=y({y0},{y1})")),
    "ign": dict(
        short="IGN LiDAR HD",
        name="IGN LiDAR HD MNS / MNT, Géoplateforme WMS-Raster, 0.5 m",
        licence="Licence Ouverte / Open Licence 2.0 (IGN France)",
        url=lambda kind, x0, y0, x1, y1: (
            "https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
            f"&LAYERS=IGNF_LIDAR-HD_{'MNS' if kind == 'dsm' else 'MNT'}_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
            f"&STYLES=&CRS=EPSG:2154&BBOX={x0},{y0},{x1},{y1}"
            f"&WIDTH={(x1 - x0) * 2}&HEIGHT={(y1 - y0) * 2}&FORMAT=image/geotiff")),
    "usgs_ept": dict(
        short="USGS 3DEP LiDAR",
        name="USGS 3DEP LiDAR point cloud (EPT, AWS Open Data usgs-lidar-public), gridded to 1 m",
        licence="Public domain (USGS 3DEP, U.S. Government work; AWS Open Data bucket usgs-lidar-public, no account)",
        base="https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"),
}

RULE_RASTER = ("0.5 m -> 1 m by 2x2 mean; DTM gaps filled (IDW); nDSM = DSM - DTM; inside OSM footprint = building "
               "(DSM kept); outside and nDSM >= 2 m = vegetation (CDSM = nDSM, DSM = DTM); OSM bridges = ground; "
               "elsewhere DSM = DTM")
RULE_EPT = ("points reprojected EPSG:3857 -> site EPSG; noise (7, 18) and wire classes (13-16) dropped; "
            "DSM = max of first returns per 1 m cell (isolated 1-cell spikes > 3 m above all 8 neighbours lowered "
            "to the neighbour max; empty cells IDW-filled); DTM = mean of ground (class 2) points per 1 m cell, gaps "
            "filled (IDW); nDSM = DSM - DTM; vegetation test: LiDAR vegetation classes 3/4/5 if the project has "
            "them, else multi-return share >= multi_ratio if it has return numbers, else (this project) share of "
            "ground-class points among all points in a 3x3 window >= gnd_ratio (laser reaches the ground through "
            "canopy, not through roofs / carports); the test mask is 3x3-opened (removes wires, wall edges) and "
            "holes < 30 cells are filled; building = OSM footprint (+ 1 m edge ring with nDSM >= 2 m) plus "
            "LiDAR-only structures (failing the vegetation test, nDSM >= 2.5 m, outside OSM footprints, 3x3 opened, "
            ">= min_struct cells: buildings missing in OSM, carports, shade roofs; DSM kept); outside buildings "
            "cells > max_tree_h, or > 15 m within 3 m of a > 15 m building, are building (facades), not vegetation; "
            "nDSM >= 2 m AND vegetation test = vegetation (CDSM = nDSM, DSM = DTM; patches < veg_min_cells "
            "dropped); OSM bridges and LiDAR bridge deck (17) = ground; elsewhere DSM = DTM")


# --------------------------------------------------------------------------------------
# downloads (with manifest)
# --------------------------------------------------------------------------------------
class Manifest:
    """download/<city>/manifest.json: name / source URL / size / licence of every downloaded file."""

    def __init__(self, city_dir: Path, extra: dict | None = None):
        self.f = city_dir / "manifest.json"
        self.city_dir = city_dir
        self.extra = extra or {}                      # extra fields such as stored_at (phoenix only; empty for the others)
        self.rows = json.loads(self.f.read_text(encoding="utf-8")) if self.f.exists() else {}

    def add(self, path: Path, url: str, licence: str, note: str = "", save: bool = True, **more):
        rel = path.relative_to(DL_BASE).as_posix()
        self.rows[rel] = dict(url=url, bytes=path.stat().st_size, licence=licence, note=note, **self.extra, **more)
        if save:
            self.save()

    def save(self):
        self.f.write_text(json.dumps(self.rows, indent=1, ensure_ascii=False), encoding="utf-8")


def http_get(url: str, data: bytes | None = None, timeout=180, tries=4) -> bytes:
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # noqa: PERF203
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed: {url[:120]} ... ({last})")


def fetch(path: Path, url: str, man: Manifest, licence: str, magic: tuple[bytes, ...], data: bytes | None = None,
          note: str = "", save: bool = True, pause: float = 0.5, **more):
    """Download to path (skipped if it exists). magic: allowed file headers, so an error page is never stored as data."""
    if path.exists():
        return path
    blob = http_get(url, data=data)
    if not blob.startswith(magic):
        raise RuntimeError(f"unexpected content from {url[:120]}: {blob[:200]!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.replace(path)
    man.add(path, url, licence, note, save=save, **more)
    time.sleep(pause)                                 # be polite to the public service
    return path


TIFF_MAGIC = (b"II*\x00", b"MM\x00*")


def download_lidar(city, spec, x0, y0, x1, y1, man):
    """Download 0.5 m DSM and DTM in 600 m chunks and mosaic them into (dsm, dtm); no-data = NaN."""
    import rasterio
    prov = PROVIDERS[spec["provider"]]
    h, w = (y1 - y0) * 2, (x1 - x0) * 2
    out = {k: np.full((h, w), np.nan, dtype=np.float32) for k in ("dsm", "dtm")}
    for kind in ("dsm", "dtm"):
        for cx in range(x0, x1, CHUNK):
            for cy in range(y0, y1, CHUNK):
                ex, ey = min(cx + CHUNK, x1), min(cy + CHUNK, y1)
                f = DOWNLOAD / city / "lidar" / f"{kind}_{cx}_{cy}_{ex}_{ey}.tif"
                fetch(f, prov["url"](kind, cx, cy, ex, ey), man, prov["licence"], TIFF_MAGIC, note=prov["name"])
                with rasterio.open(f) as s:
                    a = s.read(1).astype(np.float32)
                    nd = s.nodata
                if a.shape != ((ey - cy) * 2, (ex - cx) * 2):
                    raise RuntimeError(f"{f.name}: unexpected shape {a.shape}")
                bad = ~np.isfinite(a) | (a > 1e4) | (a < -1e3)
                if nd is not None:
                    bad |= a == nd
                a[bad] = np.nan
                r0, c0 = (y1 - ey) * 2, (cx - x0) * 2
                out[kind][r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
    return out["dsm"], out["dtm"]


LAS_MAGIC = (b"LASF",)


def _max_into(best, lab, idx, z, cls):
    """Per cell keep the highest point: best[idx] = max(best[idx], z); lab stores that point's class."""
    if idx.size == 0:
        return
    o = np.lexsort((z, idx))
    idx, z, cls = idx[o], z[o], cls[o]
    last = np.r_[idx[1:] != idx[:-1], True]
    ui, uz, uc = idx[last], z[last], cls[last]
    upd = uz > best[ui]
    best[ui[upd]] = uz[upd]
    if lab is not None:
        lab[ui[upd]] = uc[upd]


def ept_grid(city, spec, x0, y0, x1, y1, man, max_mb=560.0, margin=5.0, workers=4):
    """USGS 3DEP point cloud (Entwine Point Tile, public AWS bucket, no account) -> 1 m rasters.

    Only octree nodes that intersect the window are downloaded (hierarchy JSON + LAZ). Returns a dict:
      dsm  maximum elevation of first returns (noise 7/18 and wires 13-16 excluded), no point = NaN
      dtm  mean elevation of ground points (class 2), no point = NaN
      top  class of the dsm point (255 = no point)
      vmax maximum elevation of vegetation points (classes 3/4/5, all returns), no point = -inf
      bridge17 / bld6: the highest first return of the cell is bridge deck (17) / building (6)
      stats  class histogram, point density, GPS time range
    """
    import datetime
    import laspy
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    prov = PROVIDERS["usgs_ept"]
    base = prov["base"] + spec["ept_project"] + "/"
    d = DOWNLOAD / city / "ept"
    lic = prov["licence"]
    note = f"USGS 3DEP {spec['ept_project']} (EPT)"
    ept = json.loads(fetch(d / "ept.json", base + "ept.json", man, lic, (b"{",), note=note).read_text(encoding="utf-8"))
    if str(ept["srs"].get("horizontal")) != "3857" or ept.get("dataType") != "laszip":
        raise RuntimeError(f"unexpected EPT srs/dataType: {ept['srs']} {ept.get('dataType')}")
    B = ept["bounds"]
    to_ept = Transformer.from_crs(f"EPSG:{spec['epsg']}", "EPSG:3857", always_xy=True)
    ex, ey = np.meshgrid(np.linspace(x0 - margin, x1 + margin, 31), np.linspace(y0 - margin, y1 + margin, 31))
    qx, qy = to_ept.transform(ex.ravel(), ey.ravel())
    q = (min(qx), min(qy), max(qx), max(qy))

    def hit(D, X, Y):
        s = (B[3] - B[0]) / 2 ** D
        return B[0] + X * s < q[2] and B[0] + (X + 1) * s > q[0] and B[1] + Y * s < q[3] and B[1] + (Y + 1) * s > q[1]

    def hier(key):
        f = fetch(d / "hierarchy" / f"{key}.json", base + f"ept-hierarchy/{key}.json", man, lic, (b"{",),
                  note=note + " hierarchy", save=False, pause=0.05)
        return json.loads(f.read_text(encoding="utf-8"))

    nodes = {}

    def walk(h, key):
        D, X, Y, Z = map(int, key.split("-"))
        if key not in h or not hit(D, X, Y):
            return
        if h[key] == -1:                              # the hierarchy of this branch is in a separate file
            h = hier(key)
        if h[key] > 0:
            nodes[key] = h[key]
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    walk(h, f"{D + 1}-{2 * X + dx}-{2 * Y + dy}-{2 * Z + dz}")

    walk(hier("0-0-0-0"), "0-0-0-0")
    man.save()
    npts = sum(nodes.values())
    print(f"  EPT {spec['ept_project']}: {len(nodes)} nodes, {npts / 1e6:.1f} M points "
          f"(~{npts * 6.9 / 1e6:.0f} MB at 6.9 B/point)")
    if npts * 6.9 / 1e6 > max_mb:
        raise SystemExit(f"estimated download exceeds --max-mb {max_mb}; shrink the window")

    # download LAZ (4 threads only fetch bytes; the manifest is written in the main thread)
    todo = [k for k in sorted(nodes) if not (d / "data" / f"{k}.laz").exists()]

    def get(k):
        blob = http_get(base + f"ept-data/{k}.laz")
        if not blob.startswith(LAS_MAGIC):
            raise RuntimeError(f"unexpected content for node {k}: {blob[:100]!r}")
        f = d / "data" / f"{k}.laz"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".laz.part")
        tmp.write_bytes(blob)
        tmp.replace(f)
        return k, f
    got = 0
    with ThreadPoolExecutor(max_workers=workers) as ex_:
        for i, (k, f) in enumerate(ex_.map(get, todo)):
            man.add(f, base + f"ept-data/{k}.laz", lic, note + f" node {k} ({nodes[k]} points)", save=False)
            got += f.stat().st_size
            if (i + 1) % 100 == 0:
                man.save()
                print(f"    {i + 1}/{len(todo)} nodes, {got / 1e6:.0f} MB")
    man.save()

    # gridding
    h, w = y1 - y0, x1 - x0
    n = h * w
    dsm = np.full(n, -np.inf, np.float32)
    top = np.full(n, 255, np.uint8)
    vmax = np.full(n, -np.inf, np.float32)
    gsum = np.zeros(n, np.float64)
    gcnt = np.zeros(n, np.int64)
    dens = np.zeros(n, np.int64)
    fr_n = np.zeros(n, np.int64)                      # number of first returns
    fr_multi = np.zeros(n, np.int64)                  # of these, with later returns (penetrable targets: canopy, wires, edges)
    all_n = np.zeros(n, np.int64)                     # number of non-noise points
    hist = np.zeros(256, np.int64)
    tmin, tmax = np.inf, -np.inf
    to_site = Transformer.from_crs("EPSG:3857", f"EPSG:{spec['epsg']}", always_xy=True)
    for k in sorted(nodes):
        las = laspy.read(d / "data" / f"{k}.laz")
        X, Y = to_site.transform(np.asarray(las.x), np.asarray(las.y))
        c = np.floor(X - x0).astype(np.int64)
        r = np.floor(y1 - Y).astype(np.int64)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        if not ok.any():
            continue
        cls = np.asarray(las.classification, dtype=np.uint8)[ok]
        rn = np.asarray(las.return_number)[ok]
        nr = np.asarray(las.number_of_returns)[ok]
        Z = np.asarray(las.z, dtype=np.float32)[ok]
        idx = (r * w + c)[ok]
        gt = np.asarray(las.gps_time)[ok]
        tmin, tmax = min(tmin, float(gt.min())), max(tmax, float(gt.max()))
        hist += np.bincount(cls, minlength=256)
        dens += np.bincount(idx, minlength=n)
        f1 = (rn == 1) & ~np.isin(cls, (7, 18))
        fr_n += np.bincount(idx[f1], minlength=n)
        fr_multi += np.bincount(idx[f1 & (nr > 1)], minlength=n)
        keep = ~np.isin(cls, (7, 18, 13, 14, 15, 16))
        all_n += np.bincount(idx[keep], minlength=n)
        m = keep & (rn == 1)
        _max_into(dsm, top, idx[m], Z[m], cls[m])
        g = cls == 2
        gsum += np.bincount(idx[g], weights=Z[g], minlength=n)
        gcnt += np.bincount(idx[g], minlength=n)
        v = np.isin(cls, (3, 4, 5))
        _max_into(vmax, None, idx[v], Z[v], cls[v])
    dsm = dsm.reshape(h, w)
    # isolated 1-cell spikes (lamp tops, birds, residual noise) more than 3 m above the 8-neighbour max -> lowered to it
    from scipy import ndimage
    fin = np.where(np.isfinite(dsm), dsm, -np.inf)
    fp = np.ones((3, 3), bool)
    fp[1, 1] = False
    nmax = ndimage.maximum_filter(fin, footprint=fp, mode="nearest")
    spike = np.isfinite(dsm) & np.isfinite(nmax) & (dsm > nmax + 3.0)
    dsm = np.where(spike, nmax, dsm)
    dsm[~np.isfinite(dsm)] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        dtm = np.where(gcnt > 0, gsum / np.maximum(gcnt, 1), np.nan).astype(np.float32).reshape(h, w)

    def gps_date(t):                                  # Adjusted Standard GPS Time (+1e9 s)
        return (datetime.datetime(1980, 1, 6) + datetime.timedelta(seconds=t + 1e9)).date().isoformat()
    stats = dict(nodes=len(nodes), points_in_window=int(hist.sum()),
                 class_hist={int(i): int(v) for i, v in enumerate(hist) if v},
                 points_per_m2=float(hist.sum() / n), empty_dsm_cells=float(np.isnan(dsm).mean()),
                 empty_dtm_cells=float(np.isnan(dtm).mean()), spikes_lowered=int(spike.sum()),
                 gps_date_min=gps_date(tmin), gps_date_max=gps_date(tmax),
                 download_bytes=int(sum((d / "data" / f"{k}.laz").stat().st_size for k in nodes)))
    return dict(dsm=dsm.astype(np.float32), dtm=dtm, top=top.reshape(h, w), vmax=vmax.reshape(h, w),
                dens=dens.reshape(h, w).astype(np.int32), fr_n=fr_n.reshape(h, w).astype(np.int32),
                fr_multi=fr_multi.reshape(h, w).astype(np.int32),
                all_n=all_n.reshape(h, w).astype(np.int32),
                gnd_n=gcnt.reshape(h, w).astype(np.int32), stats=stats)


def download_osm(city, bbox_ll, man):
    w, s, e, n = bbox_ll
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    q = ("[out:json][timeout:120];(" +
         f'way["building"]{b};relation["building"]["type"="multipolygon"]{b};'
         f'way["natural"="water"]{b};relation["natural"="water"]{b};'
         f'way["waterway"~"^(riverbank|dock)$"]{b};relation["waterway"~"^(riverbank|dock)$"]{b};'
         f'way["landuse"~"^(basin|reservoir)$"]{b};relation["landuse"~"^(basin|reservoir)$"]{b};'
         f'way["natural"="coastline"]{b};'
         f'way["man_made"="bridge"]{b};relation["man_made"="bridge"]{b};'
         f'way["bridge"]["highway"]{b};way["bridge"]["railway"]{b};'
         ");out geom;")
    f = DOWNLOAD / city / f"osm_{w:.4f}_{s:.4f}_{e:.4f}_{n:.4f}.json"
    fetch(f, OVERPASS, man, "ODbL 1.0, © OpenStreetMap contributors", (b"{",),
          data=urllib.parse.urlencode({"data": q}).encode(), note="Overpass query: " + q)
    return json.loads(f.read_text(encoding="utf-8"))


def download_epw(city, spec, man):
    url = spec["epw_url"]
    zf = fetch(DOWNLOAD / city / url.rsplit("/", 1)[1], url, man,
               "climate.onebuilding.org TMYx (free download, no account; see the site's terms)", (b"PK",))
    epw = zf.with_suffix(".epw")
    if not epw.exists():
        with zipfile.ZipFile(zf) as z:               # read only the bytes of the .epw member, extract nothing else
            name = next(n for n in z.namelist() if n.lower().endswith(".epw"))
            epw.write_bytes(z.read(name))
    return epw


# --------------------------------------------------------------------------------------
# OSM -> polygons (projected coordinates)
# --------------------------------------------------------------------------------------
def osm_layers(osm, epsg, bridge_halfwidth=5.0):
    """Return dict(building=[...], water=[...], bridge=[...], coast=[...]) of shapely geometries in projected coordinates."""
    from pyproj import Transformer
    from shapely.geometry import LineString, Polygon
    from shapely import transform
    from shapely.ops import polygonize, unary_union
    _tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    out = dict(building=[], water=[], bridge=[], coast=[])

    def line(geom):
        pts = [(p["lon"], p["lat"]) for p in geom or [] if p]
        return LineString(pts) if len(pts) >= 2 else None

    def kind_of(tags):
        if "building" in tags and tags["building"] != "no":
            return "building"
        if tags.get("natural") == "water" or tags.get("waterway") in ("riverbank", "dock") \
                or tags.get("landuse") in ("basin", "reservoir"):
            return "water"
        if tags.get("man_made") == "bridge":
            return "bridge"
        if tags.get("natural") == "coastline":
            return "coast"
        if tags.get("bridge", "no") != "no":
            return "bridge_line"
        return None

    for el in osm.get("elements", []):
        k = kind_of(el.get("tags", {}))
        if k is None:
            continue
        g = None
        if el["type"] == "way":
            ln = line(el.get("geometry"))
            if ln is None:
                continue
            if k in ("coast", "bridge_line"):
                g = ln
            elif ln.is_ring and len(ln.coords) >= 4:
                g = Polygon(ln.coords)
        elif el["type"] == "relation":
            outer = [line(m.get("geometry")) for m in el.get("members", []) if m.get("role") != "inner"
                     and m["type"] == "way"]
            inner = [line(m.get("geometry")) for m in el.get("members", []) if m.get("role") == "inner"
                     and m["type"] == "way"]
            po = list(polygonize(unary_union([x for x in outer if x is not None]))) if any(outer) else []
            pi = list(polygonize(unary_union([x for x in inner if x is not None]))) if any(inner) else []
            if po:
                g = unary_union(po)
                if pi:
                    g = g.difference(unary_union(pi))
        if g is None or g.is_empty:
            continue
        g = transform(g, _tf, interleaved=False)
        if k == "bridge_line":
            out["bridge"].append(g.buffer(bridge_halfwidth, cap_style=2))
        else:
            if k != "coast" and not g.is_valid:
                g = g.buffer(0)
            out[k].append(g)
    return out


# --------------------------------------------------------------------------------------
# raster processing
# --------------------------------------------------------------------------------------
def to_1m(a):
    """0.5 m -> 1 m: 2x2 mean (NaN ignored; NaN if all four are missing)."""
    h, w = a.shape
    b = a.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(h // 2, w // 2, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(b, axis=2)


def fill_nan(a, max_dist=300):
    """Fill NaN with GDAL inverse-distance interpolation; whatever remains with the nearest neighbour."""
    from rasterio.fill import fillnodata
    from scipy import ndimage
    valid = np.isfinite(a)
    if valid.all():
        return a.astype(np.float32)
    if not valid.any():
        raise RuntimeError("raster is all no-data")
    out = fillnodata(np.where(valid, a, 0).astype(np.float32), mask=valid.astype(np.uint8),
                     max_search_distance=max_dist, smoothing_iterations=0)
    still = ~valid & (out == 0)                       # cells fillnodata cannot reach
    if still.any():
        idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        out[still] = a[idx[0][still], idx[1][still]]
    return out.astype(np.float32)


def rasterize(geoms, shape, transform):
    from rasterio import features
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform, fill=0,
                              all_touched=False, dtype="uint8").astype(bool)


def split_surface(dsm, dtm, bld, bridge, veg_min_h=2.0, edge_m=1, veg_min_cells=4, veg_ok=None):
    """Split the DSM into (DSM ground+buildings, DEM, CDSM) by the base rule; returns (DSM, DEM, CDSM, building mask used).

    Two small corrections against false canopy (both can be switched off; 0 gives the base rule):
      * edge_m: cells within edge_m metres outside an OSM footprint with nDSM >= 2 m count as building edge (OSM
        footprints and LiDAR often differ by about 1 m; otherwise facades become a ring of "trees").
      * veg_min_cells: isolated vegetation patches smaller than this (8-connected; lamps, cars, noise) become ground.
    veg_ok (optional, point-cloud cities): only cells where veg_ok is True can be vegetation; None = no restriction.
    """
    from scipy import ndimage
    ndsm = dsm - dtm
    if edge_m > 0:
        ring = ndimage.binary_dilation(bld, structure=np.ones((3, 3), bool), iterations=int(edge_m)) & ~bld
        bld = bld | (ring & (ndsm >= veg_min_h) & ~bridge)
    veg = ~bld & ~bridge & (ndsm >= veg_min_h)
    if veg_ok is not None:
        veg &= veg_ok
    if veg_min_cells > 1:
        lab, n = ndimage.label(veg, structure=np.ones((3, 3), bool))
        size = ndimage.sum(veg, lab, index=np.arange(1, n + 1))
        veg &= np.concatenate([[0], size])[lab] >= veg_min_cells
    dsm_out = np.where(bld, np.maximum(dsm, dtm), dtm).astype(np.float32)
    cdsm = np.where(veg, ndsm, 0.0).astype(np.float32)
    return dsm_out, dtm.astype(np.float32), cdsm, bld


def write_tif(path, arr, transform, epsg):
    """Same convention as site_problem._write: float32 GeoTIFF, 1 m, north up."""
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=f"EPSG:{epsg}", transform=transform) as dst:
        dst.write(arr.astype(np.float32), 1)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def snap_bbox(bbox_ll, epsg):
    """lon/lat window -> projected coordinates, snapped inwards to multiples of 300 m."""
    from pyproj import Transformer
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    w, s, e, n = bbox_ll
    xs, ys = tf.transform([w, e, w, e], [s, s, n, n])
    x0, x1 = int(np.ceil(max(xs[0], xs[2]) / T) * T), int(np.floor(min(xs[1], xs[3]) / T) * T)
    y0, y1 = int(np.ceil(max(ys[0], ys[1]) / T) * T), int(np.floor(min(ys[2], ys[3]) / T) * T)
    if x1 - x0 < T or y1 - y0 < T:
        raise SystemExit("bbox is smaller than one 300 m tile after snapping")
    if x1 - x0 > MAX_SIDE or y1 - y0 > MAX_SIDE:
        raise SystemExit(f"bbox is larger than {MAX_SIDE} m after snapping; shrink it (download budget)")
    return x0, y0, x1, y1


def quicklook(city, spec, cls, x0, y0, x1, y1, tiles, chosen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    cmap = ListedColormap(["#efece4", "#6b6b6b", "#2e8b3d", "#4a90d9", "#c9a36a"])
    fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    ax.imshow(cls, cmap=cmap, vmin=0, vmax=4, extent=(x0, x1, y0, y1), interpolation="nearest")
    for t in tiles:
        role = chosen.get((t["x"], t["y"]))
        if role is None:
            ax.add_patch(Rectangle((t["x"], t["y"]), T, T, fill=False, ec="#999999", lw=0.6, ls=":"))
            if not t["ok"]:
                ax.text(t["x"] + T / 2, t["y"] + T / 2, "×", ha="center", va="center", color="#aa3333", fontsize=14)
            continue
        col = "#d62728" if role == "test" else "#111111"
        ax.add_patch(Rectangle((t["x"] + 3, t["y"] + 3), T - 6, T - 6, fill=False, ec=col, lw=2.0))
        ax.text(t["x"] + 10, t["y"] + T - 12, f"{role}\nB {t['building'] * 100:.0f}%  C {t['canopy'] * 100:.0f}%",
                va="top", fontsize=7, color=col, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    labels = ["ground", "building (OSM footprint)", "canopy (nDSM >= 2 m)", "water (OSM)",
              "bridge (OSM, treated as ground)"]
    if spec["provider"] == "usgs_ept":               # legend for the EPT city (figures of the other cities unchanged)
        labels[1] = "building (OSM footprint + LiDAR-only structures)"
        labels[2] = "canopy (nDSM >= 2 m, passes ground-share test)"
        labels[4] = "bridge (OSM / LiDAR class 17, treated as ground)"
    ax.legend(handles=[Patch(fc=c, ec="k", lw=0.3, label=lab) for c, lab in zip(cmap.colors, labels)],
              loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3 if spec["provider"] != "usgs_ept" else 2,
              fontsize=8, frameon=False)
    ax.set_title(f"{spec['label']}: {PROVIDERS[spec['provider']]['name']} + OSM  (EPSG:{spec['epsg']}; "
                 f"black = train, red = test, × = rejected)", fontsize=9 if spec["provider"] != "usgs_ept" else 7)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def write_manifest_md():
    lines = ["# citygen download manifest", "",
             "Written by make_city_sites.py. All files come from official open endpoints that need no account / API key;",
             "requests carry only a generic User-Agent (citygen-research/0.1).", ""]
    total = 0
    for mf in sorted(DOWNLOAD.glob("*/manifest.json")):
        rows = json.loads(mf.read_text(encoding="utf-8"))
        sub = sum(r["bytes"] for r in rows.values())
        total += sub
        dated = any("data_date" in r for r in rows.values())     # column present only for the EPT city
        where = sorted({r["stored_at"] for r in rows.values() if r.get("stored_at")})
        lines += [f"## {mf.parent.name} ({len(rows)} files, {sub / 1e6:.1f} MB)", ""]
        if where:
            lines += ["Stored at: " + "; ".join(where), ""]
        if mf.parent.name in CITY_NOTES:
            lines += CITY_NOTES[mf.parent.name] + [""]
        lines += (["| File | Size (bytes) | Licence | Data date | Source URL |", "|---|---:|---|---|---|"] if dated else
                  ["| File | Size (bytes) | Licence | Source URL |", "|---|---:|---|---|"])
        for name, r in sorted(rows.items()):
            url = r["url"] + (f"  (POST; {r['note']})" if r["note"].startswith("Overpass") else "")
            if dated:
                lines.append(f"| `{name}` | {r['bytes']} | {r['licence']} | {r.get('data_date', '')} | `{url}` |")
            else:
                lines.append(f"| `{name}` | {r['bytes']} | {r['licence']} | `{url}` |")
        lines.append("")
    lines += [f"**Total: {total / 1e6:.1f} MB**", "",
              "Note: each `.epw` file is the single member taken from the `.zip` of the same name and is not counted again.", ""]
    (DOC / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    return total


CITY_NOTES: dict[str, list[str]] = {                # extra notes at the start of a city's section in MANIFEST.md
    "phoenix": [
        "Arid climate (Koppen BWh). Point cloud, EPW and OSM were downloaded and processed in a staging folder",
        "(`--work-root`); site rasters, site.json, figure, this manifest and the .epw were then registered;",
        "`mac_probe/` holds a few 3DEP metadata files fetched while choosing the project (about 0.2 MB).",
        "LiDAR: USGS 3DEP project AZ_MaricopaPinal_1_2020, EPT (Entwine) format, public domain; flight dates from the",
        "points' GPS time 2020-11-20 - 2020-11-25. This EPT has only classes 1/2/7/18 and all points are 1/1 returns,",
        "so vegetation is detected with the ground-point share (see RULE_EPT).",
        "A probe download of hierarchy JSONs (about 0.15 MB, deleted) is not listed.",
    ],
}


def registry_entry(spec, epw, xo, yo, building, canopy, water, role):
    return dict(kind="prepared", met_file=epw.relative_to(DATA_ROOT).as_posix(), role=role,
                building=round(building, 3), canopy=round(canopy, 3), water=round(water, 3),
                label=f"{spec['label']} tile {xo},{yo} ({PROVIDERS[spec['provider']]['short']} + OSM, 1 m)")


def add_to_registry(city, new_entries):
    """Add only: re-read the registry and keep every existing key unchanged."""
    if not new_entries:
        return
    registry = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    for k, v in new_entries.items():
        assert k.startswith(city + "_")
        registry.setdefault(k, v)
    tmp = REGISTRY.with_suffix(".json.citygen_tmp")
    tmp.write_text(json.dumps(registry, indent=1), encoding="utf-8")
    tmp.replace(REGISTRY)


def register_existing(city, spec):
    """Register sites whose files were written elsewhere (e.g. under --work-root) from their site.json (add only)."""
    x0, y0 = json.loads((DOC / f"sites_{city}.json").read_text(encoding="utf-8"))["window"][:2]
    registry = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    new = {}
    for sj in sorted(SITE_DIR.glob(f"{city}_t*/site.json")):
        n = json.loads(sj.read_text(encoding="utf-8"))
        name = sj.parent.name
        if n.get("generator") != "citygen" or n.get("city") != city:
            print(f"  SKIP {name}: not a citygen site of {city}")
            continue
        if name in registry:
            if registry[name].get("kind") != "prepared":
                print(f"  SKIP {name}: name already registered by something else")
            continue
        epw = DOWNLOAD / city / n["epw"]
        if not epw.exists():
            raise SystemExit(f"{epw} is missing (copy the EPW next to the manifest first)")
        new[name] = registry_entry(spec, epw, n["window"][0] - x0, n["window"][1] - y0, n["building_fraction"],
                                   n["canopy_fraction"], n["water_fraction"], n["role"])
    add_to_registry(city, new)
    return new


def _date_rows(man, lidar_date):
    """Add the data-date column to the manifest of the EPT city (other manifests unchanged)."""
    import re
    today = time.strftime("%Y-%m-%d")
    for k, r in man.rows.items():
        if "data_date" in r and not r["note"].startswith("USGS 3DEP"):
            continue
        if r["note"].startswith("Overpass"):
            r["data_date"] = f"OSM snapshot of {today} (download date)"
        elif k.endswith(".zip"):
            m = re.search(r"TMYx\.(\d{4})-(\d{4})", k)
            r["data_date"] = f"TMYx typical year from {m.group(1)}–{m.group(2)}" if m else "TMYx"
        elif r["note"].startswith("USGS 3DEP"):
            r["data_date"] = lidar_date
    man.save()


def main():
    global MULTI, SITE_DIR, REGISTRY, FIGS, DOC
    ap = argparse.ArgumentParser(description="Generate 300 m benchmark sites for a city from open data")
    ap.add_argument("--city", required=True, choices=list(CITIES))
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"), help="lon/lat; default = built-in")
    ap.add_argument("--n-sites", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bridge-halfwidth", type=float, default=5.0, help="buffer (m) around OSM bridge centre lines")
    ap.add_argument("--edge-m", type=int, default=1, help="cells within this many m outside a footprint with nDSM >= 2 m count as building edge (0 = off)")
    ap.add_argument("--veg-min-cells", type=int, default=4, help="vegetation patches smaller than this become ground (0 = off)")
    ap.add_argument("--no-register", action="store_true", help="do not write sites / registry (statistics + figure only)")
    # options added for phoenix; no effect on the other cities (defaults = original behaviour)
    ap.add_argument("--work-root", help="write sites / registry / figure / sites_<city>.json / MANIFEST.md under this "
                                        "folder (<root>/multisite/..., <root>/citygen/...) instead of the project; "
                                        "downloads stay in citygen/download/")
    ap.add_argument("--register-existing", action="store_true",
                    help="only add registry entries for already-written multisite/sites/<city>_*/ folders "
                         "(e.g. written under --work-root) and rewrite MANIFEST.md")
    ap.add_argument("--stored-at", default="", help="note where the downloaded files live (written into the manifest)")
    ap.add_argument("--multi-ratio", type=float, default=0.3,
                    help="EPT cities without vegetation classes: min share of multi-return first returns (3x3) for vegetation")
    ap.add_argument("--gnd-ratio", type=float, default=0.05,
                    help="EPT cities without vegetation classes or return numbers: min ground-point share (3x3) "
                         "for vegetation")
    ap.add_argument("--max-tree-h", type=float, default=30.0,
                    help="EPT cities: cells taller than this (m above DTM) are never vegetation")
    ap.add_argument("--min-struct", type=int, default=30,
                    help="EPT cities: non-vegetation objects >= 2.5 m outside OSM footprints with at least this many cells "
                         "become buildings (carports, buildings missing in OSM)")
    ap.add_argument("--max-mb", type=float, default=560.0, help="point-cloud download limit (MB) for EPT cities")
    a = ap.parse_args()
    from rasterio.transform import from_origin

    if a.work_root:
        wr = Path(a.work_root).resolve()
        MULTI = wr / "multisite"
        SITE_DIR = MULTI / "sites"
        REGISTRY = MULTI / "generated_sites.json"
        DOC = wr / "citygen"
        FIGS = DOC / "figs"
        for p in (SITE_DIR, FIGS):
            p.mkdir(parents=True, exist_ok=True)

    city, spec = a.city, CITIES[a.city]
    if a.register_existing:
        new = register_existing(city, spec)
        total = write_manifest_md()
        print(f"{city}: registered {len(new)} new sites from existing folders; downloads listed {total / 1e6:.1f} MB")
        return

    is_ept = spec["provider"] == "usgs_ept"
    bbox_ll = tuple(a.bbox) if a.bbox else spec["bbox"]
    x0, y0, x1, y1 = snap_bbox(bbox_ll, spec["epsg"])
    print(f"{city}: EPSG:{spec['epsg']} window {x0},{y0} – {x1},{y1}  ({x1 - x0} m × {y1 - y0} m)")
    man = Manifest(DOWNLOAD / city, extra={"stored_at": a.stored_at} if a.stored_at else None)

    # ---- 1. download ----
    epw = download_epw(city, spec, man)
    osm = download_osm(city, bbox_ll, man)
    lidar_stats = None
    veg_ok = None
    bld6 = bridge17 = None
    if is_ept:
        # ---- 1b/2. point cloud -> 1 m rasters (cached in DOC so rule changes do not need re-gridding) ----
        cache = DOC / f"_grid_cache_v5_{city}_{x0}_{y0}_{x1}_{y1}.npz"
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            g = {k: z[k] for k in z.files if k != "stats"}
            g["stats"] = json.loads(str(z["stats"]))
        else:
            g = ept_grid(city, spec, x0, y0, x1, y1, man, max_mb=a.max_mb)
            np.savez_compressed(cache, **{k: v for k, v in g.items() if k != "stats"}, stats=json.dumps(g["stats"]))
        lidar_stats = g["stats"]
        lidar_date = f"{lidar_stats['gps_date_min']} – {lidar_stats['gps_date_max']} (LiDAR GPS time)"
        _date_rows(man, lidar_date)
        print(f"  LiDAR: {lidar_stats['points_per_m2']:.1f} points/m2, classes {lidar_stats['class_hist']}, "
              f"flown {lidar_date}")
        dsm_raw, dtm_raw = g["dsm"], g["dtm"]
        dtm_nodata = float(np.isnan(dtm_raw).mean())
        dsm_nodata = float(np.isnan(dsm_raw).mean())
        dtm = fill_nan(dtm_raw)
        dsm = fill_nan(dsm_raw)                              # point-cloud holes (dark roofs etc.) -> interpolated, not ground
        dsm = np.maximum(dsm, dtm)
        hist = {int(k): v for k, v in lidar_stats["class_hist"].items()}
        from scipy import ndimage
        ndsm0 = dsm - dtm
        if sum(hist.get(c, 0) for c in (3, 4, 5)) > 0:      # vegetation classes exist: they exclude cars, wires, shade roofs
            veg_ok = (g["vmax"] - dtm) >= 2.0
            veg_rule = "vegetation classes 3/4/5"
        elif g["fr_multi"].sum() == 0:
            # This project (EPT of AZ_MaricopaPinal_1_2020) has neither vegetation classes nor return numbers (all 1/1):
            # use the ground-point share = ground-class (2) points / all non-noise points in a 3x3 window. The laser
            # reaches the ground through canopy, but not under solid roofs, carports or shade roofs (94 % of cells
            # inside OSM roofs have no ground point). Vegetation needs >= gnd_ratio; a 3x3 opening removes 1-2 m wide
            # linear targets (wires, wall edges); holes < 30 cells inside the canopy are filled.
            k = np.ones((3, 3))
            num = ndimage.convolve(g["gnd_n"].astype(np.float64), k, mode="nearest")
            den = ndimage.convolve(g["all_n"].astype(np.float64), k, mode="nearest")
            gfr = num / np.maximum(den, 1.0)
            tall = ndsm0 >= 2.0
            veg_ok = ndimage.binary_opening((gfr >= a.gnd_ratio) & tall, structure=np.ones((3, 3), bool))
            holes = ndimage.binary_fill_holes(veg_ok) & ~veg_ok
            hl, nh = ndimage.label(holes)
            hs = ndimage.sum(holes, hl, index=np.arange(1, nh + 1))
            veg_ok |= holes & (np.concatenate([[0], hs])[hl] < 30) & tall
            veg_rule = (f"ground-point share (class 2 / all, 3x3) >= {a.gnd_ratio}, opened 3x3, "
                        "holes < 30 cells filled")
        else:
            # Return numbers but no vegetation classes: use the return structure. Canopy produces later returns after
            # the first one, solid roofs, carports and shade roofs give single returns. Vegetation needs a share of
            # first returns with later returns >= multi_ratio in a 3x3 window, then a 3x3 opening removes 1-2 m wide
            # linear targets such as wires.
            k = np.ones((3, 3))
            num = ndimage.convolve(g["fr_multi"].astype(np.float64), k, mode="nearest")
            den = ndimage.convolve(g["fr_n"].astype(np.float64), k, mode="nearest")
            ratio = num / np.maximum(den, 1.0)
            veg_ok = ndimage.binary_opening((ratio >= a.multi_ratio) & (ndsm0 >= 2.0), structure=np.ones((3, 3), bool))
            veg_rule = f"multi-return ratio >= {a.multi_ratio} (3x3), opened 3x3"
        bld6 = (g["top"] == 6) & (ndsm0 >= 2.0)              # used when a building class exists (not in this project)
        bridge17 = g["top"] == 17
    else:
        dsm05, dtm05 = download_lidar(city, spec, x0, y0, x1, y1, man)

        # ---- 2. 1 m rasters ----
        dsm_raw, dtm_raw = to_1m(dsm05), to_1m(dtm05)
        dtm_nodata = float(np.isnan(dtm_raw).mean())
        dsm_nodata = float(np.isnan(dsm_raw).mean())
        dtm = fill_nan(dtm_raw)
        dsm = np.where(np.isfinite(dsm_raw), dsm_raw, dtm)      # missing DSM (water in AHN) -> ground
    tr = from_origin(x0, y1, 1.0, 1.0)

    # ---- 3. OSM layers, surface split ----
    lay = osm_layers(osm, spec["epsg"], a.bridge_halfwidth)
    bld = rasterize(lay["building"], dsm.shape, tr)
    water = rasterize(lay["water"], dsm.shape, tr) & ~bld
    bridge = rasterize(lay["bridge"], dsm.shape, tr) & ~bld
    bld_osm = bld
    if is_ept:
        # buildings / carports missing in OSM: outside OSM footprints, >= 2.5 m above ground, failing the vegetation
        # test, connected patch >= min_struct cells
        cand = (bld6 | ((dsm - dtm) >= 2.5) & ~veg_ok) & ~bld_osm & ~bridge
        cand = ndimage.binary_opening(cand, structure=np.ones((3, 3), bool))
        lab, nlab = ndimage.label(cand, structure=np.ones((3, 3), bool))
        size = ndimage.sum(cand, lab, index=np.arange(1, nlab + 1))
        bld_lidar = cand & (np.concatenate([[0], size])[lab] >= a.min_struct)
        bld = bld_osm | bld_lidar
        # Facades of tall buildings: when OSM footprint and point cloud differ by more than 1 m, wall points plus
        # ground points at the wall foot pass the ground-share test and become "trees" tens of metres tall. So cells
        # taller than max_tree_h are never vegetation, and cells within 3 m of a building where both are taller than
        # 15 m are not vegetation (they become building, DSM kept).
        if veg_ok is not None:
            nd = dsm - dtm
            tall_b = bld & (nd > 15.0)
            near = ndimage.binary_dilation(tall_b, structure=np.ones((3, 3), bool), iterations=3)
            facade = ~bld & (nd >= 2.0) & ((nd > a.max_tree_h) | (near & (nd > 15.0)))
            veg_ok = veg_ok & ~facade
            bld_facade = facade & ~bridge
            bld = bld | bld_facade
            bld_lidar = bld_lidar | bld_facade
        bridge = (bridge | bridge17) & ~bld
        water &= ~bld
    dsm_o, dem_o, cdsm_o, bld = split_surface(dsm, dtm, bld, bridge, edge_m=a.edge_m,
                                              veg_min_cells=a.veg_min_cells, veg_ok=veg_ok)
    water &= ~bld
    water &= ~bridge                                         # bridge decks are not water
    cls = np.zeros(dsm.shape, dtype=np.uint8)                # 0 ground 1 building 2 canopy 3 water 4 bridge
    cls[water] = 3
    cls[bridge] = 4
    cls[cdsm_o > 0] = 2
    cls[(dsm_o - dem_o) >= 2] = 1
    print(f"  OSM: {len(lay['building'])} buildings, {len(lay['water'])} water polygons, {len(lay['bridge'])} bridges, "
          f"{len(lay['coast'])} coastline ways;  DTM no-data {dtm_nodata:.1%}, DSM no-data {dsm_nodata:.1%}")
    if is_ept:
        print(f"  building cells: OSM {bld_osm.mean():.3f}, + LiDAR-only structures {bld_lidar.mean():.3f}; "
              f"vegetation filter: {veg_rule}")

    # ---- 4. tile statistics and selection ----
    from shapely.geometry import box
    tiles = []
    for x in range(x0, x1 - T + 1, T):
        for y in range(y0, y1 - T + 1, T):
            r, c = y1 - (y + T), x - x0
            sl = (slice(r, r + T), slice(c, c + T))
            D = dem_o[sl]
            t = dict(x=x, y=y, sl=sl, building=float(((dsm_o[sl] - D) >= 2).mean()),
                     canopy=float((cdsm_o[sl] > 0).mean()), water=float(water[sl].mean()),
                     relief=float(D.max() - D.min()),
                     coast=any(g.intersects(box(x, y, x + T, y + T)) for g in lay["coast"]),
                     footprint=float(bld_osm[sl].mean()))
            t["ok"] = bool(0.10 <= t["building"] <= 0.60 and t["relief"] <= 40 and t["water"] <= 0.2 and not t["coast"])
            tiles.append(t)
    passing = sorted((t for t in tiles if t["ok"]), key=lambda t: (t["x"], t["y"]))
    rng = np.random.default_rng(a.seed)
    if len(passing) > a.n_sites:
        passing = [passing[i] for i in sorted(rng.choice(len(passing), a.n_sites, replace=False))]
    test_idx = set(rng.choice(len(passing), min(a.n_test, len(passing)), replace=False).tolist()) if passing else set()
    chosen = {(t["x"], t["y"]): ("test" if i in test_idx else "train") for i, t in enumerate(passing)}
    print(f"  {len(tiles)} tiles, {sum(t['ok'] for t in tiles)} pass, {len(passing)} selected "
          f"({sum(v == 'test' for v in chosen.values())} test)")

    quicklook(city, spec, cls, x0, y0, x1, y1, tiles, chosen, FIGS / f"{city}_quicklook.png")

    # ---- 5. write sites + register ----
    summary, new_entries = [], {}
    registry = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    for t in passing:
        name = f"{city}_t{t['x'] - x0:04d}_{t['y'] - y0:04d}"
        role = chosen[(t["x"], t["y"])]
        row = dict(name=name, role=role, building=round(t["building"], 3), canopy=round(t["canopy"], 3),
                   water=round(t["water"], 3), relief=round(t["relief"], 1))
        summary.append(row)
        if a.no_register:
            continue
        out = SITE_DIR / name
        sj = out / "site.json"
        if out.exists() and not (sj.exists() and json.loads(sj.read_text(encoding="utf-8")).get("generator") == "citygen"):
            print(f"  SKIP {name}: folder exists and was not written by citygen")
            continue
        if name in registry and registry[name].get("kind") != "prepared":
            print(f"  SKIP {name}: name already registered by something else")
            continue
        ttr = from_origin(t["x"], t["y"] + T, 1.0, 1.0)
        sl = t["sl"]
        write_tif(out / "DSM.tif", dsm_o[sl], ttr, spec["epsg"])
        write_tif(out / "DEM.tif", dem_o[sl], ttr, spec["epsg"])
        write_tif(out / "CDSM.tif", cdsm_o[sl], ttr, spec["epsg"])
        if water[sl].any():
            write_tif(out / "water.tif", water[sl].astype(np.float32), ttr, spec["epsg"])
        elif (out / "water.tif").exists():
            (out / "water.tif").unlink()
        notes = dict(
            generator="citygen", city=city, role=role, epsg=spec["epsg"],
            window=[t["x"], t["y"], t["x"] + T, t["y"] + T], shape=[T, T],
            building_fraction=t["building"], canopy_fraction=t["canopy"], water_fraction=t["water"],
            water_cells=int(water[sl].sum()), bridge_cells=int(bridge[sl].sum()), relief_m=t["relief"],
            osm_footprint_fraction=t["footprint"],
            dtm_nodata_fraction_before_fill=float(np.isnan(dtm_raw[sl]).mean()),
            lidar=PROVIDERS[spec["provider"]]["name"], lidar_licence=PROVIDERS[spec["provider"]]["licence"],
            footprints="OpenStreetMap via Overpass API (ODbL 1.0)", epw=epw.name,
            rule=RULE_EPT if is_ept else RULE_RASTER,
            edge_m=a.edge_m, veg_min_cells=a.veg_min_cells, bridge_halfwidth_m=a.bridge_halfwidth)
        if is_ept:
            notes.update(
                lidar_project=spec["ept_project"], lidar_dates=[lidar_stats["gps_date_min"], lidar_stats["gps_date_max"]],
                points_per_m2=float(g["dens"][sl].mean()), dsm_nodata_fraction_before_fill=float(np.isnan(dsm_raw[sl]).mean()),
                lidar_only_structure_cells=int(bld_lidar[sl].sum()), vegetation_filter=veg_rule,
                min_struct_cells=a.min_struct, max_tree_h=a.max_tree_h)
        sj.write_text(json.dumps(notes, indent=1), encoding="utf-8")
        if name not in registry:
            new_entries[name] = registry_entry(spec, epw, t["x"] - x0, t["y"] - y0, t["building"], t["canopy"],
                                               t["water"], role)
    add_to_registry(city, new_entries)
    meta = dict(
        city=city, bbox_lonlat=list(bbox_ll), window=[x0, y0, x1, y1], epsg=spec["epsg"], seed=a.seed,
        tiles_total=len(tiles), tiles_passing=sum(t["ok"] for t in tiles),
        rejected=[dict(x=t["x"] - x0, y=t["y"] - y0, building=round(t["building"], 3), water=round(t["water"], 3),
                       relief=round(t["relief"], 1), coast=t["coast"]) for t in tiles if not t["ok"]],
        sites=summary)
    if is_ept:
        meta["lidar_stats"] = lidar_stats
    (DOC / f"sites_{city}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    total = write_manifest_md()
    for r in summary:
        print("  ", r)
    print(f"  registered {len(new_entries)} new sites; downloads so far {total / 1e6:.1f} MB; figure {FIGS / (city + '_quicklook.png')}")


if __name__ == "__main__":
    main()
