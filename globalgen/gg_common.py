# -*- coding: utf-8 -*-
"""Shared helpers of the global site generator (globalgen).

* every network read goes through this module so that its bytes are counted and written to
  download/manifest.jsonl (one JSON line per request: url, bytes, licence, source key, note, time)
* downloaded files are only parsed as data (raster / parquet / JSON / XML / text); nothing in
  download/ is executed
* requests carry a generic User-Agent and no personal information
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import ROOT, DATA_ROOT, data_path, resolve  # noqa: E402,F401

MULTI = ROOT / "multisite"                           # site registries (generated_sites*.json)
SITES = data_path("multisite", "sites")              # site rasters
DOWNLOAD = data_path("globalgen", "download")
UA = "Mozilla/5.0 (compatible; open-data-research-bot/0.1)"
T = 300                                              # site side (m)

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF,.tiff,.vrt")
os.environ.setdefault("GDAL_HTTP_USERAGENT", UA)
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("GDAL_CACHEMAX", "512")

# ------------------------------------------------------------------------------------------------
# sources (licence strings are the ones verified on the providers' pages; see MANIFEST.md)
# ------------------------------------------------------------------------------------------------
SOURCES = {
    "overture_buildings": dict(
        name="Overture Maps Foundation, buildings theme (type=building), release 2026-10-21.0",
        licence="ODbL 1.0 (Overture buildings theme; contains OSM, Esri Community Maps, Microsoft ML, Google Open Buildings data)",
        url="s3://overturemaps-us-west-2/release/2026-10-21.0/theme=buildings/type=building/ (anonymous AWS Open Data)"),
    "overture_water": dict(
        name="Overture Maps Foundation, base theme (type=water), release 2026-10-21.0",
        licence="ODbL 1.0 (derived from OpenStreetMap)",
        url="s3://overturemaps-us-west-2/release/2026-10-21.0/theme=base/type=water/ (anonymous AWS Open Data)"),
    "gba_lod1": dict(
        name="GlobalBuildingAtlas LoD1 (Zhu et al. 2025, ESSD 17:6647), Parquet copy on Source Cooperative",
        licence="CC BY-NC 4.0 (GBA.Polygon / GBA.LoD1, per github.com/zhu-xlab/GlobalBuildingAtlas); OSM/MS parts ODbL",
        url="https://data.source.coop/tge-labs/globalbuildingatlas-lod1/"),
    "google_temporal": dict(
        name="Google Open Buildings 2.5D Temporal v1 (building presence / height / count, 2016-2023, Global South)",
        licence="CC BY 4.0 or ODbL 1.0 (user's choice, per sites.research.google/gr/open-buildings/temporal)",
        url="https://storage.googleapis.com/open-buildings-temporal-data/v1/"),
    "ghsl_h": dict(
        name="GHSL GHS-BUILT-H R2023A, average net building height (ANBH) 2018, 100 m, Mollweide",
        licence="CC BY 4.0 (European Commission JRC, GHSL data)",
        url="https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/"),
    "meta_chm_v1": dict(
        name="Meta / WRI High Resolution Canopy Height Maps v1 (Tolan et al. 2024), ~1 m, EPSG:3857",
        licence="CC BY 4.0 (AWS Open Data registry 'dataforgood-fb-forests')",
        url="https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/"),
    "meta_chm_v2": dict(
        name="Meta Canopy Height Maps v2 (DINOv3 global CHM v2 'ml3'), ~1 m, EPSG:3857",
        licence="CC BY 4.0 (AWS Open Data registry 'dataforgood-fb-forests')",
        url="https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/"),
    "worldcover": dict(
        name="ESA WorldCover 10 m 2021 v200",
        licence="CC BY 4.0 (ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data)",
        url="https://esa-worldcover.s3.amazonaws.com/v200/2021/map/"),
    "copdem": dict(
        name="Copernicus DEM GLO-30 (DSM, TanDEM-X 2011-2015), COG on AWS Open Data",
        licence="Copernicus DEM licence (free, worldwide, incl. commercial; © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA)",
        url="https://copernicus-dem-30m.s3.amazonaws.com/"),
    "gedtm30": dict(
        name="GEDTM30 v1.2 global ensemble digital terrain model 30 m (Ho et al. 2025, OpenGeoHub), EGM2008",
        licence="CC BY 4.0 (Zenodo record 14900180)",
        url="https://s3.opengeohub.org/global/dtm/v1.2/gedtm_rf_m_30m_s_20060101_20151231_go_epsg.4326.3855_v1.2.tif"),
    "onebuilding": dict(
        name="climate.onebuilding.org TMYx EPW (typical year 2009-2023 where available)",
        licence="free download, no account (climate.onebuilding.org terms; derived from NOAA ISD)",
        url="https://climate.onebuilding.org/"),
    "koppen": dict(
        name="Beck et al. 2023 Köppen-Geiger 1 km maps V2 (1991-2020), figshare 21789074 v2",
        licence="CC BY 4.0",
        url="https://ndownloader.figshare.com/files/61012822"),
}


# ------------------------------------------------------------------------------------------------
# manifest (append-only JSON lines; thread-safe)
# ------------------------------------------------------------------------------------------------
_LOCK = threading.Lock()
MANIFEST = DOWNLOAD / "manifest.jsonl"


def log_read(source: str, url: str, nbytes: int, note: str = "", city: str = "", kind: str = "range"):
    """Record one network read. kind: 'file' (whole file stored in download/), 'range' (windowed/COG/parquet
    byte ranges, nothing stored), 'listing'."""
    row = dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), source=source, url=url, bytes=int(nbytes), kind=kind,
               note=note, city=city, licence=SOURCES.get(source, {}).get("licence", ""))
    with _LOCK:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def http_get(url: str, data: bytes | None = None, timeout=180, tries=5, headers=None) -> bytes:
    last = None
    for k in range(tries):
        try:
            h = {"User-Agent": UA}
            h.update(headers or {})
            req = urllib.request.Request(url, data=data, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:            # 404 is final; 429/5xx back off
            last = e
            if e.code in (403, 404):
                raise
            time.sleep(min(120, 10 * 2 ** k))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            time.sleep(min(60, 5 * 2 ** k))
    raise RuntimeError(f"download failed: {url[:160]} ({last})")


def fetch_file(path: Path, url: str, source: str, magic: tuple[bytes, ...] | None = None, note="", city=""):
    """Download a whole (small) file once into download/; returns the path."""
    path = Path(path)
    if path.exists():
        return path
    blob = http_get(url)
    if magic and not blob.startswith(magic):
        raise RuntimeError(f"unexpected content from {url[:160]}: {blob[:120]!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.replace(path)
    log_read(source, url, len(blob), note=note, city=city, kind="file")
    return path


# ------------------------------------------------------------------------------------------------
# counting file object for pyarrow (parquet over anonymous S3 / HTTP range requests)
# ------------------------------------------------------------------------------------------------
class CountingFile:
    """Python file-like wrapper around a pyarrow NativeFile; counts the bytes actually read."""

    def __init__(self, native):
        self.f = native
        self.n = 0
        self.closed = False

    def read(self, k=-1):
        b = self.f.read() if k is None or k < 0 else self.f.read(k)
        self.n += len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)

    def seek(self, pos, whence=0):
        return self.f.seek(pos, whence)

    def tell(self):
        return self.f.tell()

    def size(self):
        return self.f.size()

    def seekable(self):
        return True

    def readable(self):
        return True

    def writable(self):
        return False

    def close(self):
        self.closed = True
        self.f.close()


# ------------------------------------------------------------------------------------------------
# grids and windowed COG reads
# ------------------------------------------------------------------------------------------------
def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


class Grid:
    """North-up target grid: origin (x0, y1) upper-left, `res` m cells, shape (h, w), CRS EPSG code."""

    def __init__(self, epsg, x0, y0, x1, y1, res=1.0):
        from rasterio.transform import from_origin
        self.epsg, self.x0, self.y0, self.x1, self.y1, self.res = int(epsg), x0, y0, x1, y1, float(res)
        self.w, self.h = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
        self.transform = from_origin(x0, y1, res, res)
        self.crs = f"EPSG:{self.epsg}"

    @property
    def shape(self):
        return (self.h, self.w)

    def lonlat_bbox(self, margin=0.0):
        from pyproj import Transformer
        tf = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        xs = np.linspace(self.x0 - margin, self.x1 + margin, 21)
        ys = np.linspace(self.y0 - margin, self.y1 + margin, 21)
        X, Y = np.meshgrid(xs, ys)
        lon, lat = tf.transform(X.ravel(), Y.ravel())
        return float(min(lon)), float(min(lat)), float(max(lon)), float(max(lat))

    def coarse(self, res):
        return Grid(self.epsg, self.x0, self.y0, self.x1, self.y1, res)


def cog_read(url: str, grid: Grid, source: str, resampling="bilinear", band=1, margin_px=4, city="",
             note="", nodata_out=np.nan, dtype=np.float32, src_nodata=None, overview_level=None):
    """Read the part of a (remote) COG that covers `grid` and reproject it onto `grid`.

    Returns (array, info). info has the source resolution, CRS and an estimate of the bytes read
    (sum of the compressed sizes of the internal tiles that intersect the window, from the TIFF tile
    byte counts, + 64 KiB for headers). Pixels outside the source / nodata -> nodata_out."""
    import rasterio
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import Window, from_bounds
    path = url if url.startswith("/") else "/vsicurl/" + url
    opts = {}
    if overview_level is not None:
        opts["overview_level"] = overview_level
    with rasterio.open(path, **opts) as s:
        b = transform_bounds(grid.crs, s.crs, grid.x0, grid.y0, grid.x1, grid.y1, densify_pts=21)
        win = from_bounds(*b, transform=s.transform)
        c0 = max(int(np.floor(win.col_off)) - margin_px, 0)
        r0 = max(int(np.floor(win.row_off)) - margin_px, 0)
        c1 = min(int(np.ceil(win.col_off + win.width)) + margin_px, s.width)
        r1 = min(int(np.ceil(win.row_off + win.height)) + margin_px, s.height)
        if c1 <= c0 or r1 <= r0:
            raise ValueError(f"grid does not intersect {url}")
        w = Window(c0, r0, c1 - c0, r1 - r0)
        arr = s.read(band, window=w).astype(np.float64)
        nd = s.nodata if src_nodata is None else src_nodata
        valid = np.isfinite(arr)
        if nd is not None:
            valid &= arr != nd
        # byte estimate from the tile byte counts of the blocks intersecting the window
        nbytes = 65536
        try:
            bh, bw = s.block_shapes[band - 1]
            for bi in range(r0 // bh, (r1 - 1) // bh + 1):
                for bj in range(c0 // bw, (c1 - 1) // bw + 1):
                    nbytes += int(s.block_size(band, bi, bj))
        except Exception:                                # noqa: BLE001  (non-tiled sources)
            nbytes += int(arr.nbytes)
        wtr = s.window_transform(w)
        src_crs, src_res = s.crs, (abs(s.transform.a), abs(s.transform.e))
        tags = dict(s.tags())
    src = np.where(valid, arr, np.nan).astype(np.float32)
    out = np.full(grid.shape, np.nan, dtype=np.float32)
    rs = getattr(Resampling, resampling)
    reproject(source=src, destination=out, src_transform=wtr, src_crs=src_crs, dst_transform=grid.transform,
              dst_crs=grid.crs, resampling=rs, src_nodata=np.nan, dst_nodata=np.nan)
    log_read(source, url, nbytes, note=note or f"window {c0},{r0},{c1 - c0}x{r1 - r0}", city=city)
    out = np.where(np.isfinite(out), out, nodata_out).astype(dtype)
    return out, dict(src_crs=str(src_crs), src_res=src_res, bytes=nbytes, tags=tags)


def write_tif(path: Path, arr, grid: Grid, dtype="float32"):
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype=dtype, crs=grid.crs, transform=grid.transform, compress="deflate",
                       predictor=3 if dtype == "float32" else 1) as dst:
        dst.write(arr.astype(dtype), 1)


def read_tif(path: Path):
    import rasterio
    with rasterio.open(path) as s:
        return s.read(1).astype(np.float64), s.transform, s.crs


def jdump(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_js), encoding="utf-8")
    tmp.replace(path)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
