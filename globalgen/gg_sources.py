# -*- coding: utf-8 -*-
"""Readers for the global open data products used by globalgen.

All readers take a target `Grid` (gg_common.Grid, projected CRS, metres) and return arrays on that grid
or vector features in that CRS, plus provenance. Network access is windowed wherever the provider allows
it (COG range requests, parquet row groups); every read is logged in download/manifest.jsonl.
"""
from __future__ import annotations

import json
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from gg_common import (DOWNLOAD, SOURCES, CountingFile, Grid, cog_read, fetch_file, http_get, jdump,
                       log_read)

INDEX = DOWNLOAD / "index"
OVERTURE_RELEASE = "2026-10-21.0"
OVERTURE_BUCKET = f"overturemaps-us-west-2/release/{OVERTURE_RELEASE}"


# =================================================================================================
# parquet row-group index (built once per dataset; later queries read only intersecting row groups)
# =================================================================================================
def _s3_overture():
    import pyarrow.fs as pafs
    return pafs.S3FileSystem(anonymous=True, region="us-west-2", connect_timeout=30, request_timeout=120)


def _s3_sourcecoop():
    import pyarrow.fs as pafs
    return pafs.S3FileSystem(anonymous=True, endpoint_override="data.source.coop", scheme="https",
                             connect_timeout=30, request_timeout=120)


def _rg_stats(md, names=("bbox.xmin", "bbox.xmax", "bbox.ymin", "bbox.ymax")):
    cols = {md.row_group(0).column(j).path_in_schema: j for j in range(md.row_group(0).num_columns)}
    out = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        st = {}
        for nm in names:
            s = rg.column(cols[nm]).statistics
            st[nm] = (s.min, s.max) if s is not None and s.has_min_max else (None, None)
        # row group extent: x from min(xmin) to max(xmax), y from min(ymin) to max(ymax)
        out.append([i, rg.num_rows, st["bbox.xmin"][0], st["bbox.xmax"][1], st["bbox.ymin"][0], st["bbox.ymax"][1]])
    return out


def parquet_index(key: str, fs_factory, paths: list[str], source: str, workers=8):
    """{path: [[rg, rows, xmin, xmax, ymin, ymax], ...]} cached in download/index/<key>.json."""
    import pyarrow.parquet as pq
    f = INDEX / f"{key}.json"
    idx = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    todo = [p for p in paths if p not in idx]
    if not todo:
        return idx
    fs = fs_factory()

    def one(p):
        cf = CountingFile(fs.open_input_file(p))
        md = pq.ParquetFile(cf).metadata
        st = _rg_stats(md)
        cf.close()
        return p, st, cf.n

    tot = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k, (p, st, n) in enumerate(ex.map(one, todo)):
            idx[p] = st
            tot += n
            log_read(source, "s3://" + p if not p.startswith("http") else p, n, note="parquet footer (row-group index)")
            if (k + 1) % 64 == 0:
                jdump(idx, f)
    jdump(idx, f)
    print(f"  index {key}: {len(todo)} footers, {tot / 1e6:.1f} MB")
    return idx


def parquet_query(idx, fs_factory, bbox_ll, columns, source, city="", margin=0.0):
    """Rows of all row groups whose extent intersects bbox (lon/lat), then filtered by the row bbox."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    w, s, e, n = bbox_ll
    w, s, e, n = w - margin, s - margin, e + margin, n + margin
    hits = []
    for p, rgs in idx.items():
        sel = [r[0] for r in rgs if None not in r[2:] and r[2] < e and r[3] > w and r[4] < n and r[5] > s]
        if sel:
            hits.append((p, sel))
    fs = fs_factory()
    tabs, tot = [], 0
    for p, sel in hits:
        cf = CountingFile(fs.open_input_file(p))
        pf = pq.ParquetFile(cf)
        t = pf.read_row_groups(sel, columns=columns)
        cf.close()
        tot += cf.n
        log_read(source, "s3://" + p, cf.n, note=f"{len(sel)} row groups", city=city)
        bb = t.column("bbox")
        m = pc.and_(pc.and_(pc.less(pc.struct_field(bb, "xmin"), e), pc.greater(pc.struct_field(bb, "xmax"), w)),
                    pc.and_(pc.less(pc.struct_field(bb, "ymin"), n), pc.greater(pc.struct_field(bb, "ymax"), s)))
        tabs.append(t.filter(m))
    if not tabs:
        return None, tot
    return pa.concat_tables(tabs), tot


def _list_s3(fs_factory, prefix):
    import pyarrow.fs as pafs
    fs = fs_factory()
    fi = fs.get_file_info(pafs.FileSelector(prefix, recursive=False))
    return sorted(f.path for f in fi if f.path.endswith(".parquet"))


# =================================================================================================
# buildings
# =================================================================================================
def _to_crs(geoms, epsg):
    from pyproj import Transformer
    from shapely import transform
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform
    return [transform(g, tf, interleaved=False) for g in geoms]


def overture_buildings(grid: Grid, city=""):
    """Overture buildings intersecting the grid. Returns list of dicts: geom (grid CRS), height, floors,
    height_src (dataset that provided the height property), src (footprint dataset), cls, id."""
    from shapely import wkb
    paths = _list_s3(_s3_overture, f"{OVERTURE_BUCKET}/theme=buildings/type=building")
    idx = parquet_index(f"overture_{OVERTURE_RELEASE}_buildings", _s3_overture, paths, "overture_buildings")
    t, nb = parquet_query(idx, _s3_overture, grid.lonlat_bbox(margin=50),
                          ["id", "geometry", "height", "num_floors", "min_height", "is_underground", "class",
                           "subtype", "sources", "bbox"], "overture_buildings", city=city)
    out = []
    if t is None:
        return out, nb
    geoms = _to_crs([wkb.loads(b) for b in t.column("geometry").to_pylist()], grid.epsg)
    for g, h, fl, mh, ug, cl, sub, srcs, i in zip(geoms, t.column("height").to_pylist(), t.column("num_floors").to_pylist(),
                                                  t.column("min_height").to_pylist(), t.column("is_underground").to_pylist(),
                                                  t.column("class").to_pylist(), t.column("subtype").to_pylist(),
                                                  t.column("sources").to_pylist(), t.column("id").to_pylist()):
        if ug:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            continue
        srcs = srcs or []
        main = next((s["dataset"] for s in srcs if (s.get("property") or "") in ("", "/")), srcs[0]["dataset"] if srcs else None)
        hsrc = next((s["dataset"] for s in srcs if (s.get("property") or "").startswith("/properties/height")), None)
        fsrc = next((s["dataset"] for s in srcs if (s.get("property") or "").startswith("/properties/num_floors")), None)
        out.append(dict(geom=g, height=h, floors=fl, min_height=mh, cls=cl, subtype=sub, src=main,
                        height_src=hsrc or (main if h is not None else None),
                        floors_src=fsrc or (main if fl is not None else None), id=i))
    return out, nb


GBA_PREFIX = "tge-labs/globalbuildingatlas-lod1"


def _gba_tile_names(bbox_ll):
    w, s, e, n = bbox_ll
    names = []
    for lon0 in range(int(math.floor(w / 5) * 5), int(math.floor(e / 5) * 5) + 1, 5):
        for lat0 in range(int(math.floor(s / 5) * 5), int(math.floor(n / 5) * 5) + 1, 5):
            def fx(v):
                return f"{'e' if v >= 0 else 'w'}{abs(v):03d}"

            def fy(v):
                return f"{'n' if v >= 0 else 's'}{abs(v):02d}"
            names.append(f"{GBA_PREFIX}/{fx(lon0)}_{fy(lat0 + 5)}_{fx(lon0 + 5)}_{fy(lat0)}.parquet")
    return names


def gba_buildings(grid: Grid, city=""):
    """GlobalBuildingAtlas LoD1 polygons with height (CC BY-NC 4.0). Returns list of dicts geom/height/src."""
    from shapely import wkb
    paths = _gba_tile_names(grid.lonlat_bbox(margin=50))
    import pyarrow.fs as pafs
    fs = _s3_sourcecoop()
    paths = [p for p in paths if fs.get_file_info(p).type == pafs.FileType.File]
    if not paths:
        return [], 0
    idx = parquet_index("gba_lod1", _s3_sourcecoop, paths, "gba_lod1")
    idx = {p: idx[p] for p in paths}
    t, nb = parquet_query(idx, _s3_sourcecoop, grid.lonlat_bbox(margin=50),
                          ["source", "id", "height", "var", "geometry", "bbox"], "gba_lod1", city=city)
    if t is None:
        return [], nb
    geoms = _to_crs([wkb.loads(b) for b in t.column("geometry").to_pylist()], grid.epsg)
    out = []
    for g, h, v, src in zip(geoms, t.column("height").to_pylist(), t.column("var").to_pylist(),
                            t.column("source").to_pylist()):
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty:
            continue
        out.append(dict(geom=g, height=None if h is None or h <= -998 else float(h), var=v, src=src))
    return out, nb


# ---------------- Google Open Buildings 2.5D Temporal ----------------------------------------------
GOOGLE_T = "https://storage.googleapis.com/open-buildings-temporal-data/v1"


def google_manifest_names(year=2023):
    f = INDEX / "google_temporal_manifests.json"
    if f.exists():
        names = json.loads(f.read_text(encoding="utf-8"))
    else:
        names, tok = [], None
        while True:
            u = ("https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o?prefix=v1/manifests/"
                 "&maxResults=1000&fields=items(name,size),nextPageToken" + (f"&pageToken={tok}" if tok else ""))
            b = http_get(u)
            log_read("google_temporal", u.split("&pageToken")[0], len(b), kind="listing")
            d = json.loads(b)
            names += [it["name"] for it in d.get("items", [])]
            tok = d.get("nextPageToken")
            if not tok:
                break
        jdump(names, f)
    return [n for n in names if n.endswith(f"_{year}_06_30.json")]


def google_temporal(grid: Grid, city="", year=2023):
    """Building height / presence rasters (0.5 m, 4 m effective) of the Google 2.5D Temporal dataset for
    the grid, or None when the area is not covered (the dataset covers the Global South only).
    Returns (height, presence, info) on `grid` (bilinear for both)."""
    from pyproj import Transformer
    utm = [n for n in google_manifest_names(year) if f"_EPSG_{grid.epsg}_" in n] if 32601 <= grid.epsg <= 32760 else []
    if not utm:
        return None, None, dict(covered=False, reason=f"no manifest for EPSG:{grid.epsg} {year}")
    hits = []
    for n in utm:
        f = DOWNLOAD / "google_temporal" / "manifests" / Path(n).name
        fetch_file(f, f"https://storage.googleapis.com/open-buildings-temporal-data/{n}", "google_temporal",
                   magic=(b"{",), note="tile manifest", city=city)
        m = json.loads(f.read_text(encoding="utf-8"))
        pre = m["uriPrefix"].replace("gs://open-buildings-temporal-data/", "https://storage.googleapis.com/open-buildings-temporal-data/")
        for ts in m["tilesets"]:
            for s in ts["sources"]:
                a, d = s["affineTransform"], s["dimensions"]
                x0, y1 = a["translateX"], a["translateY"]
                x1, y0 = x0 + a["scaleX"] * d["width"], y1 + a["scaleY"] * d["height"]
                if x0 < grid.x1 and x1 > grid.x0 and y0 < grid.y1 and y1 > grid.y0:
                    hits.append(pre + s["uris"][0])
    if not hits:
        return None, None, dict(covered=False, reason="no tile intersects the grid")
    hgt = np.full(grid.shape, np.nan, np.float32)
    pres = np.full(grid.shape, np.nan, np.float32)
    nb = 0
    for u in sorted(set(hits)):
        # band order per manifest: 1 fractional count, 2 height, 3 presence; missing = -99
        h, ih = cog_read(u, grid, "google_temporal", band=2, resampling="average", src_nodata=-99.0, city=city)
        p, ip = cog_read(u, grid, "google_temporal", band=3, resampling="average", src_nodata=-99.0, city=city)
        hgt = np.where(np.isnan(hgt), h, hgt)
        pres = np.where(np.isnan(pres), p, pres)
        nb += ih["bytes"] + ip["bytes"]
    return hgt, pres, dict(covered=bool(np.isfinite(hgt).mean() > 0.5), tiles=sorted(set(hits)), year=year, bytes=nb,
                           valid_fraction=float(np.isfinite(hgt).mean()))


# ---------------- GHSL built height (100 m, Mollweide tiles) ---------------------------------------
GHSL_BASE = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_H_GLOBE_R2023A/"
             "GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100/V1-0/tiles/")


def ghsl_height(grid: Grid, city=""):
    """GHS-BUILT-H ANBH 2018 (average net building height of built-up surface, m) on `grid` (nearest)."""
    from pyproj import Transformer
    tf = Transformer.from_crs(grid.crs, "ESRI:54009", always_xy=True)
    xs, ys = tf.transform([grid.x0, grid.x1, grid.x0, grid.x1], [grid.y0, grid.y0, grid.y1, grid.y1])
    # GHSL tiling: 1000 km tiles in Mollweide, column 1 starts at x = -18041000, row 1 starts at y = 9000000
    cols = sorted({int((x + 18041000) // 1000000) + 1 for x in xs})
    rows = sorted({int((9000000 - y) // 1000000) + 1 for y in ys})
    out = np.full(grid.shape, np.nan, np.float32)
    used = []
    for r in rows:
        for c in cols:
            name = f"GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R{r}_C{c}"
            z = DOWNLOAD / "ghsl" / f"{name}.zip"
            try:
                fetch_file(z, GHSL_BASE + name + ".zip", "ghsl_h", magic=(b"PK",), city=city)
            except Exception as e:                        # noqa: BLE001
                print(f"    GHSL tile {name}: {e}")
                continue
            with zipfile.ZipFile(z) as zz:
                tif = next(n for n in zz.namelist() if n.lower().endswith(".tif"))
            a, _ = cog_read(f"/vsizip/{z}/{tif}", grid, "ghsl_local", resampling="nearest", city=city,
                            note="local tile")
            out = np.where(np.isnan(out), a, out)
            used.append(name)
    return out, dict(tiles=used)


# =================================================================================================
# canopy height (Meta / WRI)
# =================================================================================================
def quadkey(lat, lon, z):
    lat = max(min(lat, 85.05112878), -85.05112878)
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    s = math.sin(math.radians(lat))
    y = int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n)
    x, y = min(max(x, 0), n - 1), min(max(y, 0), n - 1)
    q = ""
    for i in range(z, 0, -1):
        d = 0
        m = 1 << (i - 1)
        if x & m:
            d += 1
        if y & m:
            d += 2
        q += str(d)
    return q


META = {
    "v1": dict(base="https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/", z=9),
    "v2": dict(base="https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/", z=10),
}


def meta_chm(grid: Grid, version="v1", city="", dates=True):
    """Canopy height (m) on `grid` (bilinear from the ~0.6 m / 1.2 m EPSG:3857 tiles) + acquisition dates."""
    spec = META[version]
    ll = grid.lonlat_bbox(margin=20)
    qks = sorted({quadkey(la, lo, spec["z"]) for la in (ll[1], ll[3]) for lo in (ll[0], ll[2])})
    out = np.full(grid.shape, np.nan, np.float32)
    info = dict(version=version, tiles=[], dates=[], bytes=0)
    for q in qks:
        u = spec["base"] + f"chm/{q}.tif"
        try:
            a, i = cog_read(u, grid, f"meta_chm_{version}", resampling="bilinear", city=city)
        except Exception as e:                            # noqa: BLE001
            print(f"    Meta CHM {version} tile {q}: {str(e)[:120]}")
            continue
        out = np.where(np.isnan(out), a, out)
        info["tiles"].append(q)
        info["bytes"] += i["bytes"]
        info["dtype_note"] = i["tags"].get("units", "")
        # imagery acquisition dates (metadata/<qk>.geojson; v1 files are 20-80 MB, so only read when asked)
        if not dates:
            continue
        try:
            g = fetch_file(DOWNLOAD / "meta_chm" / version / f"{q}.geojson", spec["base"] + f"metadata/{q}.geojson",
                           f"meta_chm_{version}", magic=(b"{",), note="acquisition-date polygons", city=city)
            info["dates"] += _dates_in(json.loads(g.read_text(encoding="utf-8")), grid)
        except Exception as e:                            # noqa: BLE001
            info["dates_error"] = str(e)[:200]
    info["dates"] = sorted(set(info["dates"]))
    return out, info


def _dates_in(gj, grid):
    """Acquisition dates of the metadata polygons that intersect the grid."""
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely import transform
    # the metadata polygons are stored in lon/lat although the readme says EPSG:3857: detect from values
    feats = gj.get("features", [])
    try:
        c0 = feats[0]["geometry"]["coordinates"][0][0]
        src = "EPSG:4326" if abs(c0[0]) <= 180 and abs(c0[1]) <= 90 else "EPSG:3857"
    except Exception:                                     # noqa: BLE001
        src = "EPSG:4326"
    tf = Transformer.from_crs(src, grid.crs, always_xy=True).transform
    bb = box(grid.x0, grid.y0, grid.x1, grid.y1)
    out = []
    for ft in feats:
        try:
            g = transform(shape(ft["geometry"]), tf, interleaved=False)
        except Exception:                                 # noqa: BLE001
            continue
        if g.intersects(bb):
            p = ft.get("properties", {})
            for k, v in p.items():
                if "date" in k.lower() or "time" in k.lower() or "acq" in k.lower():
                    out.append(str(v))
    return out


# =================================================================================================
# land cover, terrain
# =================================================================================================
def worldcover(grid: Grid, city=""):
    """ESA WorldCover 2021 classes on `grid` (nearest)."""
    ll = grid.lonlat_bbox(margin=20)
    out = np.full(grid.shape, np.nan, np.float32)
    used = []
    for la in sorted({int(math.floor(v / 3) * 3) for v in (ll[1], ll[3])}):
        for lo in sorted({int(math.floor(v / 3) * 3) for v in (ll[0], ll[2])}):
            t = f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
            u = f"https://esa-worldcover.s3.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
            try:
                a, _ = cog_read(u, grid, "worldcover", resampling="nearest", city=city, src_nodata=0)
            except Exception as e:                        # noqa: BLE001
                print(f"    WorldCover {t}: {str(e)[:120]}")
                continue
            out = np.where(np.isnan(out), a, out)
            used.append(t)
    return out, dict(tiles=used)


def copdem(grid: Grid, city=""):
    """Copernicus DEM GLO-30 (a DSM) on `grid` (bilinear)."""
    ll = grid.lonlat_bbox(margin=20)
    out = np.full(grid.shape, np.nan, np.float32)
    used = []
    for la in sorted({int(math.floor(v)) for v in (ll[1], ll[3])}):
        for lo in sorted({int(math.floor(v)) for v in (ll[0], ll[2])}):
            ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
            nm = f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"
            u = f"https://copernicus-dem-30m.s3.amazonaws.com/{nm}/{nm}.tif"
            try:
                a, _ = cog_read(u, grid, "copdem", resampling="bilinear", city=city)
            except Exception as e:                        # noqa: BLE001
                print(f"    CopDEM {nm}: {str(e)[:120]}")
                continue
            out = np.where(np.isnan(out), a, out)
            used.append(nm)
    return out, dict(tiles=used)


def overture_water(grid: Grid, city=""):
    """Overture base/water polygons (OSM-derived) intersecting the grid: list of (geom, subtype, class)."""
    from shapely import wkb
    paths = _list_s3(_s3_overture, f"{OVERTURE_BUCKET}/theme=base/type=water")
    idx = parquet_index(f"overture_{OVERTURE_RELEASE}_water", _s3_overture, paths, "overture_water")
    t, nb = parquet_query(idx, _s3_overture, grid.lonlat_bbox(margin=50),
                          ["id", "geometry", "subtype", "class", "is_intermittent", "bbox"], "overture_water", city=city)
    out = []
    if t is None:
        return out, nb
    geoms = _to_crs([wkb.loads(b) for b in t.column("geometry").to_pylist()], grid.epsg)
    for g, st, cl in zip(geoms, t.column("subtype").to_pylist(), t.column("class").to_pylist()):
        if g.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if not g.is_valid:
            g = g.buffer(0)
        out.append(dict(geom=g, subtype=st, cls=cl))
    return out, nb


# =================================================================================================
# weather (TMYx EPW) and Köppen–Geiger
# =================================================================================================
OB_KML = ["Region1_Africa", "Region2_Asia", "Region2_Region6_Russia", "Region3_South_America", "Region4_USA",
          "Region4_Canada", "Region4_NA_CA_Caribbean", "Region5_Southwest_Pacific", "Region6_Europe"]


def onebuilding_stations():
    """[(name, lat, lon, url)] of all TMYx zip files listed in the onebuilding.org location KMLs."""
    import xml.etree.ElementTree as ET
    f = INDEX / "onebuilding_tmyx.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows = []
    for r in OB_KML:
        k = fetch_file(DOWNLOAD / "onebuilding" / f"{r}_TMYx_EPW_Processing_locations.kml",
                       f"https://climate.onebuilding.org/sources/{r}_TMYx_EPW_Processing_locations.kml",
                       "onebuilding", magic=(b"<?xml", b"<kml", b"\xef\xbb\xbf<?xml"), note="station list (KML)")
        root = ET.fromstring(k.read_bytes())
        for pm in root.iter():
            if not pm.tag.endswith("Placemark"):
                continue
            txt = " ".join((e.text or "") for e in pm.iter())
            co = next((e.text for e in pm.iter() if e.tag.endswith("coordinates")), None)
            if not co:
                continue
            lon, lat = map(float, co.strip().split(",")[:2])
            for u in re.findall(r"https?://climate\.onebuilding\.org/[^\s\"'<>]+?\.zip", txt):
                rows.append([Path(u).name, lat, lon, u])
    jdump(rows, f)
    return rows


def _hav(la1, lo1, la2, lo2):
    p = math.pi / 180
    a = math.sin((la2 - la1) * p / 2) ** 2 + math.cos(la1 * p) * math.cos(la2 * p) * math.sin((lo2 - lo1) * p / 2) ** 2
    return 12742.0 * math.asin(math.sqrt(a))


def pick_epw(lat, lon, city):
    """Nearest station with a TMYx file; prefers the 2009-2023 file, then the most recent period.
    Returns (epw path, info)."""
    st = onebuilding_stations()
    cand = []
    for name, la, lo, u in st:
        if "TMYx" not in name:
            continue
        d = _hav(lat, lon, la, lo)
        m = re.search(r"TMYx\.(\d{4})-(\d{4})", name)
        period = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        cand.append((d, name, la, lo, u, period))
    cand.sort()
    near = [c for c in cand if c[0] <= cand[0][0] + 1e-6]          # all files of the nearest station
    pick = sorted(near, key=lambda c: (c[5] != (2009, 2023), -c[5][1], -(c[5][1] - c[5][0])))[0]
    d, name, la, lo, u, period = pick
    z = fetch_file(DOWNLOAD / "epw" / name, u, "onebuilding", magic=(b"PK",), note=f"TMYx for {city}", city=city)
    epw = z.with_suffix(".epw")
    if not epw.exists():
        with zipfile.ZipFile(z) as zz:
            nm = next(n for n in zz.namelist() if n.lower().endswith(".epw"))
            epw.write_bytes(zz.read(nm))
    return epw, dict(station=name, station_lat=la, station_lon=lo, distance_km=round(d, 1), url=u,
                     period=f"{period[0]}-{period[1]}")


KG_CLASSES = ["", "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa",
              "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF"]


def koppen(lat, lon):
    """Köppen–Geiger class 1991-2020 (Beck et al. 2023, 1 km) at a point; mode of a 5 x 5 km window
    as well, because coastal cities can fall on a water / boundary pixel."""
    import rasterio
    from rasterio.windows import Window
    z = fetch_file(DOWNLOAD / "koppen" / "koppen_geiger_tif.zip", SOURCES["koppen"]["url"], "koppen", magic=(b"PK",))
    with zipfile.ZipFile(z) as zz:
        nm = [n for n in zz.namelist() if n.endswith(".tif") and "1991_2020" in n and "0p00833333" in n]
    path = f"/vsizip/{z}/{nm[0]}"
    with rasterio.open(path) as s:
        r, c = s.index(lon, lat)
        a = s.read(1, window=Window(c - 2, r - 2, 5, 5))
    v = int(a[2, 2])
    vals = a[a > 0]
    mode = int(np.bincount(vals).argmax()) if vals.size else 0
    return dict(koppen=KG_CLASSES[v] if 0 < v < len(KG_CLASSES) else "", koppen_mode5km=KG_CLASSES[mode] if mode else "",
                koppen_file=nm[0])
