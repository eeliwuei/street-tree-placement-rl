"""Step 1: download LiDAR surface models, colour-infrared orthophoto and OSM for one city.

    python -I scripts/s1_download.py --city amsterdam

Everything is requested at 1 m in 1 km chunks and mosaicked into work/<city>/native_*.tif (national CRS).
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CITIES, DOWNLOAD, JPEG_MAGIC, LICENCE, PNG_MAGIC, TIFF_MAGIC, WORK, fetch)  # noqa: E402

CHUNK = 1000
OVERPASS = "https://overpass-api.de/api/interpreter"


def url_for(provider, kind, x0, y0, x1, y1, epsg):
    w, h = x1 - x0, y1 - y0
    if provider == "ahn":
        if kind in ("dsm", "dtm"):
            return ("https://service.pdok.nl/rws/ahn/wcs/v1_0?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
                    f"&COVERAGEID={kind}_05m&FORMAT=image/tiff&SUBSET=x({x0},{x1})&SUBSET=y({y0},{y1})&SCALEFACTOR=0.5",
                    LICENCE["ahn"], TIFF_MAGIC, "AHN 0.5 m surface model resampled by the WCS to 1 m (SCALEFACTOR=0.5)")
        if kind == "cir":
            return ("https://service.pdok.nl/hwh/luchtfotocir/wms/v1_0?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
                    f"&LAYERS=Actueel_ortho25IR&STYLES=&CRS=EPSG:{epsg}&BBOX={x0},{y0},{x1},{y1}&WIDTH={w}&HEIGHT={h}"
                    "&FORMAT=image/png", LICENCE["pdok_cir"], PNG_MAGIC + JPEG_MAGIC,
                    "PDOK Luchtfoto CIR, layer Actueel_ortho25IR (bands NIR, R, G), rendered at 1 m")
    if provider == "ign":
        lay = dict(chm="IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
                   dtm="IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
                   cir="ORTHOIMAGERY.ORTHOPHOTOS.IRC")[kind]
        fmt = "image/png" if kind == "cir" else "image/geotiff"
        lic = LICENCE["ign"]
        note = {"chm": "IGN LiDAR HD MNH (canopy/height model = MNS - MNT) at 1 m",
                "dtm": "IGN LiDAR HD MNT (terrain) at 1 m",
                "cir": "IGN BD ORTHO IRC (bands NIR, R, G), rendered at 1 m"}[kind]
        return ("https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
                f"&LAYERS={lay}&STYLES=&CRS=EPSG:{epsg}&BBOX={x0},{y0},{x1},{y1}&WIDTH={w}&HEIGHT={h}&FORMAT={fmt}",
                lic, (PNG_MAGIC + JPEG_MAGIC) if kind == "cir" else TIFF_MAGIC, note)
    raise ValueError((provider, kind))


def mosaic(city, spec, kind):
    x0, y0, x1, y1 = spec["box"]
    nb = 3 if kind == "cir" else 1
    out = np.full((nb, y1 - y0, x1 - x0), np.nan, np.float32)
    for cx in range(x0, x1, CHUNK):
        for cy in range(y0, y1, CHUNK):
            ex, ey = min(cx + CHUNK, x1), min(cy + CHUNK, y1)
            url, lic, magic, note = url_for(spec["provider"], kind, cx, cy, ex, ey, spec["epsg"])
            ext = "img" if kind == "cir" else "tif"
            f = DOWNLOAD / city / "raster" / f"{kind}_{cx}_{cy}.{ext}"
            fetch(city, f, url, lic, magic, note=note)
            with MemoryFile(f.read_bytes()) as m, m.open() as s:
                a = s.read().astype(np.float32)[:nb]
                nd = s.nodata
            if a.shape[1:] != (ey - cy, ex - cx):
                raise RuntimeError(f"{f.name}: unexpected shape {a.shape}")
            if kind != "cir":
                bad = ~np.isfinite(a) | (a > 1e4) | (a < -1e3)
                if nd is not None:
                    bad |= a == nd
                a[bad] = np.nan
            r0, c0 = y1 - ey, cx - x0
            out[:, r0:r0 + a.shape[1], c0:c0 + a.shape[2]] = a
    tf = from_origin(x0, y1, 1.0, 1.0)
    dst = WORK / city / f"native_{kind}.tif"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst, "w", driver="GTiff", height=out.shape[1], width=out.shape[2], count=nb,
                       dtype="float32", crs=f"EPSG:{spec['epsg']}", transform=tf, compress="deflate",
                       nodata=np.nan, tiled=True) as d:
        d.write(out)
    print(kind, "nan share", float(np.isnan(out).mean()), flush=True)


def bbox_ll(spec, margin):
    from pyproj import Transformer
    x0, y0, x1, y1 = spec["box"]
    t = Transformer.from_crs(spec["epsg"], 4326, always_xy=True)
    xs, ys = t.transform([x0 - margin, x1 + margin, x0 - margin, x1 + margin],
                         [y0 - margin, y0 - margin, y1 + margin, y1 + margin])
    return min(ys), min(xs), max(ys), max(xs)            # s, w, n, e


def download_osm(city, spec):
    s, w, n, e = bbox_ll(spec, 200)
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    q_bld = ("[out:json][timeout:300];(" + f'way["building"]{b};relation["building"]["type"="multipolygon"]{b};'
             f'way["man_made"="bridge"]{b};way["bridge"]["highway"]{b};way["bridge"]["railway"]{b};' + ");out geom;")
    s, w, n, e = bbox_ll(spec, 4000)
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    q_wat = ("[out:json][timeout:300];(" + f'way["natural"="water"]{b};relation["natural"="water"]{b};'
             f'way["waterway"~"^(riverbank|dock|canal)$"]["area"!="no"]{b};relation["waterway"~"^(riverbank|dock)$"]{b};'
             f'way["landuse"~"^(basin|reservoir)$"]{b};relation["landuse"~"^(basin|reservoir)$"]{b};'
             f'way["natural"="coastline"]{b};' + ");out geom;")
    for name, q in (("buildings_bridges", q_bld), ("water", q_wat)):
        fetch(city, DOWNLOAD / city / f"osm_{name}.json", OVERPASS, LICENCE["osm"], (b"{",),
              data=urllib.parse.urlencode({"data": q}).encode(), note="Overpass query: " + q, pause=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(CITIES))
    a = ap.parse_args()
    spec = CITIES[a.city]
    kinds = dict(ahn=("dsm", "dtm", "cir"), ign=("chm", "dtm", "cir"), meta=())[spec["provider"]]
    for k in kinds:
        mosaic(a.city, spec, k)
    download_osm(a.city, spec)
    (WORK / a.city / "s1_done.json").write_text(json.dumps(dict(kinds=kinds)), encoding="utf-8")


if __name__ == "__main__":
    main()
