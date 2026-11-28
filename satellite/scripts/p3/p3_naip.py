"""Part 3 (USA): leaf-on NDVI at 1 m from NAIP 4-band imagery (USDA, public domain; Planetary Computer, anonymous).

    ${TREE_RL_PY_SAT:-python3} -I scripts/p3/p3_naip.py --city phoenix

Most recent NAIP year that covers the fetched LiDAR window (box +- 150 m); quarter-quad COGs are read as windows,
warped (average) to the city's 1 m UTM grid and mosaicked. NDVI = (NIR - R) / (NIR + R) of the 8-bit DNs (same kind of
relative NDVI as the 8-bit CIR orthophotos used for France and the Netherlands).
Output: work/p3/<city>/naip_ndvi.npy (float16, NaN outside), naip_items.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "5")
os.environ.setdefault("GDAL_HTTP_USERAGENT", "open-data-research/0.1")
import planetary_computer  # noqa: E402
import pystac_client  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from rasterio.vrt import WarpedVRT  # noqa: E402
from rasterio.enums import Resampling  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import CITIES, P3W, grid, log_download  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=[c for c, v in CITIES.items() if v["provider"] == "ept"])
    ap.add_argument("--max-year", type=int, default=0, help="only NAIP years <= this (earlier LiDAR epochs)")
    a = ap.parse_args()
    spec = CITIES[a.city]
    gx0, gy0, gx1, gy1, utm = grid(a.city)
    W, H = int(gx1 - gx0), int(gy1 - gy0)
    x0, y0, x1, y1 = spec["box"]
    x0, y0, x1, y1 = x0 - 150, y0 - 150, x1 + 150, y1 + 150
    from pyproj import Transformer
    t = Transformer.from_crs(utm, 4326, always_xy=True)
    lo, la = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = list(cat.search(collections=["naip"], bbox=[min(lo), min(la), max(lo), max(la)]).items())
    years = sorted({int(i.properties.get("naip:year", i.datetime.year)) for i in items}, reverse=True)
    if a.max_year:
        years = [y for y in years if y <= a.max_year]
    out = np.full((H, W), np.nan, np.float32)
    tf = from_origin(gx0, gy1, 1.0, 1.0)
    c0, c1, r0, r1 = int(x0 - gx0), int(x1 - gx0), int(gy1 - y1), int(gy1 - y0)
    used = []
    prev = None
    for yr in years:
        its = [i for i in items if int(i.properties.get("naip:year", i.datetime.year)) == yr]
        for it in its:
            href = planetary_computer.sign(it).assets["image"].href
            with rasterio.open(href) as s, WarpedVRT(s, crs=f"EPSG:{utm}", transform=tf, width=W, height=H,
                                                    resampling=Resampling.average, nodata=0) as v:
                win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
                r = v.read(1, window=win).astype(np.float32)
                n = v.read(4, window=win).astype(np.float32)
            with np.errstate(invalid="ignore", divide="ignore"):
                nd = np.where((r + n) > 0, (n - r) / (n + r), np.nan)
            sub = out[r0:r1, c0:c1]
            fill = np.isnan(sub) & np.isfinite(nd)
            sub[fill] = nd[fill]
            used.append(dict(id=it.id, year=yr, date=it.datetime.date().isoformat(), href=href.split("?")[0]))
            log_download(a.city, Path(href.split("?")[0]), href.split("?")[0],
                         "Public domain (USDA NAIP), served by Microsoft Planetary Computer",
                         note="NAIP window read (red, NIR), warped to 1 m", nbytes=int(r.size * 2))
        cov = float(np.isfinite(out[r0:r1, c0:c1]).mean())
        print(a.city, yr, len(its), "coverage", round(cov, 4), flush=True)
        # stop when (nearly) complete or when an older year adds nothing (e.g. the part of a box outside the USA)
        if cov > 0.995 or (prev is not None and cov - prev < 0.001):
            break
        prev = cov
    wd = P3W / a.city
    wd.mkdir(parents=True, exist_ok=True)
    np.save(wd / "naip_ndvi.npy", out.astype(np.float16))
    (wd / "naip_items.json").write_text(json.dumps(used, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
