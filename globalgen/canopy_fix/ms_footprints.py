# -*- coding: utf-8 -*-
"""Raw Microsoft Global ML Building Footprints (not merged through Overture) rasterised to each window, used only as
"no-plant" exclusion evidence.

Why: in the Phoenix check the raw Microsoft footprints recover 26 % of carports / small structures (precision 57 %),
part of which the Overture merge drops; as an exclusion layer 57 % precision is acceptable. zoom-9 quadkey files
(GeoJSON lines, gzip) are filtered by the window's lon/lat range and rasterised (pixel-centre rule).
    python -I globalgen/canopy_fix/ms_footprints.py --plan            # only list the needed files and sizes
    python -I globalgen/canopy_fix/ms_footprints.py                   # download + write <window>/ms_fp.npz (mask uint8)
Windows = 3 validation cities, 5 test cities (canopy_fix/work/<key>) and 46 global windows (work/global/<key>).
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

C.use_own_manifest()
from struct_check import get, MS_INDEX  # noqa: E402
import gg_sources as S  # noqa: E402
from gg_common import Grid  # noqa: E402


def windows():
    out = []
    for c in C.CITIES:
        if C.CITIES[c]["split"] in ("val", "test"):
            g = C.window_grid(c)
            out.append((c, g, C.WORK / C.wkey(c, g)))
    for d in sorted((C.WORK / "global").iterdir()):
        m = json.loads(str(np.load(d / "inputs.npz", allow_pickle=False)["meta"]))
        out.append((d.name.split("_")[0], Grid(m["epsg"], *m["window"]), d))
    return out


def rows_for(grid, rows):
    ll = grid.lonlat_bbox(margin=50)
    qks = {S.quadkey(la, lo, 9) for la in (ll[1], ll[3]) for lo in (ll[0], ll[2])}
    return [r for r in rows if r["QuadKey"] in qks], ll


def size_mb(s):
    v, u = float(s[:-2]), s[-2:]
    return v * {"KB": 1e-3, "MB": 1.0, "GB": 1e3}.get(u, 1.0)


def main():
    from pyproj import Transformer
    from rasterio import features
    from shapely.geometry import box, shape
    from shapely import transform
    plan = "--plan" in sys.argv
    rows = list(csv.DictReader(get(MS_INDEX, C.DL / "ms_buildings" / "dataset-links.csv").read_text(
        encoding="utf-8").splitlines()))
    W = windows()
    need = {}
    for name, g, d in W:
        rr, _ = rows_for(g, rows)
        for r in rr:
            need[r["Url"]] = r
    tot = sum(size_mb(r["Size"]) for r in need.values())
    print(f"{len(W)} windows, {len(need)} files, {tot:.0f} MB")
    if plan:
        return
    for name, g, d in W:
        if (d / "ms_fp.npz").exists():
            continue
        rr, ll = rows_for(g, rows)
        tf = Transformer.from_crs("EPSG:4326", g.crs, always_xy=True).transform
        bb = box(g.x0, g.y0, g.x1, g.y1)
        polys = []
        for r in rr:
            f = get(r["Url"], C.DL / "ms_buildings" / f"{r['Location']}_{r['QuadKey']}_{Path(r['Url']).name}", city=name)
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        gj = json.loads(line)["geometry"]
                        ring = gj["coordinates"][0] if gj["type"] == "Polygon" else gj["coordinates"][0][0]
                        x0 = min(p[0] for p in ring)
                        if x0 > ll[2] or max(p[0] for p in ring) < ll[0]:
                            continue
                        if min(p[1] for p in ring) > ll[3] or max(p[1] for p in ring) < ll[1]:
                            continue
                        geo = shape(gj)
                    except Exception:                       # noqa: BLE001
                        continue
                    gp = transform(geo, tf, interleaved=False)
                    if gp.intersects(bb):
                        polys.append(gp)
        m = features.rasterize([(p, 1) for p in polys], out_shape=g.shape, transform=g.transform, fill=0,
                               dtype="uint8") if polys else np.zeros(g.shape, np.uint8)
        np.savez_compressed(d / "ms_fp.npz", mask=m, n=len(polys), files=json.dumps([r["Url"] for r in rr]))
        print(name, len(polys), round(float(m.mean()), 4), flush=True)


if __name__ == "__main__":
    main()
