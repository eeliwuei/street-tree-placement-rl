# -*- coding: utf-8 -*-
"""Small structures in Phoenix (carports, shade roofs, small buildings missing from footprints): which global data
recover them?

Truth: cells of the 10 citygen LiDAR sites of Phoenix that are building in LiDAR but outside Overture footprints
(including the 1 m outer ring), 3x3-opened, patches >= 10 cells (the "LiDAR-only structures" of the citygen rule).
Candidate sources (each with recall = share of truth structure cells covered, precision = share of candidate cells
that are LiDAR building / structure):
  * GlobalBuildingAtlas polygons (all; and the subset with 80 % outside Overture used by the gap-filling rule)
  * raw Microsoft Global ML Building Footprints (not merged through Overture; area thresholds 0 / 5 / 10 / 20 m2)
  * Google 2.5D Temporal (no coverage in the US, reported as unavailable)
  * structure output of the correction model (sprob >= threshold, opened, >= 30 cells)
    python -I globalgen/canopy_fix/struct_check.py --run unet_r34   -> results/struct_check.md / .json
(ms_footprints.py imports get() and MS_INDEX from this module.)
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

import make_global_sites as M  # noqa: E402
import validate_rasters as VR  # noqa: E402
from gg_common import Grid  # noqa: E402

MS_INDEX = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
MS_LIC = "ODbL 1.0 (Microsoft Global ML Building Footprints)"


def get(url, path, city=""):
    path = Path(path)
    if not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": C.UA})
        blob = urllib.request.urlopen(req, timeout=300).read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        C.log("ms_buildings", url, len(blob), kind="file", licence=MS_LIC, sha256=hashlib.sha256(blob).hexdigest(),
              city=city)
    return path


def ms_polygons(grid: Grid):
    """Raw Microsoft footprints (zoom-9 quadkey files, GeoJSON lines); only those intersecting the window are kept."""
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely import transform
    import gg_sources as S
    ll = grid.lonlat_bbox(margin=50)
    qks = {S.quadkey(la, lo, 9) for la in (ll[1], ll[3]) for lo in (ll[0], ll[2])}
    idx = get(MS_INDEX, C.DL / "ms_buildings" / "dataset-links.csv").read_text(encoding="utf-8").splitlines()
    rows = list(csv.DictReader(idx))
    tf = Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True).transform
    bb = box(grid.x0, grid.y0, grid.x1, grid.y1)
    out = []
    for r in rows:
        if r["QuadKey"] in qks and r["Location"] in ("UnitedStates", "United States"):
            f = get(r["Url"], C.DL / "ms_buildings" / f"{r['QuadKey']}.csv.gz")
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        g = shape(json.loads(line)["geometry"])
                    except Exception:                       # noqa: BLE001
                        continue
                    b = g.bounds
                    if b[2] < ll[0] or b[0] > ll[2] or b[3] < ll[1] or b[1] > ll[3]:
                        continue
                    gp = transform(g, tf, interleaved=False)
                    if gp.intersects(bb):
                        out.append(gp)
    return out


def comp_filter(m, k):
    from scipy import ndimage
    lab, n = ndimage.label(m, structure=np.ones((3, 3), bool))
    if n == 0:
        return m
    sz = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    return m & (np.concatenate([[0], sz])[lab] >= k)


def main():
    from rasterio import features
    from scipy import ndimage
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    a = ap.parse_args()
    epsg, win = VR.CITIES["phoenix"]
    grid = Grid(epsg, *win)
    z = np.load(C.GG_WORK / M.window_key("val_phoenix", grid) / "raw.npz", allow_pickle=False)
    raw = {k: z[k] for k in z.files if k != "meta"}
    raw["meta"] = json.loads(str(z["meta"]))
    ov = raw["ov_id"] > 0
    ovd = ndimage.binary_dilation(ov, structure=np.ones((3, 3), bool), iterations=1)
    lb = np.zeros(grid.shape, bool)
    valid = np.zeros(grid.shape, bool)
    for name, notes in VR.lidar_tiles("phoenix"):
        x0, y0, x1, y1 = notes["window"]
        r, c = int(grid.y1 - y1), int(x0 - grid.x0)
        lid = VR.read_lidar(name)
        lb[r:r + 300, c:c + 300] = (lid["dsm"] - lid["dem"]) >= 2
        valid[r:r + 300, c:c + 300] = True
    S_true = comp_filter(ndimage.binary_opening(lb & ~ovd & valid, structure=np.ones((3, 3), bool)), 10)
    res = dict(valid_cells=int(valid.sum()), lidar_building_cells=int((lb & valid).sum()),
               lidar_only_struct_cells=int(S_true.sum()),
               lidar_only_share_of_lidar_buildings=float(S_true.sum() / max((lb & valid).sum(), 1)),
               google_2p5d="not available (Google Open Buildings 2.5D Temporal covers the Global South only)")
    cands = {}
    gid = raw["gba_id"]
    cands["GBA polygons (all)"] = gid > 0
    tot = np.bincount(gid.ravel(), minlength=gid.max() + 1)
    outc = np.bincount(gid[(gid > 0) & ~ov].ravel(), minlength=gid.max() + 1)
    keep = outc >= 0.8 * np.maximum(tot, 1)
    keep[0] = False
    cands["GBA polygons >= 80 % outside Overture (gap-fill rule)"] = keep[gid]
    try:
        polys = ms_polygons(grid)
        res["ms_polygons_in_window"] = len(polys)
        for amin in (0, 5, 10, 20, 30):
            sel = [p for p in polys if p.area >= amin]
            m = features.rasterize([(p, 1) for p in sel], out_shape=grid.shape, transform=grid.transform, fill=0,
                                   dtype="uint8").astype(bool) if sel else np.zeros(grid.shape, bool)
            cands[f"Microsoft ML footprints raw, area >= {amin} m2"] = m
    except Exception as e:                                  # noqa: BLE001
        res["ms_error"] = repr(e)[:300]
    pf = C.RUNS / a.run / "pred_phoenix.npz"
    if pf.exists():
        p = np.load(pf)
        if "sprob" in p.files:
            for t in (0.3, 0.5, 0.7):
                sp = (p["sprob"].astype(np.float32) >= t) & ~ov
                sp = comp_filter(ndimage.binary_opening(sp, structure=np.ones((3, 3), bool)), 30)
                cands[f"model structure head, p >= {t}"] = sp
    rows = []
    for k, m in cands.items():
        m = m & valid & ~ov
        rows.append(dict(source=k, cand_cells=int(m.sum()), recall=float((m & S_true).sum() / max(S_true.sum(), 1)),
                         precision_struct=float((m & S_true).sum() / max(m.sum(), 1)),
                         precision_any_lidar_building=float((m & lb).sum() / max(m.sum(), 1))))
    res["candidates"] = rows
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"struct_check_{a.run}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    L = [f"LiDAR-only structures (Phoenix, 10 sites): {res['lidar_only_struct_cells']} cells = "
         f"{res['lidar_only_share_of_lidar_buildings']:.3f} of LiDAR building cells", "",
         "| source | candidate cells (outside Overture) | recall of LiDAR-only structures | precision (structures) | precision (any LiDAR building) |",
         "|---|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['source']} | {r['cand_cells']} | {r['recall']:.3f} | {r['precision_struct']:.3f} | "
                 f"{r['precision_any_lidar_building']:.3f} |")
    (C.OUT / f"struct_check_{a.run}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
