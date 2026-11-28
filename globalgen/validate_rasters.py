# -*- coding: utf-8 -*-
"""Step 2a: raster-level validation of the global-product sites against the 30 LiDAR sites
(Amsterdam AHN, Marseille IGN LiDAR HD, Phoenix USGS 3DEP; built by citygen/make_city_sites.py).

For each LiDAR city the global layers are fetched once for the SAME window and CRS as the LiDAR city
(globalgen/work/val_<city>_...), composed with several option variants, cut into the SAME 300 m tiles,
and compared pixel by pixel and building by building with the LiDAR rasters.

    python globalgen/validate_rasters.py            # all variants, all 30 sites
Writes validation/raster_metrics.csv (one row per site x variant), validation/building_errors.csv
(per building, default variant and the no-OSM-height variant), validation/raster_summary.json,
and validation/sites/<variant>/gv_<lidar site>/ (DSM/DEM/CDSM/water + site.json) for the physics step.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gg_common import SITES, T, Grid, jdump, read_tif, write_tif  # noqa: E402
import make_global_sites as M  # noqa: E402

VAL = HERE / "validation"
LIDAR_SITES = SITES
CITIES = {   # epsg, LiDAR window (from citygen/sites_<city>.json)
    "amsterdam": (28992, (119700, 486300, 121200, 487500)),
    "marseille": (2154, (893400, 6245700, 895200, 6246900)),
    "phoenix": (32612, (399600, 3701400, 401100, 3702900)),
}
NO_OSM = ["google", "gba", "ghsl", "default"]
# first-pass baseline that all non-'best' variants modify (the generator's defaults were changed to BEST afterwards)
FIRST = {"chm": "v1", "dem": "copdem_ground", "dem_sigma_m": 60.0}
BEST = {"chm": "v2", "dem": "copdem_smooth", "dem_sigma_m": 150.0}
VARIANTS = {
    # name: (options, description)
    "default": ({}, "Overture footprints; height chain OSM/Overture height > floors x 3 m > Google 2.5D > GBA > GHSL > default; Meta CHM v1; CopDEM ground filter; Overture water"),
    "chm_v2": ({"chm": "v2"}, "as default, canopy from Meta CHM v2 (DINOv3)"),
    "chm_v2_ring0": ({"chm": "v2", "bld_ring_m": 0}, "CHM v2, no 1 m building ring"),
    "chm_v2_ring2": ({"chm": "v2", "bld_ring_m": 2}, "CHM v2, 2 m building ring"),
    "chm_v2_min3": ({"chm": "v2", "veg_min_h": 3.0}, "CHM v2, canopy >= 3 m"),
    "chm_v2_min1.5": ({"chm": "v2", "veg_min_h": 1.5}, "CHM v2, canopy >= 1.5 m"),
    "chm_v2_min1": ({"chm": "v2", "veg_min_h": 1.0}, "CHM v2, canopy >= 1 m"),
    "chm_max": ({"chm": "max"}, "canopy = per-pixel max of Meta CHM v1 and v2"),
    "chm_max_best": ({"chm": "max", "dem": "copdem_smooth", "dem_sigma_m": 150.0}, "best, but canopy = max(v1, v2)"),
    "dem_ground_s100": ({"dem_sigma_m": 100.0}, "CopDEM ground filter, 100 m Gaussian"),
    "dem_ground_s150": ({"dem_sigma_m": 150.0}, "CopDEM ground filter, 150 m Gaussian"),
    "dem_ground_s250": ({"dem_sigma_m": 250.0}, "CopDEM ground filter, 250 m Gaussian"),
    "dem_smooth_s150": ({"dem": "copdem_smooth", "dem_sigma_m": 150.0}, "Gaussian-smoothed CopDEM, 150 m"),
    "h_no_osm": ({"hchain": NO_OSM}, "heights without any OSM/Overture height or floors (simulates a city without OSM heights): Google > GBA > GHSL > default"),
    "h_gba_only": ({"hchain": ["gba", "default"]}, "GBA LoD1 height only"),
    "h_ghsl_only": ({"hchain": ["ghsl", "default"]}, "GHSL ANBH 100 m only"),
    "h_default_only": ({"hchain": ["default"]}, "one constant height (median of real heights in the window, else 6 m) - lower bound"),
    "h_no_osm_open": ({"hchain": ["google", "ghsl", "default"]}, "no OSM heights and no CC BY-NC data: Google > GHSL > default"),
    "fp_gba": ({"footprints": "gba"}, "GBA polygons + GBA heights instead of Overture"),
    "fp_overture_gba": ({"footprints": "overture+gba"}, "Overture + GBA polygons not covered by Overture"),
    "dem_smooth": ({"dem": "copdem_smooth"}, "DEM = Gaussian-smoothed CopDEM (no ground filter)"),
    "dem_flat": ({"dem": "flat"}, "flat DEM"),
    "water_wc": ({"water": "worldcover"}, "water from WorldCover class 80"),
    "water_union": ({"water": "union"}, "water = Overture or WorldCover"),
    # chosen after the first pass (canopy: CHM v2 has the best IoU / low-canopy recall at the LiDAR rule's 2 m
    # threshold; terrain: smoothed CopDEM 150 m has the lowest relative DEM RMSE over the 30 sites)
    "best": (BEST, "final pipeline: default + Meta CHM v2 + CopDEM Gaussian 150 m"),
    "best_no_osm": ({**BEST, "hchain": NO_OSM}, "final pipeline without OSM/Overture heights or floors (data-poor city proxy)"),
}


def lidar_tiles(city):
    out = []
    for sj in sorted(LIDAR_SITES.glob(f"{city}_t*/site.json")):
        n = json.loads(sj.read_text(encoding="utf-8"))
        if n.get("generator") != "citygen" or n.get("city") != city:
            continue
        out.append((sj.parent.name, n))
    return out


def min4_erode(m, k):
    """TPProblem candidate rule: 'min of the 4 edge neighbours' applied k times, border = 0."""
    a = m.astype(bool)
    for _ in range(k):
        b = np.zeros_like(a)
        b[1:-1, 1:-1] = a[:-2, 1:-1] & a[2:, 1:-1] & a[1:-1, :-2] & a[1:-1, 2:]
        a = b
    return a


def plantable(dsm, dem, cdsm, water, bd_b=3):
    g = ((dsm - dem) < 2.0) & (cdsm <= 0) & ~water
    c = min4_erode(g, bd_b)
    by = int(T * 0.05)
    edge = np.zeros_like(c)
    edge[by:-by, by:-by] = True
    return c & edge


def stats_pair(a, b):
    """bias, MAE, RMSE, Pearson r of a (global) vs b (LiDAR)."""
    if a.size < 5:
        return dict(n=int(a.size), bias=np.nan, mae=np.nan, rmse=np.nan, r=np.nan)
    d = a - b
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    return dict(n=int(a.size), bias=float(d.mean()), mae=float(np.abs(d).mean()), rmse=float(np.sqrt((d ** 2).mean())),
                r=r)


def iou(a, b):
    u = (a | b).sum()
    return dict(iou=float((a & b).sum() / u) if u else np.nan,
                precision=float((a & b).sum() / a.sum()) if a.sum() else np.nan,
                recall=float((a & b).sum() / b.sum()) if b.sum() else np.nan)


def compare_tile(L, sl, lid):
    """Metrics of one 300 m tile: global layers L (window arrays, slice sl) vs LiDAR rasters lid."""
    gd, ge, gc, gw = L["dsm"][sl].astype(float), L["dem"][sl].astype(float), L["cdsm"][sl].astype(float), L["water"][sl]
    ld, le, lc, lw = lid["dsm"], lid["dem"], lid["cdsm"], lid["water"]
    gb, lb = (gd - ge) >= 2, (ld - le) >= 2
    gcan, lcan = gc > 0, lc > 0
    m = {}
    m["bld_frac_g"], m["bld_frac_l"] = float(gb.mean()), float(lb.mean())
    for k, v in iou(gb, lb).items():
        m[f"bld_{k}"] = v
    both = gb & lb
    for k, v in stats_pair((gd - ge)[both], (ld - le)[both]).items():
        m[f"bldh_px_{k}"] = v
    m["can_frac_g"], m["can_frac_l"] = float(gcan.mean()), float(lcan.mean())
    for k, v in iou(gcan, lcan).items():
        m[f"can_{k}"] = v
    bc = gcan & lcan
    for k, v in stats_pair(gc[bc], lc[bc]).items():
        m[f"canh_px_{k}"] = v
    # low vegetation (LiDAR canopy < 4 m; matters for SOLWEIG since the trunk zone of such canopy is < 1 m)
    low_l = lcan & (lc < 4.0)
    low_g = gcan & (gc < 4.0)
    m["lowcan_frac_l"], m["lowcan_frac_g"] = float(low_l.mean()), float(low_g.mean())
    m["lowcan_recall_any"] = float((low_l & gcan).sum() / low_l.sum()) if low_l.sum() else np.nan
    m["lowcan_recall_low"] = float((low_l & low_g).sum() / low_l.sum()) if low_l.sum() else np.nan
    m["lowcan_precision"] = float((low_g & lcan).sum() / low_g.sum()) if low_g.sum() else np.nan
    for k, v in stats_pair(gc[low_l & gcan], lc[low_l & gcan]).items():
        m[f"lowcanh_px_{k}"] = v
    tall_l = lcan & (lc >= 4.0)
    for k, v in stats_pair(gc[tall_l & gcan], lc[tall_l & gcan]).items():
        m[f"tallcanh_px_{k}"] = v
    m["can_on_lidar_building"] = float((gcan & lb).sum() / max(gcan.sum(), 1))   # canopy product sees roofs
    m["lidar_can_under_g_building"] = float((lcan & gb).sum() / max(lcan.sum(), 1))
    # canopy volume proxy (sum of heights) ratio
    m["can_vol_ratio"] = float(gc.sum() / max(lc.sum(), 1e-9))
    # terrain: relative DEM (tile mean removed)
    a, b = ge - ge.mean(), le - le.mean()
    m["dem_rmse_rel"] = float(np.sqrt(((a - b) ** 2).mean()))
    m["dem_offset"] = float(ge.mean() - le.mean())
    m["relief_g"], m["relief_l"] = float(ge.max() - ge.min()), float(le.max() - le.min())
    gy, gx = np.gradient(ge)
    ly, lx = np.gradient(le)
    m["slope_g_pct"] = float(np.hypot(gy, gx).mean() * 100)
    m["slope_l_pct"] = float(np.hypot(ly, lx).mean() * 100)
    # water
    m["water_frac_g"], m["water_frac_l"] = float(gw.mean()), float(lw.mean())
    for k, v in iou(gw, lw).items():
        m[f"water_{k}"] = v
    # plantable area (TreePlanter candidate rule for small trees, without the shade filter)
    pg, pl = plantable(gd, ge, gc, gw), plantable(ld, le, lc, lw)
    m["plant_frac_g"], m["plant_frac_l"] = float(pg.mean()), float(pl.mean())
    for k, v in iou(pg, pl).items():
        m[f"plant_{k}"] = v
    return m


def building_rows(L, sl, lid, site, variant):
    """Per Overture building with >= 20 pixels inside the tile: assigned height vs LiDAR (median nDSM over its
    pixels that LiDAR marks as building, needs >= 10 such pixels)."""
    ids = L["ids"][sl]
    nd = lid["dsm"] - lid["dem"]
    lb = nd >= 2
    rows = []
    u, cnt = np.unique(ids[ids > 0], return_counts=True)
    hg = L["hgt"][sl]
    sm = L["srcmap"][sl]
    for i, c in zip(u, cnt):
        if c < 20:
            continue
        pix = ids == i
        sel = pix & lb
        if sel.sum() < 10:
            rows.append(dict(site=site, variant=variant, bid=int(i), pixels=int(c), lidar_bld_share=float(sel.sum() / c),
                             h_global=float(np.median(hg[pix])), h_lidar=np.nan, source=str(sm[pix][0]).split(":")[0],
                             source_detail=str(sm[pix][0])))
            continue
        rows.append(dict(site=site, variant=variant, bid=int(i), pixels=int(c), lidar_bld_share=float(sel.sum() / c),
                         h_global=float(np.median(hg[pix])), h_lidar=float(np.median(nd[sel])),
                         source=str(sm[pix][0]).split(":")[0], source_detail=str(sm[pix][0])))
    return rows


def read_lidar(name):
    d = LIDAR_SITES / name
    dsm, tr, crs = read_tif(d / "DSM.tif")
    dem, _, _ = read_tif(d / "DEM.tif")
    cdsm, _, _ = read_tif(d / "CDSM.tif")
    cdsm[~np.isfinite(cdsm)] = 0
    water = read_tif(d / "water.tif")[0] > 0 if (d / "water.tif").exists() else np.zeros(dsm.shape, bool)
    return dict(dsm=dsm, dem=dem, cdsm=cdsm, water=water, transform=tr)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--write-sites", nargs="*", default=["best", "best_no_osm"],
                    help="variants whose tiles are written as site folders for the physics step")
    ap.add_argument("--out-name", default="", help="metrics file name (default raster_metrics.csv)")
    ap.add_argument("--best-opts", default="", help="JSON options of the 'best' variant (after the first pass)")
    a = ap.parse_args()
    variants = {k: VARIANTS[k] for k in a.variants}
    if a.best_opts:
        variants["best"] = (json.loads(a.best_opts), "best pipeline chosen from the first pass: " + a.best_opts)
    rows, brows = [], []
    for city, (epsg, win) in CITIES.items():
        grid = Grid(epsg, *win)
        raw = M.fetch_raw(f"val_{city}", grid)
        tiles = lidar_tiles(city)
        print(f"{city}: {len(tiles)} LiDAR sites")
        for vname, (opts, _desc) in variants.items():
            L = M.compose(raw, grid, opts if vname.startswith("best") else {**FIRST, **opts})
            for name, notes in tiles:
                x0, y0, x1, y1 = notes["window"]
                r, c = int(grid.y1 - y1), int(x0 - grid.x0)
                sl = (slice(r, r + T), slice(c, c + T))
                lid = read_lidar(name)
                assert abs(lid["transform"].c - x0) < 1e-6 and abs(lid["transform"].f - y1) < 1e-6, name
                m = compare_tile(L, sl, lid)
                shares = M.height_source_shares(L, sl)
                rows.append(dict(city=city, site=name, variant=vname, **m,
                                 real_height_share=round(sum(v for k, v in shares.items() if k in ("ov_height", "ov_floors")), 4),
                                 height_shares=json.dumps(shares)))
                if vname in ("default", "h_no_osm", "h_no_osm_open", "h_ghsl_only", "h_gba_only", "best"):
                    brows += building_rows(L, sl, lid, name, vname)
                if vname in a.write_sites:
                    tg = Grid(epsg, x0, y0, x1, y1)
                    out = VAL / "sites" / vname / f"gv_{name}"
                    write_tif(out / "DSM.tif", L["dsm"][sl], tg)
                    write_tif(out / "DEM.tif", L["dem"][sl], tg)
                    write_tif(out / "CDSM.tif", L["cdsm"][sl], tg)
                    if L["water"][sl].any():
                        write_tif(out / "water.tif", L["water"][sl].astype(np.float32), tg)
                    jdump(dict(generator="globalgen-validation", lidar_site=name, variant=vname, options=L["opts"],
                               window=[x0, y0, x1, y1], epsg=epsg, height_source_shares=shares), out / "site.json")
            print(f"  {vname}: done")
    VAL.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(VAL / (a.out_name or "raster_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if brows:
        with open(VAL / "building_errors.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(brows[0].keys()))
            w.writeheader()
            w.writerows(brows)
    jdump({k: dict(options=v[0] if k.startswith("best") else {**FIRST, **v[0]}, description=v[1])
           for k, v in variants.items()}, VAL / "variants.json")
    print(f"wrote {len(rows)} rows, {len(brows)} building rows")


if __name__ == "__main__":
    main()
