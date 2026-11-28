# -*- coding: utf-8 -*-
"""Global site generator: 300 m x 300 m, 1 m benchmark sites for any city from global open data only.

    python globalgen/make_global_sites.py --city lagos --lat 6.4541 --lon 3.3947
    ... --extent-m 1500 --n-sites 10 --n-test 2 --seed 42 [--heldout-city] [--koppen-expected Aw]

Output (same layout and site.json fields as citygen/make_city_sites.py, plus provenance):
    multisite/sites/g_<city>_tXXXX_YYYY/{DSM.tif, DEM.tif, CDSM.tif, [water.tif], site.json}
    multisite/generated_sites_global.json      (new registry; the existing generated_sites.json is not touched)
    globalgen/figs/<city>.png                   quick-look
    globalgen/cities/<city>.json                window statistics, rejected tiles, provenance

Layers (sources and fallbacks: see README.md / MANIFEST.md; every choice below was validated in
VALIDATION.md against the LiDAR sites of Amsterdam, Marseille and Phoenix):
  buildings  footprints: Overture Maps buildings (OSM + Microsoft + Google + Esri), pixel-centre rasterised
             height chain per building (first available): Overture `height` -> Overture `num_floors` x 3 m
             -> Google 2.5D Temporal 2023 (Global South) -> GlobalBuildingAtlas LoD1 -> GHSL ANBH 100 m -> default
  canopy     Meta/WRI canopy height map (v1 or v2), bilinear to 1 m, >= 2 m, off buildings (+1 m ring) and water,
             patches < 4 cells removed (as citygen), taller than 30 m removed
  terrain    Copernicus GLO-30 (a DSM) -> ground-filtered smooth surface (buildings / canopy / positive outliers
             removed, Gaussian interpolation) -> bilinear 1 m
  water      Overture water polygons (OSM) [+ ESA WorldCover class 80]; coast = Overture subtype 'ocean'
  weather    nearest climate.onebuilding.org TMYx EPW
The DSM is DEM + building height inside footprints, DEM elsewhere (flat LoD1 roofs).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gg_common import DATA_ROOT, MULTI, SITES, T, Grid, data_path, jdump, utm_epsg, write_tif  # noqa: E402
import gg_sources as S  # noqa: E402

SITE_DIR = SITES
REGISTRY = MULTI / "generated_sites_global.json"
WORK = data_path("globalgen", "work")
CF_GLOBAL = data_path("globalgen", "canopy_fix", "work", "global")   # corrected canopy / noplant per window
FIGS = HERE / "figs"
CITYDOC = HERE / "cities"
FLOOR_H = 3.0
RAW_VERSION = 3

DEFAULT_OPTS = dict(
    footprints="overture",                 # overture | gba | overture+gba (add GBA polygons not covered by Overture)
    hchain=["ov_height", "ov_floors", "google", "gba", "ghsl", "default"],
    chm="v2",                              # v1 | v2   (v2 chosen in VALIDATION.md)
    veg_min_h=2.0, veg_min_cells=4, bld_ring_m=1, max_tree_h=30.0,
    dem="copdem_smooth",                   # copdem_ground | copdem_smooth | flat  (smooth chosen in VALIDATION.md)
    dem_sigma_m=150.0,                     # Gaussian scale (m) of the smoothing / ground interpolation
    water="overture",                      # overture | worldcover | union
    min_bld_h=0.0,                         # buildings below this height are dropped (0 = keep all)
    # gap filling from Google 2.5D presence where footprints are missing (Global South only; see VALIDATION.md):
    gfill="auto",                          # auto | off | on
    gfill_tau=0.5, gfill_far_m=3, gfill_min_area=25, gfill_auto_ratio=0.15,
    # canopy source (2026-11-18, canopy_fix/): "meta" = Meta CHM (option chm above, the original pipeline);
    # "corrected" = learned correction model (canopy_fix/RESULTS.md): canopy = model probability >= its validation
    # threshold, height = model height (>= veg_min_h); same building ring / water / 30 m / patch rules as "meta".
    # The DEM still uses the Meta CHM (only the canopy layer changes). raw must carry cc_prob, cc_h, cc_thr.
    canopy="meta",
    cc_struct=False,                       # also add predicted small structures (carports, shade roofs) as buildings
    cc_struct_thr=0.5, cc_struct_min_cells=30, cc_struct_h=3.5,
)
PREFIX = "g"                               # site-name prefix; "g2" for the corrected-canopy set (--prefix)


# =================================================================================================
# 1. raw layers of a window (cached in work/<key>/)
# =================================================================================================
def window_key(city, g: Grid):
    return f"{city}_{g.epsg}_{int(g.x0)}_{int(g.y0)}_{int(g.x1)}_{int(g.y1)}"


def rasterize_ids(geoms, grid: Grid):
    """int32 raster of (index + 1) of the polygons (pixel centre rule); smaller polygons drawn last (on top)."""
    from rasterio import features
    if not geoms:
        return np.zeros(grid.shape, np.int32)
    order = sorted(range(len(geoms)), key=lambda i: -geoms[i].area)
    shapes = [(geoms[i], i + 1) for i in order]
    return features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0,
                              all_touched=False, dtype="int32")


def fetch_raw(city, grid: Grid, need_gba=True, need_google=True, need_v2=True, log=print):
    """Download / read every product for the window once; returns dict of arrays + attribute tables."""
    d = WORK / window_key(city, grid)
    f = d / "raw.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        raw = {k: z[k] for k in z.files if k != "meta"}
        raw["meta"] = json.loads(str(z["meta"]))
        if raw["meta"].get("raw_version") == RAW_VERSION:
            return raw
    t0 = time.time()
    meta = dict(raw_version=RAW_VERSION, city=city, epsg=grid.epsg, window=[grid.x0, grid.y0, grid.x1, grid.y1])
    # --- buildings (Overture) ---
    bl, nb = S.overture_buildings(grid, city)
    ov_id = rasterize_ids([b["geom"] for b in bl], grid)
    meta["overture"] = dict(n=len(bl), bytes=nb)
    attrs = [dict(h=b["height"], fl=b["floors"], hs=b["height_src"], fs=b["floors_src"], src=b["src"], cls=b["cls"],
                  area=round(b["geom"].area, 1)) for b in bl]
    log(f"  overture buildings {len(bl)} ({nb / 1e6:.1f} MB) {time.time() - t0:.0f}s")
    # --- GBA ---
    gba_h = np.full(grid.shape, np.nan, np.float32)
    gba_id = np.zeros(grid.shape, np.int32)
    gattrs = []
    if need_gba:
        try:
            gb, nbg = S.gba_buildings(grid, city)
            gba_id = rasterize_ids([b["geom"] for b in gb], grid)
            hv = np.array([np.nan] + [b["height"] if b["height"] is not None else np.nan for b in gb], np.float32)
            gba_h = hv[gba_id]
            gattrs = [dict(h=b["height"], src=b["src"], area=round(b["geom"].area, 1)) for b in gb]
            meta["gba"] = dict(n=len(gb), bytes=nbg)
            log(f"  GBA buildings {len(gb)} ({nbg / 1e6:.1f} MB) {time.time() - t0:.0f}s")
        except Exception as e:                            # noqa: BLE001
            meta["gba"] = dict(error=str(e)[:300])
            log(f"  GBA failed: {e}")
    # --- Google 2.5D temporal ---
    gh = gp = np.full(grid.shape, np.nan, np.float32)
    if need_google:
        try:
            h_, p_, gi = S.google_temporal(grid, city)
            meta["google"] = gi
            if h_ is not None:
                gh, gp = h_, p_
            log(f"  Google 2.5D: {gi.get('covered')} {gi.get('reason', '')} {time.time() - t0:.0f}s")
        except Exception as e:                            # noqa: BLE001
            meta["google"] = dict(covered=False, error=str(e)[:300])
            log(f"  Google 2.5D failed: {e}")
    # --- GHSL ---
    try:
        ghsl, gi = S.ghsl_height(grid, city)
        meta["ghsl"] = gi
    except Exception as e:                                # noqa: BLE001
        ghsl = np.full(grid.shape, np.nan, np.float32)
        meta["ghsl"] = dict(error=str(e)[:300])
    # --- canopy ---
    chm1, i1 = S.meta_chm(grid, "v1", city, dates=city.startswith("val_"))   # v1 kept for comparison only
    meta["chm_v1"] = i1
    if need_v2:
        chm2, i2 = S.meta_chm(grid, "v2", city)
        meta["chm_v2"] = i2
    else:
        chm2 = np.full(grid.shape, np.nan, np.float32)
    log(f"  CHM v1 {np.isfinite(chm1).mean():.3f} valid, v2 {np.isfinite(chm2).mean():.3f} valid {time.time() - t0:.0f}s")
    # --- land cover, terrain, water ---
    wc, wi = S.worldcover(grid, city)
    meta["worldcover"] = wi
    cg = grid.coarse(10.0)
    cop10, ci = S.copdem(cg, city)
    meta["copdem"] = ci
    wl, nw = S.overture_water(grid, city)
    from rasterio import features
    wpoly = [w["geom"] for w in wl]
    ow = features.rasterize([(g, 1) for g in wpoly], out_shape=grid.shape, transform=grid.transform, fill=0,
                            dtype="uint8") if wpoly else np.zeros(grid.shape, np.uint8)
    ocean = [w["geom"] for w in wl if (w["subtype"] == "ocean" or w["cls"] in ("ocean", "sea", "bay", "strait"))]
    ocean_m = features.rasterize([(g, 1) for g in ocean], out_shape=grid.shape, transform=grid.transform, fill=0,
                                 dtype="uint8") if ocean else np.zeros(grid.shape, np.uint8)
    meta["overture_water"] = dict(n=len(wl), bytes=nw, subtypes=sorted({str(w["subtype"]) for w in wl}),
                                  classes=sorted({str(w["cls"]) for w in wl}), ocean_polygons=len(ocean))
    log(f"  water {len(wl)} polygons ({len(ocean)} ocean); {time.time() - t0:.0f}s")
    meta["attrs"] = attrs
    meta["gba_attrs"] = gattrs
    meta["fetch_seconds"] = round(time.time() - t0, 1)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "raw.tmp.npz"
    np.savez_compressed(tmp, ov_id=ov_id, gba_id=gba_id, gba_h=gba_h, google_h=gh, google_p=gp, ghsl=ghsl,
                        chm_v1=chm1, chm_v2=chm2, wc=wc, cop10=cop10, ov_water=ow, ocean=ocean_m,
                        meta=json.dumps(meta, default=str))
    tmp.replace(f)
    raw = dict(ov_id=ov_id, gba_id=gba_id, gba_h=gba_h, google_h=gh, google_p=gp, ghsl=ghsl, chm_v1=chm1, chm_v2=chm2,
               wc=wc, cop10=cop10, ov_water=ow, ocean=ocean_m, meta=json.loads(json.dumps(meta, default=str)))
    return raw


# =================================================================================================
# 2. composition: raw layers -> DSM / DEM / CDSM / water
# =================================================================================================
def _per_building_median(ids, vals, n, valid=None):
    """median of vals over the pixels of each id (1..n); NaN where none."""
    m = (ids > 0) & np.isfinite(vals)
    if valid is not None:
        m &= valid
    out = np.full(n + 1, np.nan)
    if not m.any():
        return out
    ii, vv = ids[m], vals[m]
    o = np.lexsort((vv, ii))
    ii, vv = ii[o], vv[o]
    starts = np.r_[0, np.nonzero(np.diff(ii))[0] + 1]
    ends = np.r_[starts[1:], len(ii)]
    for s, e in zip(starts, ends):
        out[ii[s]] = vv[(s + e - 1) // 2] if (e - s) % 2 else 0.5 * (vv[(s + e) // 2 - 1] + vv[(s + e) // 2])
    return out


def building_heights(raw, opts):
    """Per-building height (index 1..n) and source label, following the fallback chain."""
    attrs = raw["meta"]["attrs"]
    n = len(attrs)
    ids = raw["ov_id"]
    med = {}
    if "google" in opts["hchain"]:
        med["google"] = _per_building_median(ids, raw["google_h"], n, valid=raw["google_h"] > 0)
    if "gba" in opts["hchain"]:
        med["gba"] = _per_building_median(ids, raw["gba_h"], n, valid=raw["gba_h"] > 0)
    if "ghsl" in opts["hchain"]:
        med["ghsl"] = _per_building_median(ids, raw["ghsl"], n, valid=raw["ghsl"] > 0)
    H = np.full(n + 1, np.nan)
    src = np.array([""] * (n + 1), dtype=object)
    for i, a in enumerate(attrs, start=1):
        for step in opts["hchain"]:
            v = None
            if step == "ov_height" and a["h"] is not None and a["h"] > 0:
                v = float(a["h"])
                lab = f"ov_height:{a['hs']}"
            elif step == "ov_floors" and a["fl"] is not None and a["fl"] > 0:
                v = FLOOR_H * float(a["fl"])
                lab = f"ov_floors:{a['fs']}"
            elif step in med and np.isfinite(med[step][i]):
                v = float(med[step][i])
                lab = step
            elif step == "default":
                v = None
                lab = "default"
                src[i] = lab
                break
            if v is not None:
                H[i], src[i] = v, lab
                break
    # default: median of buildings that got a height from a real source, else 6 m
    real = np.isfinite(H[1:])
    dflt = float(np.median(H[1:][real])) if real.sum() >= 20 else 6.0
    H[(src == "default") | ~np.isfinite(H)] = dflt
    src[1:][src[1:] == ""] = "default"
    return H, src, dflt


def ground_dem(raw, grid: Grid, mode, bld=None, chm=None, sigma_m=60.0):
    """Bare-earth DEM on the 1 m grid from Copernicus GLO-30 (10 m resampled copy in raw['cop10'])."""
    from scipy import ndimage
    cop = raw["cop10"].astype(np.float64)
    if not np.isfinite(cop).any():
        raise RuntimeError("no Copernicus DEM data")
    cop = np.where(np.isfinite(cop), cop, np.nanmedian(cop))
    h, w = cop.shape
    if mode == "flat":
        dem10 = np.full_like(cop, np.nanpercentile(cop, 10))
    elif mode == "copdem_smooth":
        dem10 = ndimage.gaussian_filter(cop, sigma_m / 10.0, mode="nearest")
    else:   # copdem_ground
        # 10 m cells with any building or >30 % canopy within 30 m are not ground (radar returns from roofs/crowns)
        b10 = bld.reshape(h, 10, w, 10).mean(axis=(1, 3))
        c10 = (chm >= 2).reshape(h, 10, w, 10).mean(axis=(1, 3))
        cand = (ndimage.maximum_filter(b10, size=5) < 0.02) & (ndimage.uniform_filter(c10, size=3) < 0.3)
        if cand.mean() < 0.05:                       # very dense: fall back to the lowest 20 % per 100 m block
            cand = cop <= ndimage.percentile_filter(cop, 20, size=11)
        sig = sigma_m / 10.0                        # Gaussian scale in 10 m cells
        for _ in range(4):
            wsum = ndimage.gaussian_filter(cand.astype(float), sig, mode="nearest")
            zsum = ndimage.gaussian_filter(np.where(cand, cop, 0.0), sig, mode="nearest")
            surf = np.where(wsum > 1e-3, zsum / np.maximum(wsum, 1e-9), np.nan)
            if np.isnan(surf).any():
                idx = ndimage.distance_transform_edt(np.isnan(surf), return_distances=False, return_indices=True)
                surf = surf[idx[0], idx[1]]
            cand = cand & (cop - surf < 1.5)        # drop positive outliers (residual roofs / crowns)
        dem10 = surf
    # bilinear 10 m -> 1 m
    from rasterio.warp import Resampling, reproject
    out = np.zeros(grid.shape, np.float32)
    reproject(dem10.astype(np.float32), out, src_transform=grid.coarse(10.0).transform, src_crs=grid.crs,
              dst_transform=grid.transform, dst_crs=grid.crs, resampling=Resampling.bilinear)
    return out.astype(np.float64)


def compose(raw, grid: Grid, opts=None):
    from scipy import ndimage
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    ids = raw["ov_id"].copy()
    # stadium polygons mapped as one filled outline (pitch included) become a solid 10-40 m block: drop them
    # unless the rasterised polygon encloses a hole (then only the stands are mapped). See VALIDATION.md.
    dropped = []
    for i, at in enumerate(raw["meta"]["attrs"], start=1):
        if at.get("cls") == "stadium":
            m = ids == i
            if m.sum() and ndimage.binary_fill_holes(m).sum() <= 1.05 * m.sum():
                ids[m] = 0
                dropped.append(dict(id=i, area_m2=at.get("area")))
    H, src, dflt = building_heights(raw, o)
    hgt = np.where(ids > 0, H[ids], 0.0)
    srcmap = src[ids]
    if o["footprints"] == "gba":
        ids = raw["gba_id"].copy()
        g = raw["gba_h"].astype(np.float64)
        fill = _per_building_median(ids, raw["ghsl"], ids.max(), valid=raw["ghsl"] > 0)
        hgt = np.where(ids > 0, np.where(np.isfinite(g) & (g > 0), g, fill[ids]), 0.0)
        hgt = np.where((ids > 0) & ~np.isfinite(hgt), dflt, hgt)
        srcmap = np.where(ids > 0, "gba", "")
    elif o["footprints"] == "overture+gba":
        add = (raw["gba_id"] > 0) & (ids == 0)
        # only GBA polygons with >= 80 % of their pixels outside Overture footprints
        gid = raw["gba_id"]
        tot = np.bincount(gid.ravel(), minlength=gid.max() + 1)
        out_ = np.bincount(gid[add].ravel(), minlength=gid.max() + 1)
        keep = (out_ >= 0.8 * np.maximum(tot, 1))
        keep[0] = False
        add &= keep[gid]
        g = raw["gba_h"].astype(np.float64)
        hgt = np.where(add, np.where(np.isfinite(g) & (g > 0), g, dflt), hgt)
        srcmap = np.where(add, "gba_added", srcmap)
        ids = np.where(add, -gid, ids)
    # ---- gap filling with Google 2.5D building presence ----
    # candidate = presence >= tau and Google height >= 2 m (3x3 opened), more than gfill_far_m from any footprint;
    # applied when the candidate area exceeds gfill_auto_ratio x footprint area in the window (in well-mapped
    # cities it is 1.4-12 %: Sao Paulo, Mexico City, Singapore, Bangkok, Santiago, Johannesburg; Cairo 99 %).
    gfill = dict(applied=False)
    gcand = None
    gp, gh = raw["google_p"], raw["google_h"]
    if o["gfill"] != "off" and np.isfinite(gp).mean() > 0.9:
        cand = (np.nan_to_num(gp) >= o["gfill_tau"]) & (np.nan_to_num(gh) >= 2.0)
        cand = ndimage.binary_opening(cand, structure=np.ones((3, 3), bool))
        fp = ids != 0
        far = ~ndimage.binary_dilation(fp, structure=np.ones((3, 3), bool), iterations=int(o["gfill_far_m"])) \
            if fp.any() else np.ones(fp.shape, bool)
        cand &= far
        lab, nl = ndimage.label(cand, structure=np.ones((3, 3), bool))
        size = ndimage.sum(cand, lab, index=np.arange(1, nl + 1))
        keep = np.concatenate([[False], size >= o["gfill_min_area"]])
        cand = keep[lab]
        gcand = cand.copy()
        ratio = float(cand.sum() / max(fp.sum(), 1))
        gfill.update(ratio=round(ratio, 4), components=int(keep.sum()))
        if o["gfill"] == "on" or (o["gfill"] == "auto" and ratio > o["gfill_auto_ratio"]):
            med = _per_building_median(np.where(cand, lab, 0), gh.astype(np.float64), nl, valid=np.nan_to_num(gh) >= 2.0)
            hfill = np.where(cand, med[lab], 0.0)
            hfill = np.where(np.isfinite(hfill), hfill, 0.0)
            add = cand & (hfill >= 2.0)
            hgt = np.where(add, hfill, hgt)
            srcmap = np.where(add, "google_fill", srcmap)
            ids = np.where(add, -(lab + 10_000_000), ids)
            gfill.update(applied=True, source="google_presence", added_cells=int(add.sum()))
    elif o["gfill"] != "off" and o["footprints"] == "overture" and (raw["gba_id"] > 0).any():
        # no Google 2.5D coverage: the same gap test with GlobalBuildingAtlas polygons (>= 80 % of their pixels
        # outside Overture footprints; GBA height, CC BY-NC); applied when they add > gfill_auto_ratio of the
        # footprint area (only Baghdad in the city set; Tehran 0.14, others <= 0.09)
        gid = raw["gba_id"]
        out_ = (gid > 0) & (ids == 0)
        tot = np.bincount(gid.ravel(), minlength=gid.max() + 1)
        outc = np.bincount(gid[out_].ravel(), minlength=gid.max() + 1)
        keep = outc >= 0.8 * np.maximum(tot, 1)
        keep[0] = False
        add = out_ & keep[gid]
        g = raw["gba_h"].astype(np.float64)
        ratio = float(add.sum() / max((ids != 0).sum(), 1))
        gfill.update(source_checked="gba_polygons", ratio=round(ratio, 4))
        if o["gfill"] == "on" or ratio > o["gfill_auto_ratio"]:
            hadd = np.where(np.isfinite(g) & (g > 0), g, dflt)
            hgt = np.where(add, hadd, hgt)
            srcmap = np.where(add, "gba_added", srcmap)
            ids = np.where(add, -gid, ids)
            gfill.update(applied=True, source="gba_polygons", added_cells=int(add.sum()))
    bld = (ids != 0) & (hgt >= max(o["min_bld_h"], 1e-6))
    struct_added = 0
    if o["canopy"] == "corrected" and o["cc_struct"] and "cc_sprob" in raw:
        # predicted LiDAR-only structures (carports, shade roofs, small buildings missing from the footprints)
        sp = (np.nan_to_num(raw["cc_sprob"].astype(np.float64)) >= o["cc_struct_thr"]) & ~bld & ~(raw["ov_water"] > 0)
        sp = ndimage.binary_opening(sp, structure=np.ones((3, 3), bool))
        lab_s, nls = ndimage.label(sp, structure=np.ones((3, 3), bool))
        if nls:
            sz = ndimage.sum(sp, lab_s, index=np.arange(1, nls + 1))
            sp &= np.concatenate([[0], sz])[lab_s] >= o["cc_struct_min_cells"]
            hgt = np.where(sp, o["cc_struct_h"], hgt)
            srcmap = np.where(sp, "predicted_structure", srcmap)
            ids = np.where(sp, -(lab_s + 20_000_000), ids)
            bld = bld | sp
            struct_added = int(sp.sum())
    if o["chm"] == "max":                       # per-pixel maximum of v1 and v2 (union of detections)
        chm = np.fmax(raw["chm_v1"], raw["chm_v2"]).astype(np.float64)
    else:
        chm = raw[f"chm_{o['chm']}"].astype(np.float64)
    chm = np.where(np.isfinite(chm), chm, 0.0)
    dem = ground_dem(raw, grid, o["dem"], bld=bld, chm=chm, sigma_m=o["dem_sigma_m"])
    # water
    wc80 = raw["wc"] == 80
    ow = raw["ov_water"] > 0
    water = {"overture": ow, "worldcover": wc80, "union": ow | wc80}[o["water"]] & ~bld
    # canopy
    ring = ndimage.binary_dilation(bld, structure=np.ones((3, 3), bool), iterations=int(o["bld_ring_m"])) \
        if o["bld_ring_m"] > 0 else bld
    if o["canopy"] == "corrected":
        if "cc_prob" not in raw:
            raise RuntimeError("canopy=corrected needs raw['cc_prob'] / raw['cc_h'] (see load_corrected)")
        ch = np.maximum(np.nan_to_num(raw["cc_h"].astype(np.float64)), o["veg_min_h"])
        veg = (np.nan_to_num(raw["cc_prob"].astype(np.float64)) >= float(raw["cc_thr"])) & ~ring & ~water \
            & (ch <= o["max_tree_h"])
        chm = ch                                   # canopy heights below come from the model
    else:
        veg = (chm >= o["veg_min_h"]) & ~ring & ~water & (chm <= o["max_tree_h"])
    if o["veg_min_cells"] > 1:
        lab, nl = ndimage.label(veg, structure=np.ones((3, 3), bool))
        size = ndimage.sum(veg, lab, index=np.arange(1, nl + 1))
        veg &= np.concatenate([[0], size])[lab] >= o["veg_min_cells"]
    dsm = np.where(bld, dem + hgt, dem)
    cdsm = np.where(veg, chm, 0.0)
    return dict(dsm=dsm.astype(np.float32), dem=dem.astype(np.float32), cdsm=cdsm.astype(np.float32),
                water=water, bld=bld, hgt=hgt, srcmap=srcmap, ocean=raw["ocean"] > 0, ids=ids, opts=o,
                default_height=dflt, wc=raw["wc"], dropped_stadiums=dropped, google_p=raw["google_p"], gfill=gfill, gcand=gcand,
                struct_added=struct_added)


# =================================================================================================
# 3. tiles, sites, registry
# =================================================================================================
def tile_stats(L, grid: Grid):
    tiles = []
    for x in range(int(grid.x0), int(grid.x1) - T + 1, T):
        for y in range(int(grid.y0), int(grid.y1) - T + 1, T):
            r, c = int(grid.y1 - (y + T)), int(x - grid.x0)
            sl = (slice(r, r + T), slice(c, c + T))
            D = L["dem"][sl]
            src = L["srcmap"][sl][L["bld"][sl]]
            real = np.isin(np.array([s.split(":")[0] for s in src]), ["ov_height", "ov_floors"]) if src.size else np.array([])
            t = dict(x=x, y=y, sl=sl, building=float(((L["dsm"][sl] - D) >= 2).mean()),
                     canopy=float((L["cdsm"][sl] > 0).mean()), water=float(L["water"][sl].mean()),
                     relief=float(D.max() - D.min()), coast=bool(L["ocean"][sl].any()),
                     footprint=float((L["ids"][sl] != 0).mean()),
                     height_real_share=float(real.mean()) if real.size else 0.0)
            t["ok"] = bool(0.10 <= t["building"] <= 0.60 and t["relief"] <= 40 and t["water"] <= 0.2 and not t["coast"])
            tiles.append(t)
    return tiles


def choose(tiles, n_sites, n_test, seed):
    """Same rule as citygen: passing tiles sorted by (x, y), n_sites drawn with the seed, then n_test of them = test."""
    passing = sorted((t for t in tiles if t["ok"]), key=lambda t: (t["x"], t["y"]))
    rng = np.random.default_rng(seed)
    if len(passing) > n_sites:
        passing = [passing[i] for i in sorted(rng.choice(len(passing), n_sites, replace=False))]
    test_idx = set(rng.choice(len(passing), min(n_test, len(passing)), replace=False).tolist()) if passing else set()
    return passing, {(t["x"], t["y"]): ("test" if i in test_idx else "train") for i, t in enumerate(passing)}


def height_source_shares(L, sl):
    b = L["bld"][sl]
    s = L["srcmap"][sl][b]
    if not s.size:
        return {}
    keys, cnt = np.unique(np.array([x.split(":")[0] for x in s]), return_counts=True)
    return {str(k): round(float(c) / s.size, 4) for k, c in zip(keys, cnt)}


def quicklook(city, label, L, grid, tiles, chosen, path, extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    cls = np.zeros(grid.shape, np.uint8)
    cls[L["water"]] = 3
    cls[L["cdsm"] > 0] = 2
    cls[(L["dsm"] - L["dem"]) >= 2] = 1
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.6), dpi=110)
    ext = (grid.x0, grid.x1, grid.y0, grid.y1)
    ax = axs[0]
    ax.imshow(cls, cmap=ListedColormap(["#efece4", "#6b6b6b", "#2e8b3d", "#4a90d9"]), vmin=0, vmax=3, extent=ext,
              interpolation="nearest")
    for t in tiles:
        role = chosen.get((t["x"], t["y"]))
        if role is None:
            ax.add_patch(Rectangle((t["x"], t["y"]), T, T, fill=False, ec="#999999", lw=0.6, ls=":"))
            if not t["ok"]:
                ax.text(t["x"] + T / 2, t["y"] + T / 2, "x", ha="center", va="center", color="#aa3333", fontsize=12)
            continue
        col = "#d62728" if role == "test" else "#111111"
        ax.add_patch(Rectangle((t["x"] + 3, t["y"] + 3), T - 6, T - 6, fill=False, ec=col, lw=2.0))
        ax.text(t["x"] + 8, t["y"] + T - 10, f"{role}\nB{t['building'] * 100:.0f}% C{t['canopy'] * 100:.0f}%",
                va="top", fontsize=6, color=col, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax.legend(handles=[Patch(fc=c, ec="k", lw=0.3, label=lab) for c, lab in
                       zip(["#efece4", "#6b6b6b", "#2e8b3d", "#4a90d9"], ["ground", "building", "canopy", "water"])],
              loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=7, frameon=False)
    ax.set_title(f"{label}: classes (black train, red test, x rejected)", fontsize=9)
    ax = axs[1]
    hb = np.where(L["bld"], L["hgt"], np.nan)
    im = ax.imshow(hb, cmap="viridis", vmin=0, vmax=max(10, np.nanpercentile(hb, 98) if np.isfinite(hb).any() else 10),
                   extent=ext, interpolation="nearest")
    ch = np.where(L["cdsm"] > 0, L["cdsm"], np.nan)
    ax.imshow(ch, cmap="Greens", vmin=0, vmax=25, extent=ext, interpolation="nearest", alpha=0.6)
    fig.colorbar(im, ax=ax, fraction=0.04, label="building height (m); canopy in green")
    ax.set_title("building height (viridis) / canopy height (greens)", fontsize=9)
    ax = axs[2]
    keys = ["ov_height", "ov_floors", "google", "gba", "ghsl", "default", "gba_added", "google_fill"]
    code = np.full(grid.shape, np.nan)
    first = np.array([s.split(":")[0] for s in L["srcmap"].ravel()]).reshape(grid.shape)
    for i, k in enumerate(keys):
        code[(first == k) & L["bld"]] = i
    cm = ListedColormap(["#1b9e77", "#66a61e", "#7570b3", "#e7298a", "#d95f02", "#a6761d", "#666666", "#e6ab02"])
    ax.imshow(code, cmap=cm, vmin=-0.5, vmax=len(keys) - 0.5, extent=ext, interpolation="nearest")
    ax.imshow(np.where(L["dem"] > -1e9, L["dem"], np.nan), cmap="gray", alpha=0.0, extent=ext)
    cs = ax.contour(np.flipud(L["dem"]), levels=8, colors="k", linewidths=0.4,
                    extent=(grid.x0, grid.x1, grid.y0, grid.y1), origin="lower")
    ax.clabel(cs, fontsize=5, fmt="%.0f")
    ax.legend(handles=[Patch(fc=c, label=k) for c, k in zip(cm.colors, keys)], loc="upper center",
              bbox_to_anchor=(0.5, -0.05), ncol=4, fontsize=7, frameon=False)
    ax.set_title("height source per building + DEM contours (m)" + extra, fontsize=9)
    for a in axs:
        a.tick_params(labelsize=6)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def add_to_registry(new_entries, registry=None, city=None):
    """Write entries; if city is given, previous entries of that city (<prefix>_<city>_*) are replaced.
    registry=None -> the module REGISTRY at call time (set_prefix may have changed it)."""
    registry = registry or REGISTRY
    reg = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
    if city:
        reg = {k: v for k, v in reg.items() if not k.startswith(f"{PREFIX}_{city}_t")}
    for k, v in new_entries.items():
        assert k.startswith(f"{PREFIX}_")
        reg[k] = v
    jdump(dict(sorted(reg.items())), registry)


def _rel(p):
    """Path as recorded in documents: relative to the data root when below it."""
    p = Path(p).resolve()
    return p.relative_to(DATA_ROOT).as_posix() if p.is_relative_to(DATA_ROOT) else str(p)


def load_corrected(raw, city, grid: Grid, path=None, run="unet_r34"):
    """Attach the corrected-canopy prediction (canopy_fix/predict.py) for this window to raw (in place)."""
    p = Path(path) if path else CF_GLOBAL / window_key(city, grid) / f"canopy_{run}.npz"
    z = np.load(p, allow_pickle=False)
    if z["prob"].shape != grid.shape:
        raise RuntimeError(f"corrected canopy {p} has shape {z['prob'].shape}, grid {grid.shape}")
    raw["cc_prob"], raw["cc_h"], raw["cc_thr"] = z["prob"], z["height"], float(z["threshold"])
    if "sprob" in z.files:
        raw["cc_sprob"] = z["sprob"]
    return dict(run=str(z["run"]) if "run" in z.files else run, threshold=float(z["threshold"]), file=_rel(p))


def snap_window(lat, lon, extent, epsg=None):
    from pyproj import Transformer
    epsg = epsg or utm_epsg(lat, lon)
    x, y = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
    n = int(round(extent / T))
    x0 = int(round((x - n * T / 2) / T) * T)
    y0 = int(round((y - n * T / 2) / T) * T)
    return Grid(epsg, x0, y0, x0 + n * T, y0 + n * T)


def build_city(a, log=print):
    city = a.city
    grid = Grid(a.epsg, *a.window) if a.window else snap_window(a.lat, a.lon, a.extent_m, a.epsg)
    log(f"{city}: EPSG:{grid.epsg} window {grid.x0},{grid.y0} - {grid.x1},{grid.y1}")
    raw = fetch_raw(city, grid, log=log)
    opts = dict(DEFAULT_OPTS)
    if a.opts:
        opts.update(json.loads(a.opts))
    if getattr(a, "canopy", None):
        opts["canopy"] = a.canopy
    cc_info = None
    if opts["canopy"] == "corrected":
        cc_info = load_corrected(raw, city, grid, getattr(a, "canopy_file", None), getattr(a, "canopy_run", "unet_r34"))
        log(f"  corrected canopy: {cc_info}")
    noplant, np_info = None, None
    if getattr(a, "noplant_tag", None):
        # recall-oriented "possibly occupied" mask (canopy_fix/occupied.py): planting is not allowed there; it does not
        # change DSM/CDSM (the physics), only the planting candidates, via an extra noplant.tif per site
        f = CF_GLOBAL / window_key(city, grid) / f"noplant_{a.noplant_tag}.npz"
        z = np.load(f, allow_pickle=False)
        noplant = z["mask"].astype(bool)
        np_info = dict(tag=a.noplant_tag, params=json.loads(str(z["params"])), file=_rel(f))
    L = compose(raw, grid, opts)
    tiles = tile_stats(L, grid)
    excl = set(getattr(a, "exclude", None) or [])
    for t in tiles:                                   # tiles dropped after the physics check (see verify_global.py)
        if f"{PREFIX}_{city}_t{t['x'] - int(grid.x0):04d}_{t['y'] - int(grid.y0):04d}" in excl:
            t["ok"] = False
            t["excluded"] = True
    passing, chosen = choose(tiles, a.n_sites, a.n_test, a.seed)
    if a.heldout_city:
        chosen = {k: "test" for k in chosen}
    lat, lon = a.lat, a.lon
    if lat is None:
        from pyproj import Transformer
        lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(
            (grid.x0 + grid.x1) / 2, (grid.y0 + grid.y1) / 2)
    epw, einfo = S.pick_epw(lat, lon, city)
    kg = S.koppen(lat, lon)
    log(f"  {len(tiles)} tiles, {sum(t['ok'] for t in tiles)} pass, {len(passing)} selected; EPW {einfo['station']} "
        f"({einfo['distance_km']} km); Köppen {kg['koppen']} (5 km mode {kg['koppen_mode5km']})")
    quicklook(city, a.label or city, L, grid, tiles, chosen, FIGS / f"{city}.png",
              extra=f"\nKöppen {kg['koppen']}, EPW {einfo['station'][:40]}")
    meta = raw["meta"]
    m_all = L["bld"]
    prov = dict(
        overture_release=S.OVERTURE_RELEASE,
        canopy_product=(f"corrected ({cc_info['run']}; inputs Meta CHM v1/v2, Sentinel-2 L2A, WorldCover, Overture)"
                        if cc_info else f"meta_chm_{opts['chm']}"),
        canopy_model=cc_info, predicted_structure_cells=L.get("struct_added", 0),
        canopy_dates=meta.get(f"chm_{opts['chm']}", {}).get("dates", []),
        google_covered=bool(meta.get("google", {}).get("covered", False)),
        default_height_m=L["default_height"], options=opts, dropped_filled_stadiums=L["dropped_stadiums"],
        google_gap_fill=L["gfill"],
        building_source_shares_window=height_source_shares(L, (slice(None), slice(None))),
        worldcover_tiles=meta.get("worldcover", {}).get("tiles"), copdem_tiles=meta.get("copdem", {}).get("tiles"),
        ghsl_tiles=meta.get("ghsl", {}).get("tiles"))
    summary, new = [], {}
    if a.no_register:
        return dict(grid=grid, L=L, tiles=tiles, passing=passing, chosen=chosen, raw=raw)
    out_root = Path(a.site_root) if a.site_root else SITE_DIR
    keep = {f"{PREFIX}_{city}_t{t['x'] - int(grid.x0):04d}_{t['y'] - int(grid.y0):04d}" for t in passing}
    for old in sorted(out_root.glob(f"{PREFIX}_{city}_t*")):  # stale folders of an earlier run of this city
        sj = old / "site.json"
        if old.name not in keep and sj.exists() and json.loads(sj.read_text(encoding="utf-8")).get("generator") == "globalgen":
            for f in old.iterdir():
                f.unlink()
            old.rmdir()
    for t in passing:
        name = f"{PREFIX}_{city}_t{t['x'] - int(grid.x0):04d}_{t['y'] - int(grid.y0):04d}"
        role = chosen[(t["x"], t["y"])]
        sl = t["sl"]
        tg = Grid(grid.epsg, t["x"], t["y"], t["x"] + T, t["y"] + T)
        out = out_root / name
        write_tif(out / "DSM.tif", L["dsm"][sl], tg)
        write_tif(out / "DEM.tif", L["dem"][sl], tg)
        write_tif(out / "CDSM.tif", L["cdsm"][sl], tg)
        w = L["water"][sl]
        if w.any():
            write_tif(out / "water.tif", w.astype(np.float32), tg)
        elif (out / "water.tif").exists():
            (out / "water.tif").unlink()
        if noplant is not None:
            write_tif(out / "noplant.tif", noplant[sl].astype(np.float32), tg)
        shares = height_source_shares(L, sl)
        real = sum(v for k, v in shares.items() if k in ("ov_height", "ov_floors"))
        # independent consistency checks against Google 2.5D building presence (where covered; presence is an
        # uncalibrated confidence, threshold 0.5): footprints missing in Overture, canopy on probable roofs
        gp = L["google_p"][sl]
        qc = {}
        if np.isfinite(gp).mean() > 0.9:
            gb = np.nan_to_num(gp) >= 0.5
            cv = L["cdsm"][sl] > 0
            fp0 = (L["ids"][sl] > 0)                       # Overture footprints only (not gap-filled cells)
            far_ratio = float(L["gcand"][sl].sum() / max(fp0.sum(), 1)) if L["gcand"] is not None else None
            qc = dict(google_building_cells=int(gb.sum()),
                      google_far_from_footprints_ratio=None if far_ratio is None else round(far_ratio, 4),
                      google_building_without_footprint=round(float((gb & ~L["bld"][sl]).sum() / max(gb.sum(), 1)), 4),
                      footprint_without_google_building=round(float((L["bld"][sl] & ~gb).sum() / max(L["bld"][sl].sum(), 1)), 4),
                      canopy_on_google_building=round(float((cv & gb).sum() / max(cv.sum(), 1)), 4))
        if L["gfill"].get("applied"):
            qc["gap_filled_building_cells"] = int(np.isin(L["srcmap"][sl], ["google_fill", "gba_added"]).sum())
        flags = []
        if L["gfill"].get("applied"):
            flags.append("buildings_gap_filled_from_" + L["gfill"].get("source", ""))
        if not L["gfill"].get("applied") and (qc.get("google_far_from_footprints_ratio") or 0) > 0.15:
            # same test as the gap-fill trigger, per site (window-level trigger not reached)
            flags.append("many_buildings_missing_in_footprints")
        if qc.get("canopy_on_google_building", 0) > 0.2:
            flags.append("canopy_on_probable_roofs")
        if real < 0.5:
            flags.append("buildings_mostly_without_real_height")
        if shares.get("default", 0) > 0.2:
            flags.append("many_default_heights")
        if t["canopy"] < 0.01:
            flags.append("almost_no_canopy")
        notes = dict(
            generator="globalgen", city=city, role=role, heldout_city=bool(a.heldout_city), epsg=grid.epsg,
            window=[t["x"], t["y"], t["x"] + T, t["y"] + T], shape=[T, T],
            building_fraction=t["building"], canopy_fraction=t["canopy"], water_fraction=t["water"],
            water_cells=int(w.sum()), bridge_cells=0, relief_m=t["relief"], footprint_fraction=t["footprint"],
            osm_footprint_fraction=t["footprint"], dtm_nodata_fraction_before_fill=0.0,
            height_source_shares=shares, real_height_share=round(real, 4), quality_flags=flags, google_qc=qc,
            koppen=kg["koppen"], koppen_mode5km=kg["koppen_mode5km"], city_lat=lat, city_lon=lon,
            epw=epw.name, epw_station=einfo, footprints="Overture Maps buildings " + S.OVERTURE_RELEASE + " (ODbL)",
            lidar=None, provenance=prov,
            noplant=(None if noplant is None else dict(np_info, share=round(float(noplant[sl].mean()), 4),
                                                        note="1 = do not plant (possibly existing canopy or small "
                                                             "structure); read by SiteProblem only if supported")),
            rule=("footprints pixel-centre rasterised; height chain " + " > ".join(opts["hchain"]) +
                  f"; DSM = DEM + height (flat roofs); DEM = {opts['dem']} from Copernicus GLO-30; CDSM = " +
                  (f"corrected canopy model {cc_info['run']} (probability >= {cc_info['threshold']}, height >= "
                   f"{opts['veg_min_h']} m)" if cc_info else f"Meta CHM {opts['chm']} >= {opts['veg_min_h']} m") +
                  f", off buildings (+{opts['bld_ring_m']} m) and water, "
                  f"<= {opts['max_tree_h']} m, patches < {opts['veg_min_cells']} cells removed; water = {opts['water']}"),
            licence_note=("derived from ODbL (Overture/OSM), CC BY 4.0 (Meta CHM, WorldCover, GHSL, Google 2.5D), "
                          "Copernicus DEM licence" + ("; CC BY-NC 4.0 (GlobalBuildingAtlas data used)"
                                                       if shares.get("gba", 0) + shares.get("gba_added", 0) > 0 else "")),
            uses_nc_data=bool(shares.get("gba", 0) + shares.get("gba_added", 0) > 0))
        jdump(notes, out / "site.json")
        met = epw.relative_to(DATA_ROOT).as_posix()
        new[name] = dict(kind="prepared", met_file=met, role=role, building=round(t["building"], 3),
                         canopy=round(t["canopy"], 3), water=round(t["water"], 3), city=city,
                         heldout_city=bool(a.heldout_city), koppen=kg["koppen"],
                         met_month=1 if lat < 0 else 7,
                         label=f"{a.label or city} tile {t['x'] - int(grid.x0)},{t['y'] - int(grid.y0)} "
                               f"(global open data: Overture + " + ("corrected canopy (Meta CHM + Sentinel-2 + "
                               "WorldCover, LiDAR-trained)" if cc_info else "Meta CHM") + " + Copernicus DEM, 1 m)")
        summary.append(dict(name=name, role=role, building=round(t["building"], 3), canopy=round(t["canopy"], 3),
                            water=round(t["water"], 3), relief=round(t["relief"], 1), real_height_share=round(real, 3),
                            flags=flags, google_qc=qc))
    if not a.site_root:
        add_to_registry(new, city=city)
    cdoc = dict(city=city, label=a.label, lat=lat, lon=lon, epsg=grid.epsg,
                window=[grid.x0, grid.y0, grid.x1, grid.y1], seed=a.seed, heldout_city=bool(a.heldout_city),
                koppen=kg, epw=einfo, tiles_total=len(tiles), tiles_passing=sum(t["ok"] for t in tiles),
                rejected=[dict(x=t["x"] - int(grid.x0), y=t["y"] - int(grid.y0), building=round(t["building"], 3),
                               water=round(t["water"], 3), relief=round(t["relief"], 1), coast=t["coast"],
                               excluded_after_physics=bool(t.get("excluded", False)))
                          for t in tiles if not t["ok"]],
                sites=summary, provenance=prov,
                fetch=dict((k, v) for k, v in meta.items() if k not in ("attrs", "gba_attrs")))
    jdump(cdoc, (Path(a.doc_root) if a.doc_root else CITYDOC) / f"{city}.json")
    for r in summary:
        log(f"   {r}")
    return dict(grid=grid, L=L, tiles=tiles, passing=passing, chosen=chosen, raw=raw, entries=new)


def set_prefix(prefix):
    """Non-default prefix (e.g. g2): separate registry, figures and city documents, so the original g_ set is never
    touched."""
    global PREFIX, REGISTRY, FIGS, CITYDOC
    PREFIX = prefix
    if prefix != "g":
        REGISTRY = MULTI / f"generated_sites_global_{prefix.replace('g', 'v', 1) if prefix[1:].isdigit() else prefix}.json"
        FIGS = HERE / f"figs_{prefix}"
        CITYDOC = HERE / f"cities_{prefix}"


def main():
    ap = argparse.ArgumentParser(description="Generate 300 m benchmark sites for any city from global open data")
    ap.add_argument("--city", required=True, help="short ascii name (used in site names g_<city>_...)")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--label", default="")
    ap.add_argument("--extent-m", type=int, default=1500)
    ap.add_argument("--n-sites", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--heldout-city", action="store_true", help="all sites role=test, heldout_city=true")
    ap.add_argument("--epsg", type=int, help="projected CRS (default: UTM zone of the centre)")
    ap.add_argument("--window", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="explicit window in --epsg (validation against existing LiDAR windows)")
    ap.add_argument("--opts", help="JSON overrides of the composition options (see DEFAULT_OPTS)")
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--site-root", help="write site folders here instead of multisite/sites (no registry)")
    ap.add_argument("--doc-root", help="write the city JSON here instead of globalgen/cities")
    ap.add_argument("--canopy", choices=["meta", "corrected"], default="meta",
                    help="canopy layer: Meta CHM (original) or the LiDAR-trained correction model (canopy_fix/)")
    ap.add_argument("--canopy-run", default="unet_r34", help="model run name (canopy_fix/runs/<run>)")
    ap.add_argument("--canopy-file", help="explicit prediction file (default canopy_fix/work/global/<key>/canopy_<run>.npz)")
    ap.add_argument("--noplant-tag", help="write noplant.tif from canopy_fix/work/global/<key>/noplant_<tag>.npz")
    ap.add_argument("--prefix", default="g", help="site-name prefix; a non-default prefix writes to its own registry "
                                                  "(generated_sites_global_<prefix>.json), figs_<prefix>/, cities_<prefix>/")
    a = ap.parse_args()
    set_prefix(a.prefix)
    if not a.city.replace("_", "").isalnum() or not a.city.islower():
        raise SystemExit("--city must be lower-case ascii letters/digits/underscores")
    if a.window is None and (a.lat is None or a.lon is None):
        raise SystemExit("--lat/--lon or --epsg/--window required")
    build_city(a)


if __name__ == "__main__":
    main()
