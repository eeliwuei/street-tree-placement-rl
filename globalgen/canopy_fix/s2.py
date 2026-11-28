# -*- coding: utf-8 -*-
"""Sentinel-2 L2A cloud-free composite (10 m) from the Element84 Earth Search v1 STAC (public AWS bucket
sentinel-cogs, no account).

Finds low-cloud scenes in the given window and season, reads only the window from each scene (COG block reads),
removes cloud, cloud shadow and no-data with the SCL scene classification, and takes the per-band median. Why:
Sentinel-2 is a global 10 m multispectral source that shows street trees and shrubs missed by the Meta canopy map
(high vegetation index but Meta height < 2 m); it is the main extra input of the correction model.

Returns reflectance of 10 bands (0-1, float32, 10 m grid) + the number of valid observations per pixel.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np

import cf_common as C

STAC = "https://earth-search.aws.element84.com/v1/search"
BANDS = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
LICENCE = ("Copernicus Sentinel data, free and open (Sentinel data legal notice); Earth Search STAC / sentinel-cogs "
           "AWS Open Data, no account")
CLEAR = (4, 5, 6, 7, 11)          # SCL: vegetation, bare soil, water, unclassified, snow (rare in urban summer)


def season(lat, year, override=None):
    """Return (start, end) date strings. Northern hemisphere June-September, southern December-March (across the
    year boundary), tropics the whole year."""
    if override:
        return override
    if lat > 23.5:
        return f"{year}-06-01", f"{year}-09-30"
    if lat < -23.5:
        return f"{year - 1}-12-01", f"{year}-03-31"
    return f"{year}-01-01", f"{year}-12-31"


def search(bbox_ll, t0, t1, max_cloud=40, limit=200):
    body = dict(collections=["sentinel-2-l2a"], bbox=list(bbox_ll), datetime=f"{t0}T00:00:00Z/{t1}T23:59:59Z",
                limit=limit, query={"eo:cloud_cover": {"lt": max_cloud}})
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"User-Agent": C.UA,
                                                                                "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read()
    C.log("earth_search_stac", STAC, len(blob), note=f"search {bbox_ll} {t0}/{t1}", kind="listing", licence=LICENCE)
    feats = json.loads(blob)["features"]
    # the same day and MGRS tile can have reprocessed versions (_0_ / _1_): keep the newest processing baseline
    best = {}
    for f in feats:
        p = f["properties"]
        k = (p.get("grid:code"), p["datetime"][:10])
        if k not in best or str(p.get("s2:processing_baseline", "")) > str(best[k]["properties"].get("s2:processing_baseline", "")):
            best[k] = f
    return sorted(best.values(), key=lambda f: f["properties"]["eo:cloud_cover"])


def composite(grid10, lat, year, city="", max_scenes=10, min_clear=0.6, override=None, log=print):
    """grid10: 10 m gg_common.Grid. Returns (bands[10,h,w] float32, nobs[h,w] int16, info)."""
    from gg_common import cog_read
    t0, t1 = season(lat, year, override)
    bb = grid10.lonlat_bbox(margin=50)
    feats = search(bb, t0, t1)
    tried, used = 0, []
    stack = []
    for f in feats:
        if len(used) >= max_scenes or tried >= 3 * max_scenes:
            break
        tried += 1
        a = f["assets"]
        try:
            scl, _ = cog_read(a["scl"]["href"], grid10, "sentinel2_l2a", resampling="nearest", city=city,
                              src_nodata=0)
        except Exception as e:                       # noqa: BLE001  (window outside the valid area of this scene, etc.)
            log(f"    S2 {f['id']}: SCL {str(e)[:80]}")
            continue
        ok = np.isin(np.nan_to_num(scl, nan=0).astype(np.int16), CLEAR)
        if ok.mean() < min_clear:
            continue
        arr = np.full((len(BANDS),) + grid10.shape, np.nan, np.float32)
        good = True
        for i, b in enumerate(BANDS):
            rb = (a[b].get("raster:bands") or [{}])[0]
            sc, off = float(rb.get("scale", 1e-4)), float(rb.get("offset", 0.0))
            # DNs of processing baseline >= 04.00 carry a +1000 offset, but in Earth Search scenes flagged
            # boa_offset_applied=True the offset is already removed from the pixels (the metadata still says
            # offset=-0.1, which would give negative reflectance; checked in Amsterdam and Toulouse). So: baseline
            # < 04.00 or boa_offset_applied=True -> no offset; otherwise the metadata offset.
            pr = f["properties"]
            if str(pr.get("s2:processing_baseline", "00.00")) < "04.00" or pr.get("earthsearch:boa_offset_applied"):
                off = 0.0
            try:
                v, _ = cog_read(a[b]["href"], grid10, "sentinel2_l2a", resampling="bilinear", city=city, src_nodata=0)
            except Exception as e:                   # noqa: BLE001
                log(f"    S2 {f['id']} {b}: {str(e)[:80]}")
                good = False
                break
            arr[i] = v * sc + off
        if not good:
            continue
        arr[:, ~ok] = np.nan
        stack.append(arr)
        used.append(dict(id=f["id"], date=f["properties"]["datetime"][:10], cloud=f["properties"]["eo:cloud_cover"],
                         clear_window=round(float(ok.mean()), 3),
                         baseline=f["properties"].get("s2:processing_baseline")))
    if not stack:
        raise RuntimeError(f"no clear Sentinel-2 scene for {city} {t0}/{t1}")
    S = np.stack(stack)
    with np.errstate(all="ignore"):
        med = np.nanmedian(S, axis=0).astype(np.float32)
    nobs = np.isfinite(S[:, 3]).sum(axis=0).astype(np.int16)
    # pixels still missing (cloudy in every scene): nearest valid value
    if np.isnan(med).any():
        from scipy import ndimage
        for i in range(med.shape[0]):
            m = np.isnan(med[i])
            if m.all():
                med[i] = 0
                continue
            if m.any():
                idx = ndimage.distance_transform_edt(m, return_distances=False, return_indices=True)
                med[i] = med[i][idx[0], idx[1]]
    return med, nobs, dict(season=[t0, t1], candidates=len(feats), scenes=used)
