"""Part 3 step 2: harmonised 1 m layers for every provider on the city's UTM grid (Landsat-aligned).

    ${TREE_RL_PY_SAT:-python3} -I scripts/p3/p3_layers.py --city rotterdam

Inputs: ahn/ign: work/<city>/native_*.tif + download/<city>/osm_*.json (p3_fetch_raster);
        ept: work/p3/<city>/ept_grids.npz (p3_ept) + work/p3/<city>/naip_ndvi.npy (p3_naip) + OSM.
Output work/p3/<city>/layers.npz:
  valid    LiDAR present (inside the fetched window)      in_box  inside the study box
  dtm      terrain (m)                                      bh      building height above terrain (0 elsewhere)
  bld      building / roof                                  water   OSM water (+ sea)
  canopy   tree crown seen from nadir (leaf-on NDVI AND a tall non-building return within 2 m; patches >= 5 m2)
  chm      crown top height above terrain on canopy cells (max tall non-building return within 2 m)
  ndvi     leaf-on NDVI (CIR orthophoto / NAIP)            lowveg  vegetated open ground (pervious)
  imperv   open ground that is not vegetated (pavement, bare)
  (ept)    vertical-structure counts per 1 m cell copied from ept_grids.npz (band_o*, band_v*, n_*)
Same canopy rule as Part 1 (s3_layers.py) for ahn/ign; for ept the class-6 returns and NAIP NDVI replace the OSM-only
building rule where OSM is incomplete.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from p3_cities import CITIES, DOWNLOAD, P3W, WORK, grid  # noqa: E402

NDSM_MIN = 2.5
NDVI_MIN = dict(ahn=0.10, ign=0.10, ept=0.10)


def load_osm(city, utm, shape, tf):
    from s3_layers import osm_geoms, rasterize
    fb = DOWNLOAD / city / "osm_buildings_bridges.json"
    fw = DOWNLOAD / city / "osm_water.json"
    g = osm_geoms(fb, utm, ("building", "bridge"))
    gw = osm_geoms(fw, utm, ("water", "coast"))
    return (rasterize(g["building"], shape, tf), rasterize(g["bridge"], shape, tf), rasterize(gw["water"], shape, tf),
            gw)


def crowns(canopy, chm):
    """Individual crowns: local maxima of the smoothed CHM (min distance 2 m) + watershed inside the canopy mask."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    sm = ndimage.gaussian_filter(chm.astype(np.float32), 1.0)
    lab_c, _ = ndimage.label(canopy)
    pk = peak_local_max(sm, min_distance=2, labels=lab_c, exclude_border=False)
    mk = np.zeros(canopy.shape, np.int32)
    mk[pk[:, 0], pk[:, 1]] = np.arange(1, len(pk) + 1)
    return watershed(-sm, mk, mask=canopy).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(CITIES))
    a = ap.parse_args()
    spec = CITIES[a.city]
    prov = spec["provider"]
    gx0, gy0, gx1, gy1, utm = grid(a.city)
    W, H = int(gx1 - gx0), int(gy1 - gy0)
    shape = (H, W)
    tf = from_origin(gx0, gy1, 1.0, 1.0)
    crs = f"EPSG:{utm}"
    wd = P3W / a.city
    wd.mkdir(parents=True, exist_ok=True)
    from pyproj import Transformer
    from shapely import transform as stf
    from shapely.geometry import box as sbox
    from s3_layers import rasterize, warp
    from rasterio.warp import Resampling
    x0, y0, x1, y1 = spec["box"]
    box_utm = stf(sbox(x0, y0, x1, y1), Transformer.from_crs(spec["epsg"], utm, always_xy=True).transform,
                  interleaved=False)
    in_box = rasterize([box_utm], shape, tf)
    if not (DOWNLOAD / a.city / "osm_water.json").exists():          # ept cities: OSM not fetched yet
        import s1_download
        s1_download.download_osm(a.city, spec)
    bld_osm, bridge, water, gw = load_osm(a.city, utm, shape, tf)
    extra = {}
    if prov in ("ahn", "ign"):
        nat = WORK / a.city
        dtm = warp(nat / "native_dtm.tif", shape, tf, crs, resampling=Resampling.bilinear)
        if prov == "ahn":
            dsm = warp(nat / "native_dsm.tif", shape, tf, crs)
            dtm_nn = warp(nat / "native_dtm.tif", shape, tf, crs)
            from rasterio.fill import fillnodata
            valid = np.isfinite(dsm)
            dtm_f = fillnodata(np.where(np.isfinite(dtm_nn), dtm_nn, 0).astype(np.float32),
                               mask=np.isfinite(dtm_nn).astype(np.uint8), max_search_distance=200)
            dtm_f[~valid] = np.nan
            ndsm = dsm - dtm_f
            dtm = np.where(np.isfinite(dtm), dtm, dtm_f)
        else:
            ndsm = warp(nat / "native_chm.tif", shape, tf, crs)
            valid = np.isfinite(ndsm) | np.isfinite(dtm)
            if np.isnan(dtm).any():
                from rasterio.fill import fillnodata
                dtm = fillnodata(np.nan_to_num(dtm, nan=0).astype(np.float32), mask=np.isfinite(dtm).astype(np.uint8),
                                 max_search_distance=200)
        cir = np.stack([warp(nat / "native_cir.tif", shape, tf, crs, band=b) for b in (1, 2)])
        with np.errstate(invalid="ignore", divide="ignore"):
            ndvi = (cir[0] - cir[1]) / (cir[0] + cir[1])
        del cir
        if prov == "ign":
            water |= in_box & ~np.isfinite(ndsm)            # sea / no-data inside the box
        bld_cls = np.zeros(shape, bool)
        tall_src = np.nan_to_num(ndsm, nan=0) >= NDSM_MIN
    else:
        z = np.load(wd / "ept_grids.npz")
        dsm = z["dsm"]
        dtm = z["dtm"]
        valid = z["win"] & np.isfinite(dtm) & (z["n_all"] > 0)
        valid = ndimage.binary_closing(valid, np.ones((5, 5), bool)) & z["win"]   # 1 m cells with no return
        ndsm = np.where(np.isfinite(dsm), dsm - dtm, np.nan)
        ndsm = np.nan_to_num(ndsm, nan=0)
        vh = np.where(np.isfinite(z["vmax"]), z["vmax"] - dtm, 0)
        bld_cls = z["n_b"] > 0
        ndvi = np.load(wd / "naip_ndvi.npy").astype(np.float32)
        # vegetation-class returns, or (if the project has no vegetation classes) tall non-building returns
        has_veg_cls = (np.nan_to_num(vh) > 0).mean() > 0.002
        tall_src = (vh >= NDSM_MIN) if has_veg_cls else (ndsm >= NDSM_MIN)
        for k in z.files:
            if k.startswith("band_") or k in ("n_all", "n_f", "n_fm", "n_g"):
                extra[k] = z[k]
        extra["has_veg_cls"] = np.array(has_veg_cls)
    ndsm = np.where(np.isfinite(ndsm), np.clip(ndsm, 0, 120), 0).astype(np.float32)
    valid = valid | (water & in_box)
    ring = ndimage.binary_dilation(bld_osm, structure=np.ones((3, 3), bool)) & ~bld_osm
    bld = bld_osm | (ring & (ndsm >= 2.0))
    vegpix = np.nan_to_num(ndvi, nan=-1) >= NDVI_MIN[prov]
    if prov == "ept":
        # class-6 returns (where the project classifies buildings) and tall, non-vegetated, compact objects that
        # OSM misses; small objects (< 20 m2) are left as they are (cars, kiosks)
        cand = ((bld_cls & (ndsm >= 2.0)) | ((ndsm >= 2.5) & ~vegpix & ~tall_src)) & ~bridge
        cand = ndimage.binary_opening(cand, np.ones((3, 3), bool))
        lab, n = ndimage.label(cand)
        if n:
            size = ndimage.sum(cand, lab, index=np.arange(1, n + 1))
            cand &= np.concatenate([[0], size])[lab] >= 20
        bld |= cand
    tall_ok = tall_src & ~bld & ~bridge
    tall_nb = ndimage.maximum_filter(tall_ok, size=5)
    canopy = vegpix & tall_nb & ~bld & ~bridge & valid
    canopy = ndimage.binary_closing(canopy, structure=np.ones((3, 3), bool))
    canopy = ndimage.binary_opening(canopy, structure=np.ones((3, 3), bool)) & ~bld & valid & ~water
    lab, n = ndimage.label(canopy, structure=np.ones((3, 3), bool))
    if n:
        size = ndimage.sum(canopy, lab, index=np.arange(1, n + 1))
        canopy &= np.concatenate([[0], size])[lab] >= 5
    hsrc = np.where(tall_ok, ndsm, 0)
    chm = np.where(canopy, ndimage.maximum_filter(hsrc, size=5), 0)
    chm = np.where(canopy & (chm < NDSM_MIN), NDSM_MIN, chm)
    bh = np.where(bld, ndsm, 0)
    crown = crowns(canopy, chm)
    openg = valid & ~bld & ~canopy & ~water
    lowveg = openg & vegpix
    imperv = openg & ~vegpix
    from rasterio.transform import from_origin as fo
    m = 4000
    tf10 = fo(gx0 - m, gy1 + m, 10.0, 10.0)
    sh10 = (int((gy1 - gy0 + 2 * m) / 10), int((gx1 - gx0 + 2 * m) / 10))
    big_water = [w for w in gw["water"] if w.area >= 2000]
    w10 = rasterize(big_water, sh10, tf10) | rasterize(gw["coast"], sh10, tf10, all_touched=True)
    d10 = ndimage.distance_transform_edt(~w10) * 10.0
    dtm = np.where(np.isfinite(dtm), dtm, np.nanmedian(dtm)).astype(np.float32)
    np.savez_compressed(
        wd / "layers.tmp.npz", valid=valid.astype(np.uint8), in_box=in_box.astype(np.uint8), dtm=dtm,
        bh=bh.astype(np.float16), bld=bld.astype(np.uint8), water=water.astype(np.uint8), bridge=bridge.astype(np.uint8),
        canopy=canopy.astype(np.uint8), crown=crown, chm=chm.astype(np.float16), ndvi=np.nan_to_num(ndvi, nan=-1).astype(np.float16),
        lowveg=lowveg.astype(np.uint8), imperv=imperv.astype(np.uint8), dist_water_10m=d10.astype(np.float32),
        meta=np.array(json.dumps(dict(gx0=gx0, gy0=gy0, gx1=gx1, gy1=gy1, utm=utm, provider=prov, tf10=list(tf10)[:6],
                                      ndsm_min=NDSM_MIN, ndvi_min=NDVI_MIN[prov]))), **extra)
    (wd / "layers.tmp.npz").replace(wd / "layers.npz")          # atomic: other jobs poll for layers.npz
    ib = in_box.astype(bool) & valid
    summ = dict(city=a.city, valid_in_box=float(valid[in_box.astype(bool)].mean()), canopy=float(canopy[ib].mean()),
                building=float(bld[ib].mean()), water=float(water[ib].mean()), lowveg=float(lowveg[ib].mean()),
                imperv=float(imperv[ib].mean()), chm_mean=float(chm[ib & canopy].mean()) if canopy[ib].any() else None,
                bh_mean=float(bh[ib & bld].mean()) if bld[ib].any() else None,
                n_crowns=int(crown.max()))
    (wd / "layers_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ), flush=True)
    # quicklook 1.2 km window
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    r0, c0 = H // 2 - 600, W // 2 - 600
    sl = (slice(r0, r0 + 1200), slice(c0, c0 + 1200))
    cls = np.zeros((1200, 1200), np.uint8)
    cls[imperv[sl]] = 0
    cls[bld[sl]] = 1
    cls[water[sl]] = 2
    cls[lowveg[sl]] = 3
    cls[canopy[sl]] = 4
    cls[~valid[sl]] = 5
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.3))
    ax[0].imshow(np.nan_to_num(ndvi[sl], nan=-1), vmin=-0.3, vmax=0.6, cmap="RdYlGn")
    ax[0].set_title(f"{a.city}: leaf-on NDVI")
    ax[1].imshow(ndsm[sl], vmin=0, vmax=25)
    ax[1].set_title("nDSM (m)")
    ax[2].imshow(cls, cmap=ListedColormap(["#cccccc", "#b03030", "#3070c0", "#b5d98a", "#1b6b2a", "#000000"]), vmin=0, vmax=5,
                 interpolation="nearest")
    ax[2].set_title("grey imperv, red bld, blue water, light-green lowveg, green canopy")
    for x in ax:
        x.set_axis_off()
    fig.tight_layout()
    out = P3W.parent.parent / "results" / "p3" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"layers_{a.city}.png", dpi=60)


if __name__ == "__main__":
    main()
