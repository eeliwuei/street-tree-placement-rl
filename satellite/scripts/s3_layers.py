"""Step 3: 1 m land-cover / height layers on a UTM grid aligned with the Landsat 30 m grid.

    python -I scripts/s3_layers.py --city amsterdam [--ndsm-min 2.5] [--ndvi-min auto]

Inputs: work/<city>/native_*.tif (s1), download/<city>/osm_*.json (s1), work/<city>/landsat/grid.txt (s2).
Output: work/<city>/layers_1m.npz with uint8/float16 arrays and a few attributes:
    valid      1 m cell has LiDAR data inside the study box
    dtm        terrain elevation (m)
    ndsm       height above terrain (m)
    building   OSM building footprint (+1 m ring where nDSM >= 2 m)
    water      OSM water polygons (and, Marseille, sea = LiDAR no-data inside the box below 2 m)
    ndvi       NDVI of the colour-infrared orthophoto (8-bit composite, relative scale)
    canopy     tree canopy: vegetated in the leaf-on CIR orthophoto (NDVI >= ndvi_min) AND a tall (nDSM >= ndsm_min)
               non-building LiDAR return within 2 m; not building/bridge; 3x3 closing then opening; patches >= 5 m^2
    canopy_nondvi  LiDAR-only alternative (tall non-building, 5x5 closing, 3x3 opening)
    lowveg     vegetated, nDSM < ndsm_min, not building/water
    hcan       canopy surface height on canopy cells: max of tall non-building nDSM within 2 m (fills leaf-off gaps)
    and a 10 m distance-to-water raster (incl. coastline) for the larger neighbourhood.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CITIES, DOWNLOAD, WORK  # noqa: E402


def osm_geoms(path, epsg_to, kinds):
    from shapely import transform
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
    tf = Transformer.from_crs(4326, epsg_to, always_xy=True).transform
    osm = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {k: [] for k in ("building", "water", "bridge", "coast")}

    def line(geom):
        pts = [(p["lon"], p["lat"]) for p in geom or [] if p]
        return LineString(pts) if len(pts) >= 2 else None

    def kind_of(t):
        if "building" in t and t["building"] != "no":
            return "building"
        if t.get("natural") == "water" or t.get("waterway") in ("riverbank", "dock", "canal") \
                or t.get("landuse") in ("basin", "reservoir"):
            return "water"
        if t.get("man_made") == "bridge":
            return "bridge"
        if t.get("natural") == "coastline":
            return "coast"
        if t.get("bridge", "no") != "no":
            return "bridge_line"
        return None

    for el in osm.get("elements", []):
        k = kind_of(el.get("tags", {}))
        if k is None or (k if k != "bridge_line" else "bridge") not in kinds:
            continue
        g = None
        if el["type"] == "way":
            ln = line(el.get("geometry"))
            if ln is None:
                continue
            if k in ("coast", "bridge_line"):
                g = ln
            elif ln.is_ring and len(ln.coords) >= 4:
                g = Polygon(ln.coords)
        elif el["type"] == "relation":
            outer = [line(m.get("geometry")) for m in el.get("members", []) if m.get("role") != "inner" and m["type"] == "way"]
            inner = [line(m.get("geometry")) for m in el.get("members", []) if m.get("role") == "inner" and m["type"] == "way"]
            po = list(polygonize(unary_union([x for x in outer if x is not None]))) if any(outer) else []
            pi = list(polygonize(unary_union([x for x in inner if x is not None]))) if any(inner) else []
            if po:
                g = unary_union(po)
                if pi:
                    g = g.difference(unary_union(pi))
        if g is None or g.is_empty:
            continue
        g = transform(g, tf, interleaved=False)
        if k == "bridge_line":
            out["bridge"].append(g.buffer(5.0, cap_style=2))
        else:
            if k != "coast" and not g.is_valid:
                g = g.buffer(0)
            out[k].append(g)
    return out


def rasterize(geoms, shape, transform, all_touched=False):
    if not geoms:
        return np.zeros(shape, bool)
    return features.rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform, fill=0,
                              all_touched=all_touched, dtype="uint8").astype(bool)


def warp(src_path, dst_shape, dst_tf, dst_crs, band=1, resampling=Resampling.nearest):
    out = np.full(dst_shape, np.nan, np.float32)
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s, band), out, src_nodata=np.nan, dst_nodata=np.nan, dst_transform=dst_tf,
                  dst_crs=dst_crs, resampling=resampling)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(CITIES))
    ap.add_argument("--ndsm-min", type=float, default=2.5)
    ap.add_argument("--ndvi-min", type=float, default=None, help="default: per-city value set below")
    a = ap.parse_args()
    spec = CITIES[a.city]
    wd = WORK / a.city
    gx0, gy0, gx1, gy1, utm = (float(v) for v in (wd / "landsat" / "grid.txt").read_text().split())
    utm = int(utm)
    W, H = int(gx1 - gx0), int(gy1 - gy0)
    tf = from_origin(gx0, gy1, 1.0, 1.0)
    crs = f"EPSG:{utm}"
    shape = (H, W)
    print("grid", shape, flush=True)

    dtm = warp(wd / "native_dtm.tif", shape, tf, crs, resampling=Resampling.bilinear)
    if spec["provider"] == "ahn":
        dsm = warp(wd / "native_dsm.tif", shape, tf, crs)
        dtm_nn = warp(wd / "native_dtm.tif", shape, tf, crs)
        # AHN DTM has gaps under buildings / water; fill them so nDSM is defined everywhere the DSM is
        from rasterio.fill import fillnodata
        box_valid = np.isfinite(dsm)
        dtm_f = fillnodata(np.where(np.isfinite(dtm_nn), dtm_nn, 0).astype(np.float32),
                           mask=np.isfinite(dtm_nn).astype(np.uint8), max_search_distance=200)
        dtm_f[~box_valid] = np.nan
        ndsm = dsm - dtm_f
        dtm = np.where(np.isfinite(dtm), dtm, dtm_f)
        valid = box_valid
    else:
        chm = warp(wd / "native_chm.tif", shape, tf, crs)
        ndsm = chm
        valid = np.isfinite(chm) | np.isfinite(dtm)
    ndsm = np.where(np.isfinite(ndsm), np.clip(ndsm, 0, 80), np.nan).astype(np.float32)
    cir = np.stack([warp(wd / "native_cir.tif", shape, tf, crs, band=b) for b in (1, 2, 3)])
    nir, red = cir[0], cir[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
    # box mask (study box in national CRS, reprojected)
    from shapely.geometry import box as sbox
    from shapely import transform as stf
    x0, y0, x1, y1 = spec["box"]
    box_utm = stf(sbox(x0, y0, x1, y1), Transformer.from_crs(spec["epsg"], utm, always_xy=True).transform,
                  interleaved=False)
    in_box = rasterize([box_utm], shape, tf)

    g = osm_geoms(DOWNLOAD / a.city / "osm_buildings_bridges.json", utm, ("building", "bridge"))
    gw = osm_geoms(DOWNLOAD / a.city / "osm_water.json", utm, ("water", "coast"))
    bld = rasterize(g["building"], shape, tf)
    bridge = rasterize(g["bridge"], shape, tf)
    water = rasterize(gw["water"], shape, tf)
    if spec["provider"] == "ign":
        # sea inside the box: IGN serves no LiDAR over the sea; low-lying no-data inside the box = sea
        sea = in_box & ~np.isfinite(ndsm)
        water |= sea
    valid = valid | (water & in_box)                 # LiDAR has no returns over open water: still a valid cell
    ring = ndimage.binary_dilation(bld, structure=np.ones((3, 3), bool)) & ~bld
    bld_x = bld | (ring & (ndsm >= 2.0))

    ndvi_min = a.ndvi_min if a.ndvi_min is not None else dict(amsterdam=0.10, marseille=0.10)[a.city]
    vegpix = np.nan_to_num(ndvi, nan=-1) >= ndvi_min
    tall = np.nan_to_num(ndsm, nan=0) >= a.ndsm_min
    tall_ok = tall & ~bld_x & ~bridge
    # LiDAR flown leaf-off (AHN: winter) gives porous, speckled deciduous crowns. Crown extent is therefore taken
    # from the leaf-on colour-infrared orthophoto (NDVI) and LiDAR only decides "tall": a vegetated cell is canopy
    # if a tall (>= ndsm_min), non-building LiDAR return lies within 2 m (5x5 window).
    tall_nb = ndimage.maximum_filter(tall_ok, size=5)
    canopy = vegpix & tall_nb & ~bld_x & ~bridge & in_box
    canopy = ndimage.binary_closing(canopy, structure=np.ones((3, 3), bool))
    canopy = ndimage.binary_opening(canopy, structure=np.ones((3, 3), bool)) & ~bld_x & in_box
    lab, n = ndimage.label(canopy, structure=np.ones((3, 3), bool))
    size = ndimage.sum(canopy, lab, index=np.arange(1, n + 1))
    canopy &= np.concatenate([[0], size])[lab] >= 5
    # LiDAR-only alternative (robustness): tall non-building cells, 5x5 closing to fill porous crowns, 3x3 opening
    canopy_nondvi = ndimage.binary_closing(tall_ok & ~water, structure=np.ones((5, 5), bool))
    canopy_nondvi = ndimage.binary_opening(canopy_nondvi, structure=np.ones((3, 3), bool)) & ~bld_x & in_box
    lowveg = vegpix & ~canopy & ~bld_x & ~water & in_box
    # canopy surface height: leaf-off returns are porous, so use the highest tall non-building return within 2 m
    hcan = np.where(canopy, ndimage.maximum_filter(np.where(tall_ok, np.nan_to_num(ndsm, nan=0), 0), size=5), 0)

    # distance to water (incl. coastline) on a 10 m grid that extends 4 km beyond the analysis grid
    m = 4000
    tf10 = from_origin(gx0 - m, gy1 + m, 10.0, 10.0)
    sh10 = (int((gy1 - gy0 + 2 * m) / 10), int((gx1 - gx0 + 2 * m) / 10))
    big_water = [w for w in gw["water"] if w.area >= 2000]          # ponds < 0.2 ha ignored for the distance term
    w10 = rasterize(big_water, sh10, tf10) | rasterize(gw["coast"], sh10, tf10, all_touched=True)
    d10 = ndimage.distance_transform_edt(~w10) * 10.0
    cx, cy = Transformer.from_crs(4326, utm, always_xy=True).transform(*spec["centre_ll"])

    np.savez_compressed(
        wd / "layers_1m.npz",
        valid=(valid & in_box).astype(np.uint8), in_box=in_box.astype(np.uint8),
        dtm=dtm.astype(np.float32), ndsm=np.nan_to_num(ndsm, nan=0).astype(np.float16),
        building=bld_x.astype(np.uint8), water=water.astype(np.uint8), bridge=bridge.astype(np.uint8),
        ndvi=np.nan_to_num(ndvi, nan=-1).astype(np.float16), canopy=canopy.astype(np.uint8),
        canopy_nondvi=canopy_nondvi.astype(np.uint8), lowveg=lowveg.astype(np.uint8), hcan=hcan.astype(np.float16),
        dist_water_10m=d10.astype(np.float32),
        meta=np.array(json.dumps(dict(gx0=gx0, gy0=gy0, gx1=gx1, gy1=gy1, utm=utm, tf10=list(tf10)[:6],
                                      centre_utm=[cx, cy], ndsm_min=a.ndsm_min, ndvi_min=ndvi_min))))
    ib = in_box.astype(bool)
    print(json.dumps(dict(canopy=float(canopy[ib].mean()), canopy_nondvi=float(canopy_nondvi[ib].mean()),
                          building=float(bld_x[ib].mean()), water=float(water[ib].mean()),
                          lowveg=float(lowveg[ib].mean()), valid=float(valid[ib].mean()))), flush=True)
    # quicklook (small PNG) of a 1.5 km window for visual checking of the canopy definition
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r0, c0 = H // 2 - 750, W // 2 - 750
    sl = (slice(r0, r0 + 1500), slice(c0, c0 + 1500))
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.3))
    rgb = np.clip(np.nan_to_num(cir[:, sl[0], sl[1]].transpose(1, 2, 0)) / 255, 0, 1)
    ax[0].imshow(rgb); ax[0].set_title("CIR orthophoto (NIR,R,G)")
    ax[1].imshow(np.nan_to_num(ndsm[sl], nan=0), vmin=0, vmax=25, cmap="viridis"); ax[1].set_title("nDSM (m)")
    cls = np.zeros(canopy[sl].shape, np.uint8)
    cls[bld_x[sl]] = 1; cls[water[sl]] = 2; cls[lowveg[sl]] = 3; cls[canopy[sl]] = 4
    from matplotlib.colors import ListedColormap
    ax[2].imshow(cls, cmap=ListedColormap(["#dddddd", "#b03030", "#3070c0", "#b5d98a", "#1b6b2a"]), vmin=0, vmax=4)
    ax[2].set_title("grey ground, red building, blue water, light green low veg, dark green canopy")
    for x in ax:
        x.set_axis_off()
    fig.tight_layout()
    (WORK.parent / "results" / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(WORK.parent / "results" / "figs" / f"layers_quicklook_{a.city}.png", dpi=70)


if __name__ == "__main__":
    main()
