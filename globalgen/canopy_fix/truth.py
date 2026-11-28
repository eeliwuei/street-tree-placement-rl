# -*- coding: utf-8 -*-
"""Step 1 (truth): airborne LiDAR -> 1 m canopy height truth (same rules as the citygen LiDAR sites).

Per LiDAR city window (2 km x 2 km):
  * USGS 3DEP point cloud (EPT): gridded with citygen's ept_grid (max of first returns = DSM, mean of ground points =
    DTM); vegetation test = vegetation classes 3/4/5 (if present) > multi-return share > ground-point share (as for
    Phoenix); buildings = Overture footprints + LiDAR building class 6 + structures that fail the vegetation test, are
    taller than 2.5 m and form patches >= 30 cells (carports, shade roofs, missing buildings) + facades of tall
    buildings; then citygen's split_surface (1 m wall ring outside footprints = building, vegetation patches < 4 cells
    removed) gives the CDSM.
  * IGN LiDAR HD (France): 0.5 m MNS/MNT (WMS-R) -> 1 m; outside footprints nDSM >= 2 m = vegetation (same raster
    rule as Marseille and Amsterdam).
  * LINZ (New Zealand): 1 m DSM/DEM COG; same raster rule.
  * citygen test cities: the 10 LiDAR sites in multisite/sites/<city>_t*/ are read directly (exactly the truth of
    VALIDATION.md).
Output work/<window key>/truth.npz:
  cdsm (vegetation height, 0 = not vegetation), bld (buildings incl. LiDAR structures), struct (LiDAR structures outside
  Overture footprints), valid (cells with LiDAR data used in evaluation), ndsm, meta (flight dates, vegetation rule,
  point density).

    "${TREE_RL_PY_LIDAR:-python3}" -I globalgen/canopy_fix/truth.py --cities lyon ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

C.use_own_manifest()
sys.path.insert(0, str(C.ROOT / "citygen"))
import make_city_sites as CG  # noqa: E402

CG.DOWNLOAD = C.DL / "lidar"                          # redirect citygen's download functions to this folder


class Man:
    """Same interface as citygen.Manifest (add / save); writes this folder's manifest.jsonl with sha256."""

    def __init__(self, city, source):
        self.city, self.source = city, source

    def add(self, path, url, licence, note="", save=True, **more):
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        C.log(self.source, url, Path(path).stat().st_size, note=note, city=self.city, kind="file", licence=licence,
              sha256=h)

    def save(self):
        pass


def load_inputs(city):
    g = C.window_grid(city)
    z = np.load(C.WORK / C.wkey(city, g) / "inputs.npz", allow_pickle=False)
    return g, {k: z[k] for k in z.files}


def plane_residual(z, k=5):
    """RMS residual (m) of a least-squares plane fit in the k x k window of each cell. The window coordinates are
    symmetric and orthogonal, so it can be computed with filters directly."""
    from scipy import ndimage
    z = z.astype(np.float64)
    r = k // 2
    u = np.arange(-r, r + 1, dtype=np.float64)
    U, V = np.meshgrid(u, u)
    n = k * k
    mz = ndimage.uniform_filter(z, k, mode="nearest")
    mzz = ndimage.uniform_filter(z * z, k, mode="nearest")
    # correlation (not convolution): sum(U * z) / sum(U^2)
    bu = ndimage.correlate(z, U, mode="nearest") / (U ** 2).sum()
    bv = ndimage.correlate(z, V, mode="nearest") / (V ** 2).sum()
    var = mzz - mz ** 2 - bu ** 2 * (U ** 2).sum() / n - bv ** 2 * (V ** 2).sum() / n
    return np.sqrt(np.maximum(var, 0)).astype(np.float32)


def ept_truth(city, spec, g, inp, max_mb=1500.0):
    from scipy import ndimage
    s = dict(spec, epsg=g.epsg, ept_project=spec["project"])
    x0, y0, x1, y1 = int(g.x0), int(g.y0), int(g.x1), int(g.y1)
    cache = C.WORK / C.wkey(city, g) / "ept_grid.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        G = {k: z[k] for k in z.files if k != "stats"}
        G["stats"] = json.loads(str(z["stats"]))
    else:
        G = CG.ept_grid(city, s, x0, y0, x1, y1, Man(city, "usgs_3dep_ept"), max_mb=max_mb, workers=6)
        np.savez_compressed(cache, **{k: v for k, v in G.items() if k != "stats"}, stats=json.dumps(G["stats"]))
    st = G["stats"]
    valid = np.isfinite(G["dtm"]) | np.isfinite(G["dsm"])
    valid = ndimage.binary_closing(valid, structure=np.ones((3, 3), bool), iterations=3)
    dtm = CG.fill_nan(G["dtm"])
    dsm = np.maximum(CG.fill_nan(G["dsm"]), dtm)
    nd = dsm - dtm
    hist = {int(k): v for k, v in st["class_hist"].items()}
    if sum(hist.get(c, 0) for c in (3, 4, 5)) > 0.02 * st["points_in_window"]:
        veg_ok = (G["vmax"] - dtm) >= 2.0
        rule = "vegetation classes 3/4/5"
    elif G["fr_multi"].sum() > 0:
        k = np.ones((3, 3))
        ratio = ndimage.convolve(G["fr_multi"].astype(float), k, mode="nearest") / np.maximum(
            ndimage.convolve(G["fr_n"].astype(float), k, mode="nearest"), 1.0)
        veg_ok = ndimage.binary_opening((ratio >= 0.3) & (nd >= 2.0), structure=np.ones((3, 3), bool))
        rule = "multi-return ratio >= 0.3 (3x3), opened 3x3"
    else:
        k = np.ones((3, 3))
        gfr = ndimage.convolve(G["gnd_n"].astype(float), k, mode="nearest") / np.maximum(
            ndimage.convolve(G["all_n"].astype(float), k, mode="nearest"), 1.0)
        veg_ok = ndimage.binary_opening((gfr >= 0.05) & (nd >= 2.0), structure=np.ones((3, 3), bool))
        holes = ndimage.binary_fill_holes(veg_ok) & ~veg_ok
        hl, nh = ndimage.label(holes)
        hs = ndimage.sum(holes, hl, index=np.arange(1, nh + 1))
        veg_ok |= holes & (np.concatenate([[0], hs])[hl] < 30) & (nd >= 2.0)
        rule = "ground-point share >= 0.05 (3x3), opened 3x3, holes < 30 filled"
    fp = inp["footprint"].astype(bool)
    if not rule.startswith("vegetation classes"):
        # The return rules fail on dense tropical canopy (foliage too dense: single returns and no ground points; in
        # San Juan 9 % of cells became "structure", 67 % of them with Sentinel-2 NDVI > 0.5). Extra LiDAR-only test:
        # canopy surfaces are rough, roofs / carports are planar. 5x5 plane-fit residual >= 0.4 m, nDSM >= 2 m and
        # more than 2 m from Overture footprints -> also vegetation.
        rough = plane_residual(dsm, 5)
        far = ~ndimage.binary_dilation(fp, structure=np.ones((3, 3), bool), iterations=2)
        veg_ok = veg_ok | ((nd >= 2.0) & (rough >= 0.4) & far)
        rule += "; + rough canopy (5x5 plane residual >= 0.4 m, > 2 m from footprints)"
    bridge = G["top"] == 17
    bld6 = (G["top"] == 6) & (nd >= 2.0)
    cand = (bld6 | ((nd >= 2.5) & ~veg_ok)) & ~fp & ~bridge
    cand = ndimage.binary_opening(cand, structure=np.ones((3, 3), bool))
    lab, nl = ndimage.label(cand, structure=np.ones((3, 3), bool))
    size = ndimage.sum(cand, lab, index=np.arange(1, nl + 1))
    struct = cand & (np.concatenate([[0], size])[lab] >= 30)
    bld = fp | struct
    tall_b = bld & (nd > 15.0)
    near = ndimage.binary_dilation(tall_b, structure=np.ones((3, 3), bool), iterations=3)
    facade = ~bld & (nd >= 2.0) & ((nd > 30.0) | (near & (nd > 15.0))) & ~bridge
    veg_ok = veg_ok & ~facade
    bld = bld | facade
    _, _, cdsm, bld = CG.split_surface(dsm, dtm, bld, bridge, edge_m=1, veg_min_cells=4, veg_ok=veg_ok)
    return dict(cdsm=cdsm, bld=bld, struct=struct & ~fp, valid=valid, ndsm=nd.astype(np.float32),
                veg_ok=veg_ok, meta=dict(rule=rule, **{k: st[k] for k in ("points_per_m2", "gps_date_min",
                                                                           "gps_date_max", "class_hist",
                                                                           "download_bytes")}))


def raster_truth(city, spec, g, inp):
    """IGN (WMS-R 0.5 m) or LINZ (1 m COG)."""
    x0, y0, x1, y1 = int(g.x0), int(g.y0), int(g.x1), int(g.y1)
    if spec["provider"] == "ign":
        s = dict(provider="ign")
        dsm05, dtm05 = CG.download_lidar(city, s, x0, y0, x1, y1, Man(city, "ign_lidar_hd"))
        dsm_raw, dtm_raw = CG.to_1m(dsm05), CG.to_1m(dtm05)
        meta = dict(rule="IGN LiDAR HD MNS/MNT 0.5 m -> 1 m mean; outside footprint nDSM >= 2 m = vegetation",
                    source=CG.PROVIDERS["ign"]["name"])
    else:
        dsm_raw, dtm_raw, meta = linz_rasters(city, g)
    valid = np.isfinite(dsm_raw) & np.isfinite(dtm_raw)
    dtm = CG.fill_nan(dtm_raw)
    dsm = np.where(np.isfinite(dsm_raw), dsm_raw, dtm)
    nd = dsm - dtm
    fp = inp["footprint"].astype(bool)
    bridge = np.zeros(fp.shape, bool)
    _, _, cdsm, bld = CG.split_surface(dsm, dtm, fp, bridge, edge_m=1, veg_min_cells=4, veg_ok=None)
    # facades of tall buildings (as in the EPT rule): "vegetation" > 15 m within 3 m of a > 15 m building, or > 30 m,
    # is not vegetation
    from scipy import ndimage
    near = ndimage.binary_dilation(bld & (nd > 15), structure=np.ones((3, 3), bool), iterations=3)
    fac = (cdsm > 0) & ((nd > 30) | (near & (nd > 15)))
    cdsm = np.where(fac, 0, cdsm).astype(np.float32)
    bld = bld | fac
    return dict(cdsm=cdsm, bld=bld, struct=np.zeros(fp.shape, bool), valid=valid, ndsm=nd.astype(np.float32),
                veg_ok=np.ones(fp.shape, bool), meta=meta)


LINZ = "https://nz-elevation.s3-ap-southeast-2.amazonaws.com/auckland/auckland-part-1_2024/{kind}_1m/2193/"
LINZ_LIC = "CC BY 4.0 (Toitū Te Whenua Land Information New Zealand; nz-elevation AWS Open Data, no account)"


def linz_rasters(city, g):
    import urllib.request
    from gg_common import cog_read
    out = {}
    for kind in ("dsm", "dem"):
        base = LINZ.format(kind=kind)
        col = json.loads(urllib.request.urlopen(urllib.request.Request(base + "collection.json",
                                                                       headers={"User-Agent": C.UA}), timeout=60).read())
        C.log("linz_nz_elevation", base + "collection.json", 0, note="collection", city=city, kind="listing",
              licence=LINZ_LIC)
        bb = g.lonlat_bbox(margin=10)
        acc = np.full(g.shape, np.nan, np.float32)
        for l in col["links"]:
            if l["rel"] != "item":
                continue
            u = base + l["href"].lstrip("./")
            it = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": C.UA}),
                                                   timeout=60).read())
            b = it["bbox"]
            if b[0] > bb[2] or b[2] < bb[0] or b[1] > bb[3] or b[3] < bb[1]:
                continue
            href = it["assets"]["visual"]["href"] if "visual" in it["assets"] else next(
                a["href"] for a in it["assets"].values() if a["href"].endswith(".tiff") or a["href"].endswith(".tif"))
            if href.startswith("./"):
                href = base + href[2:]
            a, _ = cog_read(href, g, "linz_nz_elevation", resampling="bilinear", city=city)
            acc = np.where(np.isnan(acc), a, acc)
        out[kind] = acc
    return out["dsm"], out["dem"], dict(rule="LINZ DSM/DEM 1 m (auckland-part-1_2024, Apr-Jun 2024); outside "
                                             "footprint nDSM >= 2 m = vegetation", source=LINZ)


def citygen_truth(city, g, inp):
    """Test cities: mosaic the 10 citygen LiDAR sites back into the window; all other cells valid = False."""
    import rasterio
    cd = np.zeros(g.shape, np.float32)
    bl = np.zeros(g.shape, bool)
    va = np.zeros(g.shape, bool)
    nd = np.zeros(g.shape, np.float32)
    names = []
    for sj in sorted(C.SITES.glob(f"{city}_t*/site.json")):
        n = json.loads(sj.read_text(encoding="utf-8"))
        if n.get("generator") != "citygen" or n.get("city") != city:
            continue
        x0, y0, x1, y1 = n["window"]
        r, c = int(g.y1 - y1), int(x0 - g.x0)
        sl = (slice(r, r + 300), slice(c, c + 300))
        rd = {}
        for k in ("DSM", "DEM", "CDSM"):
            with rasterio.open(sj.parent / f"{k}.tif") as s:
                rd[k] = s.read(1).astype(np.float32)
        cdsm = np.nan_to_num(rd["CDSM"])
        cd[sl] = cdsm
        bl[sl] = (rd["DSM"] - rd["DEM"]) >= 2
        nd[sl] = np.maximum(rd["DSM"], rd["DEM"] + cdsm) - rd["DEM"]
        va[sl] = True
        names.append(sj.parent.name)
    return dict(cdsm=cd, bld=bl, struct=np.zeros(g.shape, bool), valid=va, ndsm=nd, veg_ok=np.ones(g.shape, bool),
                meta=dict(rule="citygen LiDAR sites (VALIDATION.md truth)", sites=names))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", required=True)
    ap.add_argument("--max-mb", type=float, default=1500.0)
    a = ap.parse_args()
    for city in a.cities:
        t0 = time.time()
        try:
            spec = C.CITIES[city]
            g, inp = load_inputs(city)
            d = C.WORK / C.wkey(city, g)
            if (d / "truth.npz").exists():
                print(city, "exists")
                continue
            if spec["provider"] == "ept":
                T = ept_truth(city, spec, g, inp, a.max_mb)
            elif spec["provider"] in ("ign", "linz"):
                T = raster_truth(city, spec, g, inp)
            else:
                T = citygen_truth(city, g, inp)
            meta = T.pop("meta")
            v = T["valid"]
            meta.update(canopy_frac=float((T["cdsm"][v] > 0).mean()), bld_frac=float(T["bld"][v].mean()),
                        struct_frac=float(T["struct"][v].mean()), valid_frac=float(v.mean()),
                        seconds=round(time.time() - t0))
            np.savez_compressed(d / "truth.tmp.npz", **T, meta=json.dumps(meta))
            (d / "truth.tmp.npz").replace(d / "truth.npz")
            print(city, json.dumps({k: meta[k] for k in meta if k != "class_hist"}), flush=True)
        except Exception as e:                        # noqa: BLE001
            traceback.print_exc()
            print(city, "FAILED", repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
