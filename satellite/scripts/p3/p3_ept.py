"""Part 3 step 1 (USA): USGS 3DEP point cloud (EPT, AWS usgs-lidar-public, public domain, no account) -> 1 m grids.

    ${TREE_RL_PY_LIDAR:-python3} -I scripts/p3/p3_ept.py --city phoenix [--workers 8]

Window = Part 3 box +- 150 m (enough for shadows and the PSF; the rest of the Landsat grid stays invalid).
Only octree nodes intersecting the window are fetched (all depths = full density). LAZ files are data only.
Two passes over the points (lazrs decode in worker processes):
  pass 1 -> dsm (max of non-noise, non-wire returns), dtm (mean of class-2 ground), vmax (max of class 3/4/5),
            n_bld (class-6 returns), n_all, n_first, n_first_multi, n_ground, gps time range, class histogram
  pass 2 (after filling the DTM) -> counts of non-ground, non-building, non-noise returns in height bands above
            ground [0.5,3) [3,5) [5,10) [10,20) [20,inf) m, and of class 3/4/5 returns in the same bands
            (vertical structure for the multi-layer test).
Output: work/p3/<city>/ept_grids.npz on the city's 1 m grid (UTM, origin = Landsat grid.txt), ept_stats.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import CITIES, DOWNLOAD, P3W, fetch, http_get, log_download  # noqa: E402

BASE = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/"
LIC = "Public domain (USGS 3DEP; AWS Open Data bucket usgs-lidar-public, no account)"
PROJECT = dict(phoenix="AZ_MaricopaPinal_1_2020", tucson="AZ_PimaCo_2_2021", las_vegas="NV_ClarkCo_2_B22",
               albuquerque="NM_MRCOG_B1_2018", el_paso="USGS_LPC_TX_RioGrand_FTWhit_2014_LAS_2016",
               denver="CO_DRCOG_2_2020", salt_lake="USGS_LPC_UT_Wasatch_L4_2013_LAS_2016",
               sacramento="USGS_LPC_CA_NoCAL_Wildfires_B5a_2018", los_angeles="CA_LosAngeles_1_B23",
               houston="TX_Coastal_B1_2018", new_orleans="LA_2021GNO_1_C22",
               miami="FL_TopobathyFLKeysNOAA_Hydroflattened_2019", atlanta="GA_Statewide_B2_2018",
               washington="USGS_LPC_MD_VA_Sandy_NCR_2014_LAS_2015", chicago="USGS_LPC_IL_4County_Cook_2017_LAS_2019",
               minneapolis="MN_CentralMissRiver_4_B22",
               denver_e1="USGS_LPC_CO_SoPlatteRiver_Lot5_2013_LAS_2015",
               los_angeles_e1="USGS_LPC_CA_LosAngeles_2016_LAS_2018",
               las_vegas_e1="USGS_LPC_NV_LasVegas_QL1_2016_LAS_2018",
               lausd_he="CA_LosAngeles_1_B23", lausd_be="CA_LosAngeles_1_B23", lausd_se="CA_LosAngeles_1_B23")
LAS_MAGIC = (b"LASF",)
BANDS = (0.5, 3.0, 5.0, 10.0, 20.0, 1e9)
MARGIN = 150


def grid_of(city):
    from p3_cities import grid
    return grid(city)


def _read(path, utm, gx0, gy1, W, H):
    import laspy
    from pyproj import Transformer
    las = laspy.read(path)
    X, Y = Transformer.from_crs("EPSG:3857", f"EPSG:{utm}", always_xy=True).transform(np.asarray(las.x), np.asarray(las.y))
    c = np.floor(X - gx0).astype(np.int64)
    r = np.floor(gy1 - Y).astype(np.int64)
    ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    return (las, ok, (r * W + c)[ok])


def pass1(args):
    path, utm, gx0, gy1, W, H = args
    las, ok, idx = _read(path, utm, gx0, gy1, W, H)
    if idx.size == 0:
        return None
    cls = np.asarray(las.classification, np.uint8)[ok]
    rn = np.asarray(las.return_number)[ok]
    nr = np.asarray(las.number_of_returns)[ok]
    Z = np.asarray(las.z, np.float32)[ok]
    gt = np.asarray(las.gps_time)[ok]
    keep = ~np.isin(cls, (7, 18, 13, 14, 15, 16))

    def cnt(ii):                                   # compact (cell, count) pairs: cost ~ number of points
        u, c = np.unique(ii, return_counts=True)
        return u, c.astype(np.int32)

    def zmax(ii, zz):
        if ii.size == 0:
            return ii, zz
        o = np.lexsort((-zz, ii))
        ii, zz = ii[o], zz[o]
        first = np.r_[True, ii[1:] != ii[:-1]]
        return ii[first], zz[first]

    g = cls == 2
    gu, ginv = np.unique(idx[g], return_inverse=True)
    out = dict(dsm=zmax(idx[keep], Z[keep]), veg=zmax(idx[np.isin(cls, (3, 4, 5))], Z[np.isin(cls, (3, 4, 5))]),
               g=(gu, np.bincount(ginv).astype(np.int32)), gsum=(gu, np.bincount(ginv, weights=Z[g])),
               b=cnt(idx[cls == 6]), all=cnt(idx[keep]), f=cnt(idx[keep & (rn == 1)]),
               fm=cnt(idx[keep & (rn == 1) & (nr > 1)]),
               hist=np.bincount(cls, minlength=256), tmin=float(gt.min()), tmax=float(gt.max()))
    return out


def pass2(args):
    path, utm, gx0, gy1, W, H, dtm_path = args
    dtm = np.load(dtm_path, mmap_mode="r")
    las, ok, idx = _read(path, utm, gx0, gy1, W, H)
    if idx.size == 0:
        return None
    cls = np.asarray(las.classification, np.uint8)[ok]
    Z = np.asarray(las.z, np.float32)[ok]
    hag = Z - dtm.ravel()[idx]
    nonveg = np.isin(cls, (2, 6, 7, 9, 17, 18, 13, 14, 15, 16))
    res = {}
    for name, m in (("o", ~nonveg & np.isfinite(hag)), ("v", np.isin(cls, (3, 4, 5)) & np.isfinite(hag))):
        b = np.digitize(hag[m], BANDS) - 1           # -1 below 0.5 m
        ii = idx[m]
        for k in range(len(BANDS) - 1):
            s = b == k
            if s.any():
                u, cnt = np.unique(ii[s], return_counts=True)
                res[f"{name}{k}"] = (u, cnt)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(PROJECT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-gb", type=float, default=6.0)
    a = ap.parse_args()
    spec = CITIES[a.city]
    proj = PROJECT[a.city]
    gx0, gy0, gx1, gy1, utm = grid_of(a.city)
    W, H = int(gx1 - gx0), int(gy1 - gy0)
    x0, y0, x1, y1 = spec["box"]
    x0, y0, x1, y1 = x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN
    d = DOWNLOAD / a.city / "ept"
    note = f"USGS 3DEP {proj} (EPT)"
    ept = json.loads(fetch(a.city, d / "ept.json", BASE + proj + "/ept.json", LIC, (b"{",), note=note).read_text("utf-8"))
    if str(ept["srs"].get("horizontal")) != "3857" or ept.get("dataType") != "laszip":
        raise SystemExit(f"unexpected EPT srs/dataType {ept['srs']}")
    B = ept["bounds"]
    from pyproj import Transformer
    t = Transformer.from_crs(f"EPSG:{utm}", "EPSG:3857", always_xy=True)
    ex, ey = np.meshgrid(np.linspace(x0, x1, 31), np.linspace(y0, y1, 31))
    qx, qy = t.transform(ex.ravel(), ey.ravel())
    q = (min(qx), min(qy), max(qx), max(qy))

    def hit(D, X, Y):
        s = (B[3] - B[0]) / 2 ** D
        return B[0] + X * s < q[2] and B[0] + (X + 1) * s > q[0] and B[1] + Y * s < q[3] and B[1] + (Y + 1) * s > q[1]

    def hier(key):
        f = fetch(a.city, d / "hierarchy" / f"{key}.json", BASE + proj + f"/ept-hierarchy/{key}.json", LIC, (b"{",),
                  note=note + " hierarchy", pause=0.02)
        return json.loads(f.read_text("utf-8"))

    nodes = {}

    def walk(h, key):
        D, X, Y, Z = map(int, key.split("-"))
        if key not in h or not hit(D, X, Y):
            return
        if h[key] == -1:
            h = hier(key)
        if h[key] > 0:
            nodes[key] = h[key]
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    walk(h, f"{D + 1}-{2 * X + dx}-{2 * Y + dy}-{2 * Z + dz}")

    walk(hier("0-0-0-0"), "0-0-0-0")
    npts = sum(nodes.values())
    est_gb = npts * 7.0 / 1e9
    print(f"{a.city} {proj}: {len(nodes)} nodes, {npts / 1e6:.0f} M points, ~{est_gb:.1f} GB", flush=True)
    if est_gb > a.max_gb:
        raise SystemExit(f"estimated {est_gb:.1f} GB > --max-gb")
    todo = [k for k in sorted(nodes) if not (d / "data" / f"{k}.laz").exists()]

    def get(k):
        blob = http_get(BASE + proj + f"/ept-data/{k}.laz", timeout=300)
        if not blob.startswith(LAS_MAGIC):
            raise RuntimeError(f"unexpected content for node {k}")
        f = d / "data" / f"{k}.laz"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".laz.part")
        tmp.write_bytes(blob)
        tmp.replace(f)
        return k, f
    got = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex_:
        for i, (k, f) in enumerate(ex_.map(get, todo)):
            log_download(a.city, f, BASE + proj + f"/ept-data/{k}.laz", LIC, note + f" node {k}")
            got += f.stat().st_size
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)} nodes, {got / 1e6:.0f} MB", flush=True)
    files = [d / "data" / f"{k}.laz" for k in sorted(nodes)]
    n = W * H
    dsm = np.full(n, -np.inf, np.float32)
    vmax = np.full(n, -np.inf, np.float32)
    gsum = np.zeros(n, np.float64)
    cnt = {k: np.zeros(n, np.int32) for k in ("g", "b", "all", "f", "fm")}
    hist = np.zeros(256, np.int64)
    tmin, tmax = np.inf, -np.inf
    with ProcessPoolExecutor(max_workers=min(a.workers, 6)) as pool:
        for i, o in enumerate(pool.map(pass1, [(f, utm, gx0, gy1, W, H) for f in files], chunksize=4)):
            if o is None:
                continue
            u, z = o["dsm"]
            dsm[u] = np.maximum(dsm[u], z)
            u, z = o["veg"]
            vmax[u] = np.maximum(vmax[u], z)
            u, z = o["gsum"]
            gsum[u] += z
            for k in ("g", "b", "all", "f", "fm"):
                u, c = o[k]
                cnt[k][u] += c
            hist += o["hist"]
            tmin, tmax = min(tmin, o["tmin"]), max(tmax, o["tmax"])
            if (i + 1) % 500 == 0:
                print(f"  pass1 {i + 1}/{len(files)}", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        dtm = np.where(cnt["g"] > 0, gsum / np.maximum(cnt["g"], 1), np.nan).astype(np.float32).reshape(H, W)
    # fill DTM gaps (under buildings, dense canopy) by inverse-distance fill inside the fetched window
    from rasterio.fill import fillnodata
    win = np.zeros((H, W), bool)
    c0, c1 = int(x0 - gx0), int(x1 - gx0)
    r0, r1 = int(gy1 - y1), int(gy1 - y0)
    win[max(r0, 0):r1, max(c0, 0):c1] = True
    have = np.isfinite(dtm)
    dtm_f = fillnodata(np.where(have, dtm, 0).astype(np.float32), mask=have.astype(np.uint8), max_search_distance=300)
    dtm_f[~win] = np.nan
    wd = P3W / a.city
    wd.mkdir(parents=True, exist_ok=True)
    tmpd = wd / "dtm_tmp.npy"
    np.save(tmpd, dtm_f)
    bands = {f"{p}{k}": np.zeros(n, np.uint16) for p in "ov" for k in range(len(BANDS) - 1)}
    with ProcessPoolExecutor(max_workers=min(a.workers, 6)) as pool:
        for i, o in enumerate(pool.map(pass2, [(f, utm, gx0, gy1, W, H, str(tmpd)) for f in files], chunksize=4)):
            if not o:
                continue
            for k, (u, c) in o.items():
                bands[k][u] = np.minimum(bands[k][u].astype(np.int64) + c, 65535).astype(np.uint16)
            if (i + 1) % 500 == 0:
                print(f"  pass2 {i + 1}/{len(files)}", flush=True)
    tmpd.unlink()
    dsm[~np.isfinite(dsm)] = np.nan
    vmax[~np.isfinite(vmax)] = np.nan

    def gps_date(tt):
        return (datetime.datetime(1980, 1, 6) + datetime.timedelta(seconds=tt + 1e9)).date().isoformat()
    stats = dict(project=proj, nodes=len(nodes), points=int(hist.sum()),
                 class_hist={int(i): int(v) for i, v in enumerate(hist) if v},
                 points_per_m2_window=float(hist.sum() / ((x1 - x0) * (y1 - y0))),
                 gps_date_min=gps_date(tmin) if np.isfinite(tmin) else None,
                 gps_date_max=gps_date(tmax) if np.isfinite(tmax) else None,
                 download_bytes=int(sum(f.stat().st_size for f in files)), window=[x0, y0, x1, y1], bands=list(BANDS))
    np.savez_compressed(wd / "ept_grids.tmp.npz", dsm=dsm.reshape(H, W), dtm=dtm_f, dtm_raw=dtm, win=win,
                        vmax=vmax.reshape(H, W), **{f"n_{k}": v.reshape(H, W) for k, v in cnt.items()},
                        **{f"band_{k}": v.reshape(H, W) for k, v in bands.items()})
    (wd / "ept_grids.tmp.npz").replace(wd / "ept_grids.npz")
    (wd / "ept_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats)[:600], flush=True)


if __name__ == "__main__":
    main()
