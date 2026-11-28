"""Part 3 step 3: mechanism-matched predictors per scene (SOLWEIG shadow routine, CPU), PSF-weighted.

    SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 ${TREE_RL_PY_SOLWEIG:-python3} -I scripts/p3/p3_shade.py \
        --city rotterdam --sensor landsat

For every scene (sun azimuth / elevation of the scene) three shadow casts on the 1 m grid
(solweig.rustalgos.shadowing.calculate_shadows_wall_ht_25, the simulator's own routine):
  (a) terrain + buildings only                       -> bsh0 (1 sunlit, 0 shaded)
  (b) terrain + buildings + trees (canopy dtm+chm, trunk dtm+0.25 chm)  -> veg_sh, tree shade t = (1-veg_sh)(1-psi), psi 0.03
  (c) trees alone on a flat plane                    -> tree shadow at the actual positions on flat ground
Per-cell fields (fractions of the 1 m cell):
  TAS      open ground x bsh0 x t            tree-attributable shade on open ground (sunlit without trees)  [PRIMARY]
  TAS_imp / TAS_perv   the same on impervious / pervious (low vegetation) open ground
  BSO      open ground x (1 - bsh0)          open ground shaded by buildings/terrain (no trees)
  SUN_t    open ground x bsh0 x (1 - t)      open ground still sunlit with trees
  T_roof   roof x bsh0 x t                   tree shade on sunlit roofs           (redundant shade, diagnostic)
  T_bsh    open ground x (1 - bsh0) x t_flat tree shade (flat-plane approximation; the routine's veg_sh is already
           masked by building shadow) on building-shaded ground (redundant shade, diagnostic)
  TSPflat  (c) shade outside crowns on flat ground at the actual positions (includes mutual overlap)
  TSP      placement-free tree shadow potential: crowns segmented (watershed on the CHM); each crown taken as an isolated
           disc of its area, opaque from 0.25 h to h; shadow outside its own crown on flat ground (analytic table),
           spread uniformly over the crown's cells                                                 [control]
Static fields: canopy, bld, bh (building height x cell), water, imperv, lowveg, chm (x canopy cell), valid, dtm.
All fields: 1 m -> 10 m means -> Gaussian PSF (FWHM 100 m Landsat, 70 m ECOSTRESS; also stored without PSF) ->
sensor pixel means (30 m Landsat grid; ECOSTRESS: sampled at the 70 m tile pixel centres later).
Output: work/p3/<city>/shade_<sensor>.npz: static_<f>[_nopsf] (30 m), scene list, per-scene <f> stacks (30 m).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import CITIES, P3W  # noqa: E402

PSI = 0.03
TRUNK = 0.25
FWHM = dict(landsat=100.0, eco=70.0)
SCENE_FIELDS = ("TAS", "TAS_imp", "TAS_perv", "BSO", "SUN_t", "T_roof", "T_bsh", "TSPflat", "TSP")


def shadows(az, el, dsm, cdsm=None, tdsm=None):
    from solweig.rustalgos import shadowing
    lo = float(np.nanmin(dsm))
    mx = float(np.nanmax(dsm)) - lo if cdsm is None else max(float(np.nanmax(dsm)), float(np.nanmax(cdsm))) - lo
    if cdsm is not None:
        t = np.isfinite(cdsm)
        assert not (np.isfinite(tdsm) & ~t).any()
    if cdsm is None:
        r = shadowing.calculate_shadows_wall_ht_25(float(az), float(el), 1.0, mx, dsm, max_shadow_distance_m=1000.0)
        return np.asarray(r.bldg_sh), None
    r = shadowing.calculate_shadows_wall_ht_25(float(az), float(el), 1.0, mx, dsm, cdsm, tdsm, np.zeros_like(dsm),
                                              max_shadow_distance_m=1000.0)
    return np.asarray(r.bldg_sh), np.asarray(r.veg_sh)


def disc_table():
    """Area of the shadow of an isolated opaque disc column (radius 1, from offset a to b along the sun direction)
    outside the disc itself, on a 0.02 grid; f(a, b) for a in [0, 12], b in [a, 60]."""
    f = Path(__file__).resolve().parent / "_disc_table.npz"
    if f.exists():
        z = np.load(f)
        return z["A"], z["B"], z["F"]
    A = np.linspace(0, 12, 61)
    B = np.linspace(0, 60, 121)
    g = np.linspace(-1, 1, 401)
    X, Y = np.meshgrid(g, g)
    inside = X ** 2 + Y ** 2 <= 1
    F = np.zeros((A.size, B.size))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if b <= a:
                continue
            # union of unit discs centred on the x axis between a and b, intersected with the unit disc at 0
            xc = np.clip(X, a, b)
            ins = (X - xc) ** 2 + Y ** 2 <= 1
            overlap = (ins & inside).mean() * 4.0
            F[i, j] = np.pi + 2 * (b - a) - overlap
    np.savez(f, A=A, B=B, F=F)
    return A, B, F


def tsp_iso(lab, chm, el, table):
    A, B, F = table
    n = lab.max()
    if n == 0:
        return np.zeros(lab.shape, np.float32)
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(chm, np.float32), lab, idx)
    h = ndimage.maximum(chm, lab, idx)
    r = np.sqrt(np.maximum(area, 1) / np.pi)
    t = 1.0 / np.tan(np.radians(el))
    a = np.clip(TRUNK * h * t / r, A[0], A[-1])
    b = np.clip(h * t / r, B[0], B[-1])
    from scipy.interpolate import RegularGridInterpolator
    fi = RegularGridInterpolator((A, B), F, bounds_error=False, fill_value=None)
    sh = r ** 2 * np.maximum(fi(np.c_[a, b]), 0) * (1 - PSI)
    per_cell = np.concatenate([[0.0], sh / np.maximum(area, 1)]).astype(np.float32)
    return per_cell[lab]


def to_pixels(field, gshape, psf_sigma10):
    """1 m field -> 10 m means -> Gaussian PSF (sigma in 10 m cells; 0 = none) -> 30 m pixel means."""
    H, W = field.shape
    f10 = field[:H // 10 * 10, :W // 10 * 10].reshape(H // 10, 10, W // 10, 10).mean(axis=(1, 3))
    if psf_sigma10 > 0:
        f10 = ndimage.gaussian_filter(f10, psf_sigma10, mode="nearest")
    h3, w3 = gshape
    return f10[:h3 * 3, :w3 * 3].reshape(h3, 3, w3, 3).mean(axis=(1, 3)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True, choices=list(CITIES))
    ap.add_argument("--sensor", default="landsat", choices=("landsat",))
    a = ap.parse_args()
    from solweig.rustalgos import shadowing
    if shadowing.is_gpu_enabled():
        shadowing.disable_gpu()
    wd = P3W / a.city
    L = np.load(wd / "layers.npz")
    meta = json.loads(str(L["meta"]))
    valid = L["valid"].astype(bool)
    bld = L["bld"].astype(bool)
    can = L["canopy"].astype(bool)
    water = L["water"].astype(bool)
    imp = L["imperv"].astype(bool)
    perv = L["lowveg"].astype(bool)
    openg = (imp | perv)
    dtm = L["dtm"].astype(np.float32)
    bh = L["bh"].astype(np.float32)
    chm = L["chm"].astype(np.float32)
    H, W = dtm.shape
    gshape = (H // 30, W // 30)
    dsm0 = (dtm + bh).astype(np.float32)
    # SOLWEIG convention (SurfaceData.preprocess): canopy / trunk cells lower than 1 m above ground are NaN (no
    # vegetation), not ground height; absolute heights = terrain + relative height
    thr = 1.0
    cdsm = np.where(chm >= thr, dtm + chm, np.nan).astype(np.float32)
    tdsm = np.where(TRUNK * chm >= thr, dtm + TRUNK * chm, np.nan).astype(np.float32)
    cflat = np.where(chm >= thr, chm, np.nan).astype(np.float32)
    tflat = np.where(TRUNK * chm >= thr, TRUNK * chm, np.nan).astype(np.float32)
    flat = np.zeros_like(dtm)
    sig = FWHM[a.sensor] / 2.3548 / 10.0
    out = {}
    stat = dict(canopy=can, bld=bld, bh=bh * bld, water=water, imperv=imp, lowveg=perv, chm=chm * can, valid=valid,
                dtm=dtm, openg=openg)
    for k, v in stat.items():
        v = v.astype(np.float32)
        out[f"static_{k}"] = to_pixels(v, gshape, sig)
        out[f"static_{k}_nopsf"] = to_pixels(v, gshape, 0)
    # scenes
    rows = list(csv.DictReader((wd / "landsat" / "scenes.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["status"] == "used"]
    t0 = time.time()
    lab = L["crown"].astype(np.int32)
    table = disc_table()
    out["n_crowns"] = np.array(int(lab.max()))
    stacks = {f: [] for f in SCENE_FIELDS}
    stacks_np = {f: [] for f in SCENE_FIELDS}
    # scenes are grouped on a 3 deg azimuth x 2 deg elevation lattice; one set of shadow casts per group at the
    # group's mean sun position (max. error ~1.5 deg az / 1 deg el; the scene list keeps every scene)
    keyf = lambda r: (round(float(r["sun_azimuth"]) / 3), round(float(r["sun_elevation"]) / 2))  # noqa: E731
    groups = {}
    for r in rows:
        groups.setdefault(keyf(r), []).append(r)
    gfields, gfields_np = {}, {}
    for i, (key, grp) in enumerate(groups.items()):
        az = float(np.mean([float(r["sun_azimuth"]) for r in grp]))
        el = float(np.mean([float(r["sun_elevation"]) for r in grp]))
        bsh0, _ = shadows(az, el, dsm0)
        _, vsh = shadows(az, el, dsm0, cdsm, tdsm)
        t = (1.0 - vsh) * (1.0 - PSI)
        _, vflat = shadows(az, el, flat, cflat, tflat)
        tf = (1.0 - vflat) * (1.0 - PSI) * (~can) * valid
        f = dict(TAS=openg * bsh0 * t, TAS_imp=imp * bsh0 * t, TAS_perv=perv * bsh0 * t, BSO=openg * (1 - bsh0),
                 SUN_t=openg * bsh0 * (1 - t), T_roof=bld * bsh0 * t, T_bsh=openg * (1 - bsh0) * (1.0 - vflat) * (1.0 - PSI), TSPflat=tf,
                 TSP=tsp_iso(lab, chm, el, table))
        gfields[key] = {k: to_pixels(v.astype(np.float32), gshape, sig) for k, v in f.items()}
        gfields_np[key] = {k: to_pixels(v.astype(np.float32), gshape, 0) for k, v in f.items()}
        del f, bsh0, vsh, t, vflat, tf
        print(f"{a.city} group {i + 1}/{len(groups)} ({len(grp)} scenes) az {az:.1f} el {el:.1f} {time.time() - t0:.0f}s",
              flush=True)
    for r in rows:
        for k in SCENE_FIELDS:
            stacks[k].append(gfields[keyf(r)][k])
            stacks_np[k].append(gfields_np[keyf(r)][k])
    for k in SCENE_FIELDS:
        out[k] = np.stack(stacks[k])
        out[k + "_nopsf"] = np.stack(stacks_np[k])
    out["scenes"] = np.array([r["scene"] for r in rows])
    out["sun"] = np.array([[float(r["sun_azimuth"]), float(r["sun_elevation"])] for r in rows])
    out["meta"] = np.array(json.dumps(dict(meta, fwhm=FWHM[a.sensor], psi=PSI, trunk=TRUNK, gshape=list(gshape))))
    np.savez_compressed(wd / f"shade_{a.sensor}.tmp.npz", **out)
    (wd / f"shade_{a.sensor}.tmp.npz").replace(wd / f"shade_{a.sensor}.npz")
    print("done", a.city, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
