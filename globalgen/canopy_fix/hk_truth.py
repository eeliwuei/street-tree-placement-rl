# -*- coding: utf-8 -*-
"""Hong Kong (Sha Tin): extra whole-city held-out test (the only city LiDAR truth outside the US/EU/New Zealand found
that needs no login).

Data: Zenodo record 13311916 "Hong Kong Annotated Airborne LiDAR Point Clouds" (CC BY 4.0; original LiDAR from the
Hong Kong Government, CEDD). validation.zip holds 5 classified point clouds of 750 m x 600 m (1 other / 2 ground /
3 tree / 4 building) in tile-local coordinates.
Georeferencing: the building-point raster of each tile is FFT cross-correlated with Overture building footprints
(EPSG:2326 Hong Kong 1980 Grid, 1 m) and the peak position is taken; peak sharpness and the IoU after placement are
recorded, and tiles with too low IoU are dropped.
Truth (same rules as citygen): canopy = highest tree-class return - ground >= 2 m, excluding buildings and their 1 m
outer ring; patches < 4 cells removed.
    "${TREE_RL_PY_GLOBAL:-python3}" -I globalgen/canopy_fix/hk_truth.py
        -> <data root>/globalgen/canopy_fix/work/hongkong_*/truth.npz (then raw inputs / S2, make_dataset, predict,
           evaluate)
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

C.use_own_manifest()
import gg_sources as S  # noqa: E402
from gg_common import Grid  # noqa: E402

ZIP = C.DL / "hk_zenodo" / "validation.zip"
EPSG = 2326
SEARCH = (832000, 822000, 842000, 832000)     # Sha Tin area (HK1980 grid), 10 km x 10 km search window
DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4"), ("nr", "<f4"), ("rn", "<f4"), ("c", "<i4")])


def tiles():
    z = zipfile.ZipFile(ZIP)
    for n in sorted(x for x in z.namelist() if x.endswith(".ply")):
        f = z.open(n)
        h = b""
        while b"end_header" not in h:
            h += f.readline()
        yield Path(n).stem, np.frombuffer(f.read(), dtype=DT)


def grid_tile(a, W=750, H=600):
    """Local coordinates -> 1 m rasters: building mask, tree top, mean ground, highest point."""
    c = np.clip(np.floor(a["x"]).astype(int), 0, W - 1)
    r = np.clip(H - 1 - np.floor(a["y"]).astype(int), 0, H - 1)
    idx = r * W + c
    n = H * W
    out = {}
    for name, cls in (("bld", 4), ("tree", 3), ("gnd", 2)):
        m = a["c"] == cls
        top = np.full(n, -np.inf, np.float32)
        np.maximum.at(top, idx[m], a["z"][m])
        out[name] = top.reshape(H, W)
    g = a["c"] == 2
    s = np.bincount(idx[g], weights=a["z"][g], minlength=n)
    k = np.bincount(idx[g], minlength=n)
    out["dtm"] = np.where(k > 0, s / np.maximum(k, 1), np.nan).reshape(H, W).astype(np.float32)
    return out


def main():
    from rasterio import features
    from scipy import ndimage
    sg = Grid(EPSG, *SEARCH)
    bl, _ = S.overture_buildings(sg, "hongkong")
    fp = features.rasterize([(b["geom"], 1) for b in bl], out_shape=sg.shape, transform=sg.transform, fill=0,
                            dtype="uint8").astype(np.float32)
    print("overture buildings", len(bl), fp.mean(), flush=True)
    F = np.fft.rfft2(fp - fp.mean())
    placed = {}
    for name, a in tiles():
        T = grid_tile(a)
        b = np.isfinite(T["bld"]).astype(np.float32)
        tpl = np.zeros(sg.shape, np.float32)
        tpl[: b.shape[0], : b.shape[1]] = b - b.mean()
        cc = np.fft.irfft2(F * np.conj(np.fft.rfft2(tpl)), s=sg.shape)
        r0, c0 = np.unravel_index(np.argmax(cc), cc.shape)
        srt = np.sort(cc.ravel())
        sharp = float((srt[-1] - np.median(srt)) / (srt[-1000] - np.median(srt) + 1e-9))
        sub = fp[r0:r0 + 600, c0:c0 + 750] > 0
        iou = float((sub & (b > 0)).sum() / max((sub | (b > 0)).sum(), 1)) if sub.shape == b.shape else 0.0
        x0, y1 = SEARCH[0] + c0, SEARCH[3] - r0
        placed[name] = dict(x0=int(x0), y1=int(y1), iou=iou, peak_ratio=sharp, T=T)
        print(name, "offset", x0, y1, "IoU with Overture", round(iou, 3), "peak ratio", round(sharp, 3), flush=True)
    ok = {k: v for k, v in placed.items() if v["iou"] >= 0.4}
    # tiles lie on one 750 m x 600 m grid: snap each correlation peak to the common grid (removes 1 m peak jitter)
    rx = int(np.median([v["x0"] % 750 for v in ok.values()]))
    ry = int(np.median([v["y1"] % 600 for v in ok.values()]))
    for v in ok.values():
        v["x0"] = int(round((v["x0"] - rx) / 750.0)) * 750 + rx
        v["y1"] = int(round((v["y1"] - ry) / 600.0)) * 600 + ry
    if not ok:
        raise SystemExit("no tile georeferenced reliably")
    x0 = min(v["x0"] for v in ok.values())
    y1 = max(v["y1"] for v in ok.values())
    x1 = max(v["x0"] + 750 for v in ok.values())
    y0 = min(v["y1"] - 600 for v in ok.values())
    g = Grid(EPSG, x0, y0, x1, y1)
    key = f"hongkong_{EPSG}_{x0}_{y0}_{x1}_{y1}"
    d = C.WORK / key
    d.mkdir(parents=True, exist_ok=True)
    cd = np.zeros(g.shape, np.float32)
    bld = np.zeros(g.shape, bool)
    valid = np.zeros(g.shape, bool)
    for name, v in ok.items():
        T = v["T"]
        r, c = int(y1 - v["y1"]), int(v["x0"] - x0)
        dtm = T["dtm"]
        m = np.isfinite(dtm)
        if (~m).any():
            idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
            dtm = dtm[idx[0], idx[1]]
        tree_h = np.where(np.isfinite(T["tree"]), T["tree"] - dtm, 0)
        bl_ = np.isfinite(T["bld"]) & ((T["bld"] - dtm) >= 2)
        bl_ = ndimage.binary_closing(bl_, structure=np.ones((3, 3), bool))
        ring = ndimage.binary_dilation(bl_, structure=np.ones((3, 3), bool))
        veg = (tree_h >= 2) & ~ring
        lab, nl = ndimage.label(veg, structure=np.ones((3, 3), bool))
        sz = ndimage.sum(veg, lab, index=np.arange(1, nl + 1))
        veg &= np.concatenate([[0], sz])[lab] >= 4
        sl = (slice(r, r + 600), slice(c, c + 750))
        cd[sl] = np.where(veg, tree_h, 0)
        bld[sl] = bl_
        valid[sl] = True
    meta = dict(rule="Zenodo 13311916 classified points (3 trees, 4 buildings, 2 ground); canopy = tree top - ground >= 2 m "
                     "off buildings + 1 m ring, patches >= 4; georeferenced by FFT cross-correlation of the building class "
                     "with Overture footprints (EPSG:2326)",
                tiles={k: dict(x0=v["x0"], y1=v["y1"], iou=v["iou"], peak_ratio=v["peak_ratio"]) for k, v in placed.items()},
                used=sorted(ok), canopy_frac=float((cd[valid] > 0).mean()), valid_frac=float(valid.mean()))
    np.savez_compressed(d / "truth.npz", cdsm=cd, bld=bld, struct=np.zeros(g.shape, bool), valid=valid,
                        ndsm=cd, veg_ok=np.ones(g.shape, bool), meta=json.dumps(meta))
    (d / "hk_georef.json").write_text(json.dumps(dict(meta, window=[x0, y0, x1, y1], epsg=EPSG), indent=1),
                                      encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("used", "canopy_frac", "valid_frac")}), "window", x0, y0, x1, y1)


if __name__ == "__main__":
    main()
