# -*- coding: utf-8 -*-
"""Plantable mask decoupled from the canopy layer: the canopy height layer (input to SOLWEIG) keeps the correction
model's best estimate; plantability uses a separate recall-oriented "possibly occupied" mask (no planting on cells
that may already hold canopy or small structures), so optimised trees land less often on real canopy / carports.

Occupancy mask = any of the following, then dilated by r cells (small crown radius):
  * max(U-Net probability, XGBoost probability) >= t_p (below the IoU-optimal threshold 0.30)
  * Meta CHM v1 or v2 >= t_m
  * Sentinel-2 10 m NDVI >= t_n (whole 10 m cell, i.e. a soft prior dilated to 10 m)
  * U-Net structure output >= t_s
  * raw footprints of any size: Microsoft ML (not via Overture), GlobalBuildingAtlas, Google 2.5D presence >= 0.5
    (where covered)
Truth: LiDAR vegetation (wires removed) or LiDAR building / structure = occupied.
Metrics (per window, same as the site candidate rule: ground, no canopy, not water, 4-neighbour erosion by 3 cells):
  kept = global plantable AND LiDAR plantable / LiDAR plantable        (share of truly plantable ground kept)
  occ  = global plantable AND LiDAR occupied / global plantable        (share of plantable cells actually occupied)
Parameters are chosen on the 3 validation cities only (max kept with occ <= target); the 5 test cities are reported.
    python -I globalgen/canopy_fix/occupied.py curve               -> results/occupied_curve.csv, occupied_choice.json
    python -I globalgen/canopy_fix/occupied.py apply <tag> <cfg> <dirs...>  -> <window>/noplant_<tag>.npz (global windows)
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import evalcore as E  # noqa: E402
import features as F  # noqa: E402

RUN_U, RUN_X, RUN_E = "unet_v2", "xgb", "ens_v2_xgb"
GRID = dict(t_p=[None, 0.05, 0.1, 0.15, 0.2], t_m=[None, 0.5, 1.5], t_n=[None, 0.55, 0.45, 0.35],
            t_s=[None, 0.2], fp=[False, True], r=[0, 1, 2, 3])


def min4_erode(m, k=3):
    a = m.astype(bool)
    for _ in range(k):
        b = np.zeros_like(a)
        b[1:-1, 1:-1] = a[:-2, 1:-1] & a[2:, 1:-1] & a[1:-1, :-2] & a[1:-1, 2:]
        a = b
    return a


def raw_of(city, g):
    import make_global_sites as M
    if C.CITIES[city]["provider"] == "citygen":
        f = C.GG_WORK / M.window_key(f"val_{city}", g) / "raw.npz"
    else:
        f = C.WORK / C.wkey(city, g) / "raw.npz"
    z = np.load(f, allow_pickle=False)
    return z["gba_id"], z["google_p"]


def components(inp, s2, pu, px, ps, gba_id, google_p, ms):
    """Each occupancy evidence (boolean or continuous) on the 1 m window grid."""
    nd = (s2["bands"][3] - s2["bands"][2]) / (s2["bands"][3] + s2["bands"][2] + 1e-4)
    ndvi10 = np.kron(nd, np.ones((10, 10), np.float32))[: inp["chm_v2"].shape[0], : inp["chm_v2"].shape[1]]
    fp = (gba_id > 0) | (np.nan_to_num(google_p) >= 0.5) | (ms > 0)
    return dict(p=np.maximum(pu, px), meta=np.maximum(inp["chm_v1"], inp["chm_v2"]), ndvi=ndvi10, s=ps, fp=fp)


def occ_mask(cp, t_p, t_m, t_n, t_s, fp, r):
    from scipy import ndimage
    m = np.zeros(cp["p"].shape, bool)
    if t_p is not None:
        m |= cp["p"] >= t_p
    if t_m is not None:
        m |= cp["meta"] >= t_m
    if t_n is not None:
        m |= cp["ndvi"] >= t_n
    if t_s is not None:
        m |= cp["s"] >= t_s
    if fp:
        m |= cp["fp"]
    if r > 0 and m.any():
        m = ndimage.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=r)
    return m


def city_data(city):
    g = C.window_grid(city)
    d = C.WORK / C.wkey(city, g)
    inp, s2 = F.load_window(d)
    zu = np.load(C.RUNS / RUN_U / f"pred_{city}.npz")
    zx = np.load(C.HERE / "runs_v1" / RUN_X / f"pred_{city}.npz")
    ze = np.load(C.RUNS / RUN_E / f"pred_{city}.npz")
    gba, gp = raw_of(city, g)
    ms = np.load(d / "ms_fp.npz")["mask"]
    cp = components(inp, s2, zu["prob"].astype(np.float32), zx["prob"].astype(np.float32),
                    zu["sprob"].astype(np.float32), gba, gp, ms)
    bld, water = inp["bld"].astype(bool), inp["water"].astype(bool)
    cdsm = E.compose_canopy(ze["prob"].astype(np.float32) >= float(ze["threshold"]), ze["height"].astype(np.float32),
                            bld, water)
    g_free = ~bld & (cdsm <= 0) & ~water
    Y = np.load(C.DATA / f"{city}_Y.npz")
    valid = Y["can"] != 255
    if C.CITIES[city]["provider"] == "citygen":
        zt = np.load(d / "truth.npz", allow_pickle=False)
        l_bld = zt["bld"].astype(bool)
    else:
        zt = np.load(d / "truth.npz", allow_pickle=False)
        l_bld = zt["bld"].astype(bool)
    l_occ = (Y["can"] == 1) | l_bld
    l_plant = min4_erode(~l_occ & ~water) & valid
    return dict(cp=cp, g_free=g_free, valid=valid, l_occ=l_occ & valid, l_plant=l_plant)


def score(D, mask):
    gp = min4_erode(D["g_free"] & ~mask) & D["valid"]
    kept = (gp & D["l_plant"]).sum() / max(D["l_plant"].sum(), 1)
    occ = (gp & D["l_occ"]).sum() / max(gp.sum(), 1)
    return float(kept), float(occ), int(gp.sum())


def curve():
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    val = [c for c in C.CITIES if idx.get(c, {}).get("split") == "val"]
    test = [c for c in C.CITIES if idx.get(c, {}).get("split") == "test"]
    Dv = {c: city_data(c) for c in val}
    rows = []
    keys = list(GRID)
    for combo in itertools.product(*[GRID[k] for k in keys]):
        p = dict(zip(keys, combo))
        ks, os_ = [], []
        for c in val:
            k, o, _ = score(Dv[c], occ_mask(Dv[c]["cp"], **p))
            ks.append(k)
            os_.append(o)
        rows.append(dict(p, kept=float(np.mean(ks)), occ=float(np.mean(os_)), **{f"kept_{c}": k for c, k in zip(val, ks)},
                         **{f"occ_{c}": o for c, o in zip(val, os_)}))
    C.OUT.mkdir(parents=True, exist_ok=True)
    with open(C.OUT / "occupied_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    base = next(r for r in rows if all(r[k] in (None, False, 0) for k in keys))
    # Pareto front (larger kept is better, smaller occ is better)
    front = []
    for r in sorted(rows, key=lambda r: (r["occ"], -r["kept"])):
        if not front or r["kept"] > front[-1]["kept"]:
            front.append(r)
    choice = {}
    for target in (0.03, 0.05, 0.08):
        ok = [r for r in rows if r["occ"] <= target]
        choice[target] = max(ok, key=lambda r: r["kept"]) if ok else None
    Dt = {c: city_data(c) for c in test}
    out = dict(val=val, test=test, baseline_val=base, front=front, choice={})
    for target, r in choice.items():
        if r is None:
            out["choice"][str(target)] = None
            continue
        p = {k: r[k] for k in keys}
        tr = {}
        for c in test:
            k0, o0, _ = score(Dt[c], np.zeros(Dt[c]["valid"].shape, bool))
            k1, o1, _ = score(Dt[c], occ_mask(Dt[c]["cp"], **p))
            tr[c] = dict(kept_before=k0, occ_before=o0, kept_after=k1, occ_after=o1)
        out["choice"][str(target)] = dict(params=p, val_kept=r["kept"], val_occ=r["occ"], test=tr)
    (C.OUT / "occupied_choice.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("baseline val", base["kept"], base["occ"])
    for r in front:
        print("front", {k: r[k] for k in keys}, round(r["kept"], 3), round(r["occ"], 4))
    for t, v in out["choice"].items():
        print("target", t, json.dumps(v, default=str)[:900])


def apply(tag, cfg, dirs):
    """Global windows: write <window>/noplant_<tag>.npz with the mask parameters chosen on the validation cities
    (entry cfg of valsites/configs.json)."""
    import make_global_sites as M
    cfgs = json.loads((C.HERE / "validation" / "valsites" / "configs.json").read_text(encoding="utf-8"))
    params = cfgs[cfg]["params"]
    for d in map(Path, dirs):
        inp, s2 = F.load_window(d)
        zu = np.load(d / f"canopy_{RUN_U}.npz")
        zx = np.load(d / f"canopy_{RUN_X}.npz")
        m = json.loads(str(inp["meta"]))
        from gg_common import Grid
        g = Grid(m["epsg"], *m["window"])
        city = d.name.split("_")[0]
        zr = np.load(C.GG_WORK / M.window_key(city, g) / "raw.npz", allow_pickle=False)
        ms = np.load(d / "ms_fp.npz")["mask"]
        cp = components(inp, s2, zu["prob"].astype(np.float32), zx["prob"].astype(np.float32),
                        zu["sprob"].astype(np.float32), zr["gba_id"], zr["google_p"], ms)
        occ = occ_mask(cp, **params)
        np.savez_compressed(d / f"noplant_{tag}.npz", mask=occ, cfg=cfg, params=json.dumps(params))
        print(d.name, round(float(occ.mean()), 3), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "apply":
        apply(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    else:
        curve()
