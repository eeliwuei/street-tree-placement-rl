# -*- coding: utf-8 -*-
"""Choose the operating point of the occupancy mask on the validation cities by where trees actually land
(validation cities only).

phase build (TREE_RL_PY_GLOBAL): in the 3 validation-city windows, up to 6 300 m tiles are drawn with default_rng(42)
  by the generator rule (building fraction 0.10-0.60, water <= 0.2); global-version sites (corrected canopy
  ens_v2_xgb) are written to validation/valsites/gv_<city>_<tile>/, plus masks.npz: every candidate occupancy mask
  (from the Pareto front of occupied_curve, about 15) + the LiDAR truth "occupied".
phase run (TREE_RL_PY_SOLWEIG, SOLWEIG_NO_GPU=1): per site and mask one SiteProblem + greedy 10 small trees (SOLWEIG
  base computed once, cached in canopy_fix/cache_fix); records the share of trunk cells on LiDAR canopy / building /
  structure and the number of candidate cells.
phase collect: kept per mask (pixel measure, from occupied_curve) and trees_on_occupied (greedy measure)
  -> results/valgreedy.md
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

VS = C.HERE / "validation" / "valsites"
OUT = C.HERE / "validation" / "valgreedy"
TARGETS = [0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.18, 0.13, 0.07]


def configs():
    rows = list(csv.DictReader(open(C.OUT / "occupied_curve.csv", encoding="utf-8")))
    for r in rows:
        r["kept"], r["occ"] = float(r["kept"]), float(r["occ"])
    front = []
    for r in sorted(rows, key=lambda r: (r["occ"], -r["kept"])):
        if not front or r["kept"] > front[-1]["kept"]:
            front.append(r)
    out = []
    for t in TARGETS:
        r = min(front, key=lambda r: abs(r["kept"] - t))
        p = {k: (None if r[k] in ("", "None") else (r[k] == "True" if k == "fp" else (int(r[k]) if k == "r" else float(r[k]))))
             for k in ("t_p", "t_m", "t_n", "t_s", "fp", "r")}
        if p not in [o["params"] for o in out]:
            out.append(dict(params=p, kept=r["kept"], occ=r["occ"]))
    return out


def build():
    import occupied as O
    import evalcore as E
    import make_global_sites as M
    import gg_sources as S
    from gg_common import Grid, jdump, write_tif
    from pyproj import Transformer
    cfgs = configs()
    jdump(cfgs, VS / "configs.json")
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    reg = {}
    for city in [c for c in C.CITIES if idx.get(c, {}).get("split") == "val"]:
        g = C.window_grid(city)
        d = C.WORK / C.wkey(city, g)
        z = np.load(d / "raw.npz", allow_pickle=False)
        raw = {k: z[k] for k in z.files if k != "meta"}
        raw["meta"] = json.loads(str(z["meta"]))
        p = np.load(C.RUNS / "ens_v2_xgb" / f"pred_{city}.npz")
        raw["cc_prob"], raw["cc_h"], raw["cc_thr"] = p["prob"], p["height"], float(p["threshold"])
        L = M.compose(raw, g, {"canopy": "corrected"})
        D = O.city_data(city)
        lon, lat = Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True).transform((g.x0 + g.x1) / 2,
                                                                                      (g.y0 + g.y1) / 2)
        epw, _ = S.pick_epw(lat, lon, f"val_{city}")
        masks = {i: O.occ_mask(D["cp"], **c["params"]) for i, c in enumerate(cfgs)}
        tiles = []
        H, W = g.shape
        for r0 in range(0, H - 299, 300):
            for c0 in range(0, W - 299, 300):
                sl = (slice(r0, r0 + 300), slice(c0, c0 + 300))
                b = ((L["dsm"][sl] - L["dem"][sl]) >= 2).mean()
                if 0.10 <= b <= 0.60 and L["water"][sl].mean() <= 0.2 and D["valid"][sl].all():
                    tiles.append(sl)
        rng = np.random.default_rng(42)
        pick = sorted(rng.choice(len(tiles), min(6, len(tiles)), replace=False)) if tiles else []
        for i in pick:
            sl = tiles[i]
            x0, y1 = g.x0 + sl[1].start, g.y1 - sl[0].start
            tg = Grid(g.epsg, x0, y1 - 300, x0 + 300, y1)
            name = f"gv_{city}_t{sl[1].start:04d}_{H - sl[0].stop:04d}"
            out = VS / name
            write_tif(out / "DSM.tif", L["dsm"][sl], tg)
            write_tif(out / "DEM.tif", L["dem"][sl], tg)
            write_tif(out / "CDSM.tif", L["cdsm"][sl], tg)
            if L["water"][sl].any():
                write_tif(out / "water.tif", L["water"][sl].astype(np.float32), tg)
            np.savez_compressed(out / "masks.npz", truth_occ=D["l_occ"][sl], truth_plant=D["l_plant"][sl],
                                **{f"m{k}": v[sl] for k, v in masks.items()})
            jdump(dict(generator="canopy_fix-valgreedy", city=city, window=[tg.x0, tg.y0, tg.x1, tg.y1],
                       epsg=g.epsg), out / "site.json")
            reg[name] = dict(met_file=str(epw), city=city)
        print(city, len(tiles), "tiles pass,", len(pick), "used", flush=True)
    jdump(reg, VS / "registry.json")


def run(part, parts):
    import zlib
    sys.path.insert(0, str(C.ROOT / "multisite"))
    import site_problem as SP
    from site_problem import greedy
    SP.CACHE = C.CACHE_FIX
    reg = json.loads((VS / "registry.json").read_text(encoding="utf-8"))
    cfgs = json.loads((VS / "configs.json").read_text(encoding="utf-8"))
    import noplant_patch
    state = {"noplant": None}
    noplant_patch.install(SP, lambda p: state["noplant"])     # restricts trunk positions only (see noplant_patch.py)
    dirs = {}
    _prep = SP.prepare_site
    SP.prepare_site = lambda n, force=False: dirs[n] if n in dirs else _prep(n, force)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in sorted(reg):
        if zlib.crc32(name.encode()) % parts != part:
            continue
        f = OUT / f"{name}.json"
        if f.exists():
            continue
        SP.SITES[name] = dict(kind="prepared", label=name, met="epw", met_file=Path(reg[name]["met_file"]))
        dirs[name] = VS / name
        mk = np.load(VS / name / "masks.npz")
        occ = mk["truth_occ"]
        res = []
        for i, c in enumerate([None] + cfgs):
            state["noplant"] = None if c is None else mk[f"m{i - 1}"]
            try:
                p = SP.SiteProblem(name, "small")
                gr = greedy(p, 10)
                pos = p.to_full(gr["ys"], gr["xs"])
                on = int(sum(bool(occ[y, x]) for y, x in pos))
                res.append(dict(cfg=None if c is None else i - 1, n_cand=int(len(p.cand_list)), n_placed=int(gr["n_placed"]),
                                trees_on_occupied=on, positions=[list(map(int, q)) for q in pos]))
            except Exception as e:                       # noqa: BLE001
                res.append(dict(cfg=None if c is None else i - 1, error=repr(e)[:200]))
            print(name, res[-1].get("cfg"), res[-1].get("trees_on_occupied"), res[-1].get("n_cand"), flush=True)
        f.write_text(json.dumps(res), encoding="utf-8")
    sys.stdout.flush()
    os._exit(0)


def collect():
    cfgs = json.loads((VS / "configs.json").read_text(encoding="utf-8"))
    R = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("*.json"))]
    L = [f"{len(R)} validation sites (San Juan, Albuquerque, Toulouse), greedy 10 small trees on the global version",
         "", "| mask | params | pixel kept (val) | pixel occ (val) | trees on LiDAR canopy/structures | candidate cells (median) |",
         "|---|---|---:|---:|---:|---:|"]
    rows = []
    for i, c in enumerate([None] + cfgs):
        k = None if c is None else i - 1
        rr = [x for r in R for x in r if x.get("cfg") == k and "error" not in x]
        on = sum(x["trees_on_occupied"] for x in rr) / max(sum(x["n_placed"] for x in rr), 1)
        row = dict(cfg=k, params=None if c is None else c["params"], kept=None if c is None else c["kept"],
                   occ=None if c is None else c["occ"], trees_on_occ=on,
                   cand=float(np.median([x["n_cand"] for x in rr])) if rr else None, n=len(rr))
        rows.append(row)
        kept_s = "0.851" if c is None else "%.3f" % c["kept"]
        occ_s = "0.064" if c is None else "%.4f" % c["occ"]
        L.append(f"| {k if k is not None else 'none'} | {row['params']} | {kept_s} | {occ_s} | {on:.3f} | {row['cand']} |")
    (C.OUT / "valgreedy.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (C.OUT / "valgreedy.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        C.use_own_manifest()
        build()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        collect()
