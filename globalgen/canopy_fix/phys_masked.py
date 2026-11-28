# -*- coding: utf-8 -*-
"""Physics transfer test (12 sites) with global version = corrected canopy (ens_v2_xgb) + the recall-oriented
"no-plant" occupancy mask.

Same design set as VALIDATION.md section 3: greedy + 20 random feasible designs on the global version, greedy on the
LiDAR version (not restricted by the mask; the reference optimum), plus greedy on the LiDAR version restricted to the
cells the mask allows, which measures the cost of the mask itself (optimum cooling lost by removing truly good cells).
Every design is scored with SOLWEIG (pure CPU) on both versions.

    "${TREE_RL_PY_GLOBAL:-python3}" -I globalgen/canopy_fix/phys_masked.py build --variant mask8 --cfg 8
        (cfg = index into validation/valsites/configs.json)
    SOLWEIG_NO_GPU=1 "${TREE_RL_PY_SOLWEIG:-python3}" -I globalgen/canopy_fix/phys_masked.py run --variant mask8 --sites ...
Results validation/physics/<variant>/<site>.json (format of validate_physics plus a greedy_lidar_masked design).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

SITES = C.HERE / "validation" / "sites"
PH = C.HERE / "validation" / "physics"


def build(variant, cfg):
    import occupied as O
    import validate_rasters as VR
    cfgs = json.loads((C.HERE / "validation" / "valsites" / "configs.json").read_text(encoding="utf-8"))
    params = cfgs[cfg]["params"]
    for city in VR.CITIES:
        g = C.window_grid(city)
        D = O.city_data(city)
        m = O.occ_mask(D["cp"], **params)
        for name, notes in VR.lidar_tiles(city):
            x0, y0, x1, y1 = notes["window"]
            r, c = int(g.y1 - y1), int(x0 - g.x0)
            src = SITES / "ens2" / f"gv_{name}"
            dst = SITES / variant / f"gv_{name}"
            dst.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                shutil.copy2(f, dst / f.name)
            np.save(dst / "noplant.npy", m[r:r + 300, c:c + 300])
            sj = json.loads((dst / "site.json").read_text(encoding="utf-8"))
            sj.update(noplant=dict(cfg=cfg, params=params, share=float(m[r:r + 300, c:c + 300].mean())))
            (dst / "site.json").write_text(json.dumps(sj, indent=1), encoding="utf-8")
        print(city, "ok", flush=True)


def run(variant, sites, n_random=20, seed=42):
    if not os.environ.get("SOLWEIG_NO_GPU"):
        raise SystemExit("set SOLWEIG_NO_GPU=1")
    sys.path.insert(0, str(C.ROOT / "multisite"))
    import site_problem as SP
    import validate_physics as VP
    SP.CACHE = C.CACHE_FIX
    import noplant_patch
    state = {"noplant": None}
    noplant_patch.install(SP, lambda p: state["noplant"])     # restricts trunk positions only (see noplant_patch.py)
    for s in sites:
        out = PH / variant / f"{s}.json"
        if out.exists():
            continue
        t0 = time.time()
        city = s.split("_t")[0]
        epw = VP.lidar_epw(city)
        gname = f"gv_{variant}_{s}"
        gdir = SITES / variant / f"gv_{s}"
        SP.SITES[s] = dict(kind="prepared", label=s, met="epw", met_file=epw)
        SP.SITES[gname] = dict(kind="prepared", label=gname, met="epw", met_file=epw)
        VP._DIRS[gname] = gdir
        mask = np.load(gdir / "noplant.npy")
        state["noplant"] = mask
        pg = SP.SiteProblem(gname, "small")
        state["noplant"] = None
        pl = SP.SiteProblem(s, "small")
        state["noplant"] = mask
        plm = SP.SiteProblem(s, "small")             # LiDAR version, only cells outside the mask allowed
        state["noplant"] = None
        res = dict(site=s, variant=variant, mode="cpu", day=pl.day, noplant_share=float(mask.mean()),
                   n_cand_global=int(len(pg.cand_list)), n_cand_lidar=int(len(pl.cand_list)),
                   n_cand_lidar_masked=int(len(plm.cand_list)))
        tg, tl = pg._tbase_mean, pl._tbase_mean
        common = pg.area_A & pl.area_A
        res["base"] = dict(diff_common_mean=float((tg - tl)[common].mean()),
                           diff_common_mae=float(np.abs(tg - tl)[common].mean()), cand_iou=float(
                (pg.candidate_mask & pl.candidate_mask).sum() / max((pg.candidate_mask | pl.candidate_mask).sum(), 1)))
        designs = []
        greedy = noplant_patch.greedy_full if os.environ.get("GREEDY_FULL") else SP.greedy
        res["greedy"] = "greedy_full (no early stop)" if os.environ.get("GREEDY_FULL") else "TreePlanter greedy"
        gg = greedy(pg, 10)
        designs.append(("greedy_global", pg.to_full(gg["ys"], gg["xs"])))
        gl = greedy(pl, 10)
        designs.append(("greedy_lidar", pl.to_full(gl["ys"], gl["xs"])))
        glm = greedy(plm, 10)
        designs.append(("greedy_lidar_masked", plm.to_full(glm["ys"], glm["xs"])))
        rng = np.random.default_rng(seed)
        for k in range(n_random):
            pos = pg.random_design(10, rng)
            if pos is None:
                break
            designs.append((f"random_{k:02d}", pos))
        rows = []
        for name, pos in designs:
            rg, rl = pg.check(pos), pl.check(pos)
            bad = int(sum(not pl.bld_orig_full[y, x] for y, x in pos))
            rows.append(dict(design=name, positions=[list(map(int, p)) for p in pos], cool_A_global=rg["cool_A"],
                             cool_A_lidar=rl["cool_A"], trees_on_lidar_nonground=bad))
            print(s, variant, name, f"{rg['cool_A']:.4f} {rl['cool_A']:.4f} bad {bad}", flush=True)
        res["designs"] = rows
        res["seconds"] = round(time.time() - t0, 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("phase")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--cfg", type=int)
    ap.add_argument("--sites", nargs="*", default=[])
    a = ap.parse_args()
    if a.phase == "build":
        build(a.variant, a.cfg)
    else:
        run(a.variant, a.sites)
