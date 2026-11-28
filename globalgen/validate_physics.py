# -*- coding: utf-8 -*-
"""Step 2b: physics consequences of using global-product sites instead of LiDAR sites (SOLWEIG via SiteProblem).

For one LiDAR site S and one global variant V (validation/sites/V/gv_S, same tile, same weather file):
  * base Tmrt (window mean 9-16 h) map difference on ground common to both versions
  * greedy 10 small trees on each version, cool_A of each design on BOTH versions
  * design transfer: the global greedy design + N random feasible designs drawn on the global version are
    evaluated on both versions -> Spearman rank correlation of the scores, regret of optimising on the global
    version (LiDAR greedy design is the reference optimum proxy)

    MS_SOLWEIG_MODE=fix "${TREE_RL_PY_SOLWEIG:-python3}" globalgen/validate_physics.py --variant default \
        --sites amsterdam_t0000_0000 ...
Run with MS_SOLWEIG_MODE=fix (CPU shadow/SVF kernels; the GPU kernel drops canopy 1-4 m tall, see
../backend_debug/REPORT.md) or SOLWEIG_NO_GPU=1 (full CPU, bit-identical). Base runs are cached in
multisite/cache_fix/ (the shared fix-mode cache).
Result: validation/physics/<variant>/<site>.json (skipped if it exists).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tree_rl_paths import ROOT, data_path  # noqa: E402
sys.path.insert(0, str(ROOT / "multisite"))
import site_problem as SP  # noqa: E402

N_TREES = 10
OUT = HERE / "validation" / "physics"
if not SP.MODE_FIX:
    raise SystemExit("run with MS_SOLWEIG_MODE=fix (GPU shadow kernel drops 1-4 m canopy)")
# base runs go to SP.CACHE = multisite/cache_fix/ (the shared fix-mode cache)
_orig_prepare = SP.prepare_site
_DIRS = {}


def _prepare(name, force=False):
    if name in _DIRS:
        return _DIRS[name]
    return _orig_prepare(name, force)


SP.prepare_site = _prepare


def lidar_epw(city):
    d = data_path("citygen", "download", city)
    e = sorted(d.glob("*TMYx*.epw"))
    if not e:
        raise FileNotFoundError(f"no EPW in {d}")
    return e[0]


def register(lidar_name, variant):
    city = lidar_name.split("_t")[0]
    epw = lidar_epw(city)
    gname = f"gv_{variant}_{lidar_name}"
    gdir = HERE / "validation" / "sites" / variant / f"gv_{lidar_name}"
    if not (gdir / "DSM.tif").exists():
        raise FileNotFoundError(gdir)
    SP.SITES[lidar_name] = dict(kind="prepared", label=lidar_name, met="epw", met_file=epw)
    SP.SITES[gname] = dict(kind="prepared", label=gname, met="epw", met_file=epw)
    _DIRS[gname] = gdir
    return gname


def run(lidar_name, variant, n_random, seed):
    out = OUT / variant / f"{lidar_name}.json"
    if out.exists():
        print("skip", out)
        return
    t0 = time.time()
    gname = register(lidar_name, variant)
    pg = SP.SiteProblem(gname, "small")
    pl = SP.SiteProblem(lidar_name, "small")
    res = dict(site=lidar_name, variant=variant, mode=os.environ.get("MS_SOLWEIG_MODE", "gpu"), day=pl.day,
               lat=pl.lat, lon=pl.lon)
    # ---- base Tmrt ----
    tg, tl = pg._tbase_mean, pl._tbase_mean
    common = pg.area_A & pl.area_A
    d = tg - tl
    res["base"] = dict(tmrt_A_global=float(tg[pg.area_A].mean()), tmrt_A_lidar=float(tl[pl.area_A].mean()),
                       diff_common_mean=float(d[common].mean()), diff_common_mae=float(np.abs(d[common]).mean()),
                       diff_common_p95abs=float(np.percentile(np.abs(d[common]), 95)),
                       corr_common=float(np.corrcoef(tg[common], tl[common])[0, 1]),
                       common_cells=int(common.sum()), groundA_global=int(pg.area_A.sum()),
                       groundA_lidar=int(pl.area_A.sum()),
                       n_cand_global=int(len(pg.cand_list)), n_cand_lidar=int(len(pl.cand_list)),
                       cand_iou=float((pg.candidate_mask & pl.candidate_mask).sum() /
                                      max((pg.candidate_mask | pl.candidate_mask).sum(), 1)))
    # ---- designs ----
    designs = []
    gg = SP.greedy(pg, N_TREES)
    designs.append(("greedy_global", pg.to_full(gg["ys"], gg["xs"])))
    gl = SP.greedy(pl, N_TREES)
    designs.append(("greedy_lidar", pl.to_full(gl["ys"], gl["xs"])))
    rng = np.random.default_rng(seed)
    k = 0
    while k < n_random:
        pos = pg.random_design(N_TREES, rng)
        if pos is None:
            break
        designs.append((f"random_{k:02d}", pos))
        k += 1
    rows = []
    for name, pos in designs:
        rg = pg.check(pos)
        rl = pl.check(pos)
        on_bad_l = int(sum(not pl.bld_orig_full[y, x] for y, x in pos))     # trunk cell is building/canopy in LiDAR
        rows.append(dict(design=name, positions=[list(map(int, p)) for p in pos], cool_A_global=rg["cool_A"],
                         cool_A_lidar=rl["cool_A"], cool_B_global=rg["cool_B"], cool_B_lidar=rl["cool_B"],
                         obj_global=rg["objective"], obj_lidar=rl["objective"], canopy_cells_global=rg["canopy_cells"],
                         canopy_cells_lidar=rl["canopy_cells"], trees_on_lidar_nonground=on_bad_l))
        print(f"  {lidar_name} {variant} {name}: cool_A global {rg['cool_A']:.4f} lidar {rl['cool_A']:.4f}", flush=True)
    res["designs"] = rows
    res["seconds"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
    tmp.replace(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="default")
    ap.add_argument("--sites", nargs="+", required=True)
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for s in a.sites:
        try:
            run(s, a.variant, a.n_random, a.seed)
        except Exception as e:                                # noqa: BLE001
            import traceback
            traceback.print_exc()
            (OUT / a.variant).mkdir(parents=True, exist_ok=True)
            (OUT / a.variant / f"{s}.error.txt").write_text(repr(e), encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
