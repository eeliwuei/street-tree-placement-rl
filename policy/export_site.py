# -*- coding: utf-8 -*-
"""Export one (site, tree type) problem to an npz file read by the training script (a separate Python
environment with torch).

Run in the SOLWEIG environment (the training environment has no solweig; the two communicate through files
and subprocesses):
    $TREE_RL_PY_SOLWEIG export_site.py --out exported            # all sites x small/large
Contents: cheap-objective weights W, tree shadow kernel K, candidate cells, static maps, climate vector,
the TreePlanter greedy design and its physics evaluation.
"""
import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "multisite"))

from site_problem import SITES, SiteProblem, greedy  # noqa: E402

OVERWRITE = False


def export(site, tree, n_trees, out_dir):
    f = out_dir / f"{site}__{tree}.npz"
    if f.exists() and not OVERWRITE:
        print("exists", f, flush=True)
        return
    p = SiteProblem(site, tree, (9, 16))
    (r0, r1), (c0, c1) = p.clip_rows, p.clip_cols
    sl = (slice(r0, r1), slice(c0, c1))
    w = p.weather()
    g = greedy(p, n_trees)
    if len(g["ys"]) < n_trees:
        # TreePlanter's greedy stops early when no candidate cell is left near the last tree (happens on sites
        # whose candidate mask is fragmented). Use the non-stopping version of the same algorithm so the
        # reference design always has n trees.
        sys.path.insert(0, str(HERE.parent / "globalgen" / "canopy_fix"))
        import noplant_patch
        g = noplant_patch.greedy_full(p, n_trees)
        print("greedy_full used", site, tree, len(g["ys"]), flush=True)
    gpos = p.to_full(g["ys"], g["xs"])
    chk = p.check(gpos)                                   # physics result of the greedy design on this machine (values differ by about 1% across machines)
    ref_extra = {}
    if os.environ.get("MS_TREE_GROUND") is not None:
        # Corrected-kernel mode: W, K and greedy_pos use the new kernel, but the denominator of the
        # "ratio to greedy" is still the cooling of the original TreePlanter greedy (original kernel) under the
        # same physics, so results stay comparable with the baselines. The new-kernel greedy's own cooling is
        # stored as greedy_k0_A.
        keep = os.environ.pop("MS_TREE_GROUND")
        try:
            p0 = SiteProblem(site, tree, (9, 16))
            g0 = greedy(p0, n_trees)
            if len(g0["ys"]) < n_trees:
                sys.path.insert(0, str(HERE.parent / "globalgen" / "canopy_fix"))
                import noplant_patch
                g0 = noplant_patch.greedy_full(p0, n_trees)
            chk0 = p.check(p0.to_full(g0["ys"], g0["xs"]))
        finally:
            os.environ["MS_TREE_GROUND"] = keep
        ref_extra = {"greedy_k0_A": chk["cool_A"], "greedy_k0_B": chk["cool_B"], "greedy_tp_pos": np.array(p0.to_full(g0["ys"], g0["xs"]))}
        chk = dict(chk, cool_A=chk0["cool_A"], cool_B=chk0["cool_B"])
    tb = p._tbase_mean
    np.savez_compressed(
        f,
        W=p.W.astype(np.float32), K=p.K.astype(np.float32), cand=p.cand,
        pad=np.array([p.buffer_y[0], p.buffer_y[1] - 1, p.buffer_x[0], p.buffer_x[1] - 1]),
        clip=np.array([r0, r1, c0, c1]), dia=p.dia, height=p.height,
        bh=(p.dsm - p.dem)[sl].astype(np.float32), cdsm=p.cdsm[sl].astype(np.float32),
        tbase=(tb - tb[p.area_A].mean())[sl].astype(np.float32),
        sunfrac=p.shadow_full.mean(axis=0)[sl].astype(np.float32),
        area_A=p.area_A[sl], area_B=p.area_B[sl],
        climate=np.array([p.lat, sum(x.global_rad for x in w), max(x.ta for x in w),
                          max(float(p.sun_alt[i]) for i in p.r_range)], dtype=np.float32),
        greedy_pos=np.array(gpos), greedy_obj=chk["objective"], greedy_A=chk["cool_A"], greedy_B=chk["cool_B"],
        **ref_extra,
    )
    print(json.dumps({"site": site, "tree": tree, "shape": list(p.W.shape), "n_cand": int(p.cand.sum()),
                      "greedy_A": chk["cool_A"], "greedy_B": chk["cool_B"]}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "exported")
    ap.add_argument("--sites", nargs="+", default=list(SITES))
    ap.add_argument("--trees", nargs="+", default=["small", "large"])
    ap.add_argument("--n-trees", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true", help="regenerate existing export files too")
    a = ap.parse_args()
    OVERWRITE = a.overwrite
    a.out.mkdir(parents=True, exist_ok=True)
    for s in a.sites:
        for t in a.trees:
            export(s, t, a.n_trees, a.out)
