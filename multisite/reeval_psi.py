# -*- coding: utf-8 -*-
"""Sensitivity test: does the ranking of the designs change when the canopy transmissivity (SOLWEIG default 0.03)
is raised?

Background: ground measurements (Los Angeles campus, six-directional radiometers) show that the SOLWEIG default
transmissivity overestimates the cooling under tree shade by about half; 0.2-0.3 is closer to the measurements.
This script changes no default; it only recomputes the same designs at several transmissivities:
    - designs: greedy, the final design of each method in runs_fix (search, baselines), some random designs
    - the base (no trees) is recomputed at each transmissivity as well
Output: runs_fix/<site>/<tree>_n10/psi_sensitivity.json
    cooling of each design at each transmissivity, ratio to greedy, and Spearman correlation with the ranking at
    the default transmissivity.
Usage (solweig environment, corrected mode):
    SOLWEIG_NO_GPU=1 python multisite/reeval_psi.py --site kronhuset --tree small
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--tree", default="small")
    ap.add_argument("--n-trees", type=int, default=10)
    ap.add_argument("--psi", type=float, nargs="+", default=[0.03, 0.2, 0.3])
    ap.add_argument("--n-random", type=int, default=30)
    a = ap.parse_args()
    import solweig
    import site_problem
    from site_problem import SiteProblem
    assert site_problem.MODE_FIX, "run in corrected mode (SOLWEIG_NO_GPU=1)"
    d = site_problem.RUNS / a.site / f"{a.tree}_n{a.n_trees}"
    out = d / "psi_sensitivity.json"
    if out.exists():
        print("exists", out)
        return
    t0 = time.time()
    p = SiteProblem(a.site, a.tree, (9, 16))

    designs = []                                           # (name, positions)
    g = json.loads((d / "greedy.json").read_text(encoding="utf-8"))
    designs.append(("greedy", g["positions"]))
    for f in sorted(d.glob("s*_A_s*.json")):               # final designs of search_*, sota_* and sota2_*
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("positions"):
            designs.append((f.stem, r["positions"]))
    rng = np.random.default_rng(42)
    for k in range(a.n_random):
        designs.append((f"random_{k:02d}", [list(map(int, q)) for q in p.random_design(a.n_trees, rng)]))

    orig = solweig.calculate
    res = {}
    for psi in a.psi:
        phys = solweig.load_physics()
        phys.Tree_settings.Value.Transmissivity = float(psi)
        solweig.calculate = lambda *x, _ph=phys, **k: orig(*x, physics=_ph, **k)

        def window_mean(positions):
            c, t, _ = p.planted_cdsm(positions)
            tm, *_ = p._run_solweig(c, t, p.r_range[-1] + 1)
            return tm[p.r_range].astype(np.float64).mean(axis=0)

        base = window_mean([])
        rows = {}
        for name, pos in designs:
            dlt = base - window_mean(pos)
            rows[name] = {"cool_A": float(dlt[p.area_A].mean()), "cool_B": float(dlt[p.area_B].mean())}
        g0 = rows["greedy"]["cool_A"]
        for v in rows.values():
            v["ratio_to_greedy"] = v["cool_A"] / g0
        res[str(psi)] = {"base_tmrt_A": float(base[p.area_A].mean()), "designs": rows}
        print(a.site, a.tree, "psi", psi, "greedy", g0, f"{time.time() - t0:.0f}s", flush=True)
    solweig.calculate = orig

    names = [n for n, _ in designs]
    ref = str(a.psi[0])
    summ = {}
    for psi in a.psi[1:]:
        x = [res[ref]["designs"][n]["cool_A"] for n in names]
        y = [res[str(psi)]["designs"][n]["cool_A"] for n in names]
        opt = [n for n in names if not n.startswith("random_")]
        xo = [res[ref]["designs"][n]["cool_A"] for n in opt]
        yo = [res[str(psi)]["designs"][n]["cool_A"] for n in opt]
        summ[str(psi)] = {"spearman_all": spearman(x, y),
                          "spearman_optimised_only": spearman(xo, yo) if len(opt) > 2 else None,
                          "greedy_cooling_ratio_vs_default": res[str(psi)]["designs"]["greedy"]["cool_A"]
                          / res[ref]["designs"]["greedy"]["cool_A"]}
    out.write_text(json.dumps({"site": a.site, "tree": a.tree, "psi": a.psi, "n_designs": len(designs),
                               "summary": summ, "results": res, "seconds": time.time() - t0}, indent=1),
                   encoding="utf-8")
    print(json.dumps(summ), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
