# -*- coding: utf-8 -*-
"""Second protocol step: pedestrian-zone metrics for every valid design of the six tier-1 rules (all seeds) and
the two tier-2 rules on the 332 held-out conditions. Designs already scored by ped_eval.py (the seeds of the
block-mean best tier-1 rule) are reused from ped_out/. The no-tree base is rerun once per condition.

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python ped_rules.py --part k --parts N
Writes ped_rules_out/<site>__<tree>.json.
"""
import argparse, json, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402

RULES = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random", "shade_area", "hotspot"]
OUT = HERE / "ped_rules_out"


def valid_designs(site, tree):
    R = json.loads((E.RULES / f"{site}__{tree}.json").read_text())
    return [d for d in R["designs"] if d.get("rule") in RULES and d["n"] == 10 and d["spacing_ok"] and d["cand_ok"]
            and d["cool_A"] == d["cool_A"]]


def job(c):
    t0 = time.time()
    s, t = c["site"], c["tree"]
    prev = json.loads((E.OUT / f"{s}__{t}.json").read_text())
    done = {(prev["best_tier1_rule"], m["seed"]): m for m in prev["V0"]["rule"]}
    p = E.L.load_problem(s, t)
    P = E.ped_mask(p)
    base = E.fields_steps(p, None, {})
    out = {"site": s, "tree": t, "n_P": int(P.sum()), "designs": []}
    # check: the rerun base must give the same greedy pedestrian cooling as ped_eval when combined with it
    for d in valid_designs(s, t):
        key = (d["rule"], d["seed"])
        if key in done:
            m = dict(done[key]); m["reused"] = True
        else:
            m = E.metrics(p, P, base, E.fields_steps(p, d["pos"], {}))
            m.update(seed=d["seed"], cool_A_logged=d["cool_A"], reused=False)
        m["rule"] = d["rule"]
        out["designs"].append(m)
    out["base_exceed"] = {f"exceed_{int(th)}": int((base["tmrt_steps"][:, P] > th).sum()) for th in E.THRESH}
    out["base_matches_ped_eval"] = out["base_exceed"] == {k: prev["V0"]["base"][k] for k in out["base_exceed"]}
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only", nargs=2)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cs = E.e12.configs()
    if a.only:
        cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    for k, c in enumerate(cs):
        if not a.only and k % a.parts != a.part:
            continue
        f = OUT / f"{c['site']}__{c['tree']}.json"
        if f.exists():
            continue
        try:
            r = job(c)
        except Exception:
            r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
        f.write_text(json.dumps(r))
        print(c["site"], c["tree"], r.get("sec", "ERR"), flush=True)
