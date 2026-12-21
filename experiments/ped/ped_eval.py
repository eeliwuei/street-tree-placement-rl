# -*- coding: utf-8 -*-
"""Pedestrian-zone cooling and 30 % transmissivity (protocol frozen 2026-12-20 before any run).

Per held-out condition (the 332 of e12, same greedy and policy designs, taken from e12.configs()):
  V0  : no-tree base, greedy, policy, and every valid seed of the condition's best tier-1 rule,
        keeping the hourly Tmrt fields of the 09-15 window
        -> C1 pedestrian cooling (mean over mask P of window-mean Tmrt reduction)
        -> C2 cell-hours in P above 55 and 60 degC
        -> block cooling cool_A, as a check against e12 (greedy and policy) and rules_v2_out (rule seeds)
  T30 : no-tree base, greedy, policy at canopy transmissivity 0.30 -> cool_A  (item B)
Mask P: cells of area A that are not water and lie 2-6 m from the nearest building cell
(building = dsm - dem >= 2 m, the TreePlanter ground test), Euclidean distance in metres.

Run in the solweig environment with the e12 settings (experiments/e123/run_e12.sh):
    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python ped_eval.py --part k --parts 12
Writes ped_out/<site>__<tree>.json; skips conditions already done.
"""
import argparse, inspect, json, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
E123 = ROOT / "experiments/e123"
RULES = ROOT / "experiments/rules/rules_v2_out"
sys.path.insert(0, str(E123))
import e123_lib as L  # noqa: E402
import e12  # noqa: E402  (configs(): the exact greedy/policy designs scored in e12)

OUT = Path(__file__).resolve().parent / "ped_out"
T1 = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]
THRESH = (55.0, 60.0)

# e123_lib.fields with one change: the hourly fields are kept besides the window mean.
import re  # noqa: E402
_src, _n = re.subn(r"^(\s*)res\[o\] = np\.mean\(acc, axis=0\)$",
                   lambda m: f"{m.group(0)}\n{m.group(1)}res[o + '_steps'] = np.stack(acc)",
                   inspect.getsource(L.fields), flags=re.M)
assert _n == 1, _n
_ns = dict(L.__dict__)
exec(compile(_src.replace("def fields(", "def fields_steps(", 1), "fields_steps", "exec"), _ns)
fields_steps = _ns["fields_steps"]


def ped_mask(p):
    building = ~p.ground_full
    dist = ndimage.distance_transform_edt(~building) * float(p.pix)
    m = p.area_A & (dist >= 2.0) & (dist <= 6.0)
    if p.water_full is not None:
        m &= ~p.water_full
    return m


def best_tier1(site, tree):
    R = json.loads((RULES / f"{site}__{tree}.json").read_text())
    J = {}
    for d in R["designs"]:
        if d.get("rule") not in T1:
            continue
        if d["n"] != 10 or not d["spacing_ok"] or not d["cand_ok"] or d["cool_A"] != d["cool_A"]:
            continue
        J.setdefault(d["rule"], []).append(d)
    rule = max(J, key=lambda r: np.mean([d["cool_A"] for d in J[r]]))
    return rule, J[rule]


def metrics(p, P, base, des):
    d = base["tmrt"] - des["tmrt"]
    out = {"cool_A": float(d[p.area_A].mean()), "ped_cool": float(d[P].mean()) if P.any() else None}
    st = des["tmrt_steps"][:, P]
    for th in THRESH:
        out[f"exceed_{int(th)}"] = int((st > th).sum())
    return out


def job(c):
    t0 = time.time()
    s, t = c["site"], c["tree"]
    p = L.load_problem(s, t)
    P = ped_mask(p)
    rule, seeds = best_tier1(s, t)
    out = {"site": s, "tree": t, "n_P": int(P.sum()), "n_A": int(p.area_A.sum()), "best_tier1_rule": rule,
           "greedy_A_e12": c["greedy_A_ref"], "V0": {}, "T30": {}}
    base = fields_steps(p, None, {})
    bst = base["tmrt_steps"][:, P]
    out["V0"]["base"] = {f"exceed_{int(th)}": int((bst > th).sum()) for th in THRESH}
    out["V0"]["base"]["tmrt_P_mean"] = float(base["tmrt"][P].mean()) if P.any() else None
    out["V0"]["greedy"] = metrics(p, P, base, fields_steps(p, c["greedy"], {}))
    out["V0"]["policy"] = metrics(p, P, base, fields_steps(p, c["policy"], {}))
    out["V0"]["rule"] = []
    for d in seeds:
        m = metrics(p, P, base, fields_steps(p, d["pos"], {}))
        m.update(seed=d["seed"], cool_A_logged=d["cool_A"])
        out["V0"]["rule"].append(m)
    var = {"trans": 0.30}
    b30 = L.fields(p, None, var)
    for dn in ("greedy", "policy"):
        out["T30"][dn] = {"cool_A": L.cool_A(p, b30, L.fields(p, c[dn], var))}
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only", nargs=2, metavar=("SITE", "TREE"))
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cs = e12.configs()
    assert len(cs) == 332, len(cs)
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
