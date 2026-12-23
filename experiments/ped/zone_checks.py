# -*- coding: utf-8 -*-
"""Summary of zone_robust.py and street_zone.py (protocols in their docstrings) and of the checks on earlier zone results
asked for in review. City-cluster bootstrap, 10,000 draws, seed 0. Ratios are ratios of mean coolings.
Writes zone_checks.json."""
import json, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
T1 = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]


def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    return "bilbao" if s.startswith("bilbao") else re.sub(r"_t\d{4}_\d{4}$", "", s)


def boot(a, b, cs):
    a, b = np.asarray(a, float), np.asarray(b, float); U = np.unique(cs)
    sa, sb = (np.array([x[cs == u].sum() for u in U]) for x in (a, b))
    d = np.random.default_rng(0).integers(0, len(U), (10000, len(U)))
    q = sa[d].sum(1) / sb[d].sum(1)
    return [round(float(v), 4) for v in (a.sum() / b.sum(), *np.percentile(q, [2.5, 97.5]))] + [len(a)]


def compare(rows, x, y):
    """x against y over the conditions where both exist"""
    k = [r for r in rows if r.get(x) is not None and r.get(y) is not None]
    a, b, c = np.array([r[x] for r in k]), np.array([r[y] for r in k]), np.array([r["c"] for r in k])
    return {"mean": [round(float(a.mean()), 4), round(float(b.mean()), 4)], "diff_K": boot(a - b, np.ones(len(a)), c), "ratio": boot(a, b, c),
            "win": round(float((a > b).mean()), 4)}


def table(scores, key):
    by = {}
    for m in scores:
        by.setdefault(m["design"], []).append(m[key])
    v = {k: float(np.mean(x)) for k, x in by.items() if x[0] is not None}
    if any(r in v for r in T1):
        b = max((r for r in T1 if r in v), key=v.get)
        v["best_rule"], v["which"] = v[b], b
    return v


def block(rows):
    names = ["S", "Z", "greedy", "policy", "best_rule"] + T1
    o = {"n": len(rows), "mean_K": {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in names if any(k in r for r in rows)},
         "best_rule_is": {k: sum(r.get("which") == k for r in rows) for k in T1}}
    for x, y in (("S", "best_rule"), ("S", "building_side"), ("S", "greedy"), ("S", "Z"), ("Z", "best_rule"), ("Z", "building_side"), ("Z", "greedy"),
                 ("building_side", "greedy"), ("greedy", "best_rule"), ("policy", "greedy"), ("sunny_row", "greedy")):
        if all(any(k in r for r in rows) for k in (x, y)):
            o[f"{x}_vs_{y}"] = compare(rows, x, y)
    return o


out = {}
D = [json.loads(f.read_text()) for f in sorted((H / "zone_robust_out").glob("*.json"))]
out["errors"] = [d["site"] for d in D if "error" in d]; D = [d for d in D if "error" not in d]
out["max_dev_from_earlier_K"] = max(d["max_dev"] for d in D)
cells = {}
for f in (H.parent / "rules/rules_v2_out").glob("*.json"):
    for d in json.loads(f.read_text())["designs"]:
        if d.get("rule") == "building_side": cells[f.stem] = d["bside_cells"]
for setting in ("V0", "T30", "ISO"):
    for z in ("P", "B04", "B210", "B010", "A"):
        rows = [dict(table(d["scores"][setting], z), c=city(d["site"]), tree=d["tree"], n=d["n"][z] / d["n"]["A"], cells=cells[f"{d['site']}__{d['tree']}"])
                for d in D if d["n"][z] > 0]
        o = block(rows); o["zone_share"] = round(float(np.mean([r["n"] for r in rows])), 3)
        for t in ("small", "large"): o[t] = block([r for r in rows if r["tree"] == t])
        if (setting, z) == ("V0", "P"):
            o["eligible_cells"] = {"median": float(np.median([r["cells"] for r in rows])), "under_20": sum(r["cells"] < 20 for r in rows)}
            o["without_under_20"] = block([r for r in rows if r["cells"] >= 20])
        out[f"{setting}_{z}"] = o
Q = [json.loads(f.read_text()) for f in sorted((H / "street_zone_out").glob("*.json"))]
out["street_errors"] = [d["site"] for d in Q if "error" in d]
out["street_left_out"] = [f"{d['site']}__{d['tree']}" for d in Q if "error" not in d and "S" not in d]
Q = [d for d in Q if "S" in d]
if Q:
    rows = [dict(table(d["scores"], "R"), S=d["S"]["R"], c=city(d["site"]), tree=d["tree"]) for d in Q]
    o = block(rows)
    for t in ("small", "large"): o[t] = block([r for r in rows if r["tree"] == t])
    w = lambda a, b: round(float(np.mean([d[a] / d[b] for d in Q if d[b]])), 3)
    o["share_of_ground"], o["share_of_R_in_P"], o["share_of_P_in_R"] = w("n_R", "n_A"), w("n_RP", "n_R"), w("n_RP", "n_P")
    o["S_block_mean_K"], o["S_in_P_K"] = (round(float(np.mean([d["S"][k] for d in Q])), 4) for k in ("A", "P"))
    o["feasible"] = [sum(d["S"]["n"] == 10 for d in Q), sum(d["S"]["spacing_ok"] for d in Q), len(Q)]
    out["street"] = o
# mean cooling with intervals per design and ground, for the figure; street greedy over the block and in P from its own runs
out["cooling"] = {}
S = {(d["site"], d["tree"]): d["S"] for d in Q}
for z in ("A", "P", "R"):
    src = [(d, d["scores"]["V0"]) for d in D] if z != "R" else [(d, d["scores"]) for d in Q]
    rows = [dict(table(sc, z), c=city(d["site"]), S=S.get((d["site"], d["tree"]), {}).get(z)) for d, sc in src]
    out["cooling"][z] = {}
    for k in ["S", "Z", "greedy", "policy", "best_rule"] + T1:
        r = [x for x in rows if x.get(k) is not None]
        if r:
            out["cooling"][z][k] = boot([x[k] for x in r], np.ones(len(r)), np.array([x["c"] for x in r]))
(H / "zone_checks.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    for k, v in out.items():
        if isinstance(v, dict) and "n" in v:
            print("==", k, v["n"], v["mean_K"], v["best_rule_is"])
            for q, x in v.items():
                if "_vs_" in q: print("   ", q, x["diff_K"][:3], x["ratio"][:3], x["win"])
        else: print("==", k, v)
