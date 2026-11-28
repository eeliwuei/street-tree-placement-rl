# -*- coding: utf-8 -*-
"""E6 analysis: GA/ILS (e6_out) merged with E4 hill climbing (V0) on the 162 unseen-city conditions.
Ratio = best-so-far cool_A / greedy cool_A (ref0). City-cluster bootstrap 10,000, 95 % percentile.
Output: e6_summary.json, e6_rows.json (for fig_budget), printed table."""
import json, glob, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tree_rl_paths import ROOT  # noqa: E402
E4 = ROOT / "experiments/e123/e4_out"
BUD = [0, 16, 32, 48, 64, 80, 96]
def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)
def at(tr, ev, b):
    v = [t for t, e in zip(tr, ev) if e <= b]
    return max(v) if v else np.nan
rows = []
for f in sorted(glob.glob(str(HERE / "e6_out/*.json"))):
    R = json.load(open(f))
    if not R.get("done"): continue
    e4f = E4 / f"{R['site']}__{R['tree']}.json"
    if not e4f.exists(): continue
    e4 = json.load(open(e4f)).get("V0")
    if not e4: continue
    g = R["ref0"]; row = {"site": R["site"], "tree": R["tree"], "city": city(R["site"]), "pol0": R["policy0"] / g, "dev": R["ref0_dev"]}
    M = {"HC_greedy": e4["ref"], "HC_policy": e4["policy"]}
    for m in ("GA_rand", "GA_greedy", "ILS_greedy", "ILS_policy"): M[m] = R[m]
    for m, d in M.items():
        row[m] = [at(d["trace"], d["evals"], b) / g for b in BUD]
    rows.append(row)
print("conditions", len(rows), "cities", len({r["city"] for r in rows}), "max ref0_dev", max(r["dev"] for r in rows))
cs = np.array([r["city"] for r in rows]); U = np.unique(cs); rng = np.random.default_rng(0)
idx = {c: np.where(cs == c)[0] for c in U}
BS = [np.concatenate([idx[c] for c in rng.choice(U, len(U))]) for _ in range(10000)]
def ci(v):
    v = np.asarray(v, float); m = np.nanmean(v); bs = [np.nanmean(v[b]) for b in BS]
    return [float(m), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
METH = ["HC_greedy", "HC_policy", "GA_rand", "GA_greedy", "ILS_greedy", "ILS_policy"]
S = {"n": len(rows), "cities": len(U), "budgets": BUD, "policy0": ci([r["pol0"] for r in rows]), "curves": {}, "pairs": {}, "reach": {}}
for m in METH:
    S["curves"][m] = [ci([r[m][i] for r in rows]) if not np.all(np.isnan([r[m][i] for r in rows])) else None for i in range(len(BUD))]
P = [("HC_policy", m) for m in METH if m != "HC_policy"] + [("ILS_policy", "ILS_greedy"), ("GA_greedy", "HC_greedy"), ("ILS_greedy", "HC_greedy"), ("ILS_policy", "HC_policy")]
for a, b in P:
    d = [100 * (r[a][-1] - r[b][-1]) for r in rows]
    S["pairs"][f"{a}-{b}"] = {"diff_pp": ci(d), "win": float(np.mean([r[a][-1] > r[b][-1] for r in rows]))}
for m in ("HC_greedy", "GA_rand", "GA_greedy", "ILS_greedy"):
    elig = [r for r in rows if r["pol0"] > 1]   # conditions where the policy design beats greedy
    hit = [next((BUD[i] for i in range(len(BUD)) if r[m][i] == r[m][i] and r[m][i] >= r["pol0"]), None) for r in elig]
    h = [x for x in hit if x is not None]
    S["reach"][m] = {"eligible": len(elig), "n": len(h), "median_evals": float(np.median(h)) if h else None}
for t in ("small", "large"):
    sub = [r for r in rows if r["tree"] == t]
    S[f"at96_{t}"] = {m: float(np.mean([r[m][-1] for r in sub])) for m in METH} | {"n": len(sub)}
json.dump(S, open(HERE / "e6_summary.json", "w"), indent=1)
json.dump(rows, open(HERE / "e6_rows.json", "w"))
print(f"policy (0 eval) {S['policy0'][0]:.4f} [{S['policy0'][1]:.4f},{S['policy0'][2]:.4f}]")
for m in METH:
    print(m.ljust(11), " ".join("   -   " if c is None else f"{c[0]:.4f}" for c in S["curves"][m]), "| 96:", "[%.4f,%.4f]" % tuple(S["curves"][m][-1][1:]))
for k, v in S["pairs"].items():
    print(k.ljust(24), "%+.2f pp [%+.2f,%+.2f]" % tuple(v["diff_pp"]), f"win {v['win']:.0%}")
for k, v in S["reach"].items(): print("reach policy0", k, v)
for t in ("small", "large"): print(t, {k: round(v, 4) for k, v in S[f"at96_{t}"].items()})
