# -*- coding: utf-8 -*-
"""Policy against the corrected-kernel greedy on the 332 held-out conditions (main setting V0).

Reads only existing files, runs no SOLWEIG:
  experiments/e123/e12_results.jsonl          policy and original greedy cooling per condition (V0)
  <DATA_ROOT>/policy/exported_fix2/*.npz       greedy_A (original greedy) and greedy_k0_A (greedy built
                                               with the corrected kernel), both scored with the corrected physics
Writes experiments/rules/greedy_k0_check.json. City-cluster bootstrap as in cluster_ci.py (10000 draws, seed 0).
The corrected-kernel greedy still uses the original TreePlanter spacing rule.
"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402

E12 = ROOT / "experiments/e123/e12_results.jsonl"
NPZ = data_path("policy", "exported_fix2")
OUT = Path(__file__).resolve().parent / "greedy_k0_check.json"


def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)


rng = np.random.default_rng(0)


def cboot(vals, cities, n=10000):
    vals = np.asarray(vals, float); cs = np.asarray(cities); U = np.unique(cs)
    idx = {u: np.where(cs == u)[0] for u in U}
    bs = np.empty(n)
    for b in range(n):
        pick = rng.choice(U, len(U))
        bs[b] = vals[np.concatenate([idx[u] for u in pick])].mean()
    return [float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(U), len(vals)]


def summary(r, cs):
    r = np.asarray(r)
    return {"mean_ci": cboot(r, cs), "win": float(np.mean(r > 1)), "n_below_1": int(np.sum(r < 1)),
            "min": float(r.min()), "median": float(np.median(r)), "max": float(r.max())}


rows = []
for line in open(E12):
    x = json.loads(line)
    z = np.load(NPZ / f"{x['site']}__{x['tree']}.npz")
    v = x["var"]["V0"]
    assert abs(v["greedy"]["cool_A"] / float(z["greedy_A"]) - 1) < 1e-9, (x["site"], x["tree"])
    rows.append(dict(site=x["site"], tree=x["tree"], city=city(x["site"]), policy=v["policy"]["cool_A"],
                     greedy=v["greedy"]["cool_A"], greedy_k0=float(z["greedy_k0_A"])))

pol = np.array([r["policy"] for r in rows]); g = np.array([r["greedy"] for r in rows])
gk = np.array([r["greedy_k0"] for r in rows]); cs = [r["city"] for r in rows]
tree = np.array([r["tree"] for r in rows])
out = {"n_conditions": len(rows),
       "policy_vs_greedy": summary(pol / g, cs),
       "policy_vs_greedy_k0": summary(pol / gk, cs),
       "total_ratio": {"vs_greedy": float(pol.sum() / g.sum()), "vs_greedy_k0": float(pol.sum() / gk.sum())},
       "by_tree_vs_greedy_k0": {t: summary((pol / gk)[tree == t], [c for c, tt in zip(cs, tree) if tt == t])
                                for t in ("small", "large")},
       "greedy_k0_over_greedy_heldout": {"mean": float((gk / g).mean()), "min": float((gk / g).min()),
                                          "max": float((gk / g).max())},
       "mean_cooling_K": {"greedy": float(g.mean()), "greedy_k0": float(gk.mean()), "policy": float(pol.mean())},
       "worst_vs_greedy_k0": sorted(({"site": r["site"], "tree": r["tree"], "ratio": r["policy"] / r["greedy_k0"]}
                                     for r in rows), key=lambda d: d["ratio"])[:10]}

# The range printed in the manuscript before this check was taken over every exported condition, not the held-out set.
allr = []
for f in sorted(NPZ.glob("*.npz")):
    z = np.load(f)
    if "greedy_k0_A" in z.files:
        allr.append(float(z["greedy_k0_A"]) / float(z["greedy_A"]))
allr = np.array(allr)
out["greedy_k0_over_greedy_all_exported"] = {"n": len(allr), "mean": float(allr.mean()),
                                              "min": float(allr.min()), "max": float(allr.max())}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ("policy_vs_greedy", "policy_vs_greedy_k0", "total_ratio",
                                      "greedy_k0_over_greedy_heldout", "greedy_k0_over_greedy_all_exported")}, indent=1))
