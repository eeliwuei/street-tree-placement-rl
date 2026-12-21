# -*- coding: utf-8 -*-
"""Policy against the spacing-aligned greedy (greedy_spacing.py) on the 332 held-out conditions (V0).
Reads e12_results.jsonl and greedy_spacing_out/*.json; writes greedy_spacing_check.json.
City-cluster bootstrap as in cluster_ci.py (10000 draws, seed 0)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from tree_rl_paths import ROOT  # noqa: E402

E12 = ROOT / "experiments/e123/e12_results.jsonl"
OUT_DIR = HERE / "greedy_spacing_out"


def city(s):
    import re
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


rows, missing, errors = [], [], []
for line in open(E12):
    x = json.loads(line)
    f = OUT_DIR / f"{x['site']}__{x['tree']}.json"
    if not f.exists():
        missing.append([x["site"], x["tree"]]); continue
    g = json.loads(f.read_text())
    if "error" in g:
        errors.append([x["site"], x["tree"], g["error"]]); continue
    v = x["var"]["V0"]
    rows.append(dict(site=x["site"], tree=x["tree"], city=city(x["site"]), policy=v["policy"]["cool_A"],
                     greedy=v["greedy"]["cool_A"], greedy_k0=g["greedy_k0_A_npz"], greedy_sp=g["cool_A"],
                     n_placed=g["n_placed"], full=g["greedy_full_used"], spacing_ok=g["spacing_ok"]))

pol, g, gk, gs = (np.array([r[k] for r in rows]) for k in ("policy", "greedy", "greedy_k0", "greedy_sp"))
cs = [r["city"] for r in rows]; tree = np.array([r["tree"] for r in rows])
out = {"n_conditions": len(rows), "missing": missing, "errors": errors,
       "n_greedy_full_used": int(sum(r["full"] for r in rows)),
       "n_fewer_than_10": int(sum(r["n_placed"] < 10 for r in rows)),
       "n_spacing_violations": int(sum(not r["spacing_ok"] for r in rows)),
       "n_identical_to_greedy_k0": int(np.sum(np.isclose(gs, gk, rtol=1e-9, atol=0))),
       "policy_vs_greedy": summary(pol / g, cs),
       "policy_vs_greedy_k0": summary(pol / gk, cs),
       "policy_vs_greedy_spacing": summary(pol / gs, cs),
       "total_ratio_vs_greedy_spacing": float(pol.sum() / gs.sum()),
       "by_tree_vs_greedy_spacing": {t: summary((pol / gs)[tree == t], [c for c, tt in zip(cs, tree) if tt == t])
                                     for t in ("small", "large")},
       "greedy_spacing_over_greedy": {"mean": float((gs / g).mean()), "min": float((gs / g).min()), "max": float((gs / g).max())},
       "greedy_spacing_over_greedy_k0": {"mean": float((gs / gk).mean()), "min": float((gs / gk).min()), "max": float((gs / gk).max())},
       "mean_cooling_K": {"greedy": float(g.mean()), "greedy_k0": float(gk.mean()), "greedy_spacing": float(gs.mean()),
                          "policy": float(pol.mean())},
       "worst_vs_greedy_spacing": sorted(({"site": r["site"], "tree": r["tree"], "ratio": r["policy"] / r["greedy_sp"]}
                                          for r in rows), key=lambda d: d["ratio"])[:10]}
(HERE / "greedy_spacing_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k not in ("by_tree_vs_greedy_spacing",)}, indent=1))
