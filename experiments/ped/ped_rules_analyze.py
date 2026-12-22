# -*- coding: utf-8 -*-
"""Analysis for the second protocol step (fixed 2026-12-20 after the first results, before its own runs). Reads ped_out/ (greedy, policy) and
ped_rules_out/ (every valid rule design); writes ped_rules_summary.json.
City-cluster bootstrap: 10,000 draws, seed 0 (as cluster_ci.py)."""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
T1 = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]
T2 = ["shade_area", "hotspot"]
rng = np.random.default_rng(0)


def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)


def cboot(vals, cities, n=10000):
    vals = np.asarray(vals, float); cs = np.asarray(cities); U = np.unique(cs)
    idx = {u: np.where(cs == u)[0] for u in U}
    bs = np.empty(n)
    for b in range(n):
        pick = rng.choice(U, len(U))
        bs[b] = vals[np.concatenate([idx[u] for u in pick])].mean()
    return [float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(U), len(vals)]


rows, errors = [], []
for f in sorted((HERE / "ped_rules_out").glob("*.json")):
    r = json.loads(f.read_text())
    if "error" in r:
        errors.append([r["site"], r["tree"]]); continue
    e = json.loads((HERE / "ped_out" / f.name).read_text())
    by = defaultdict(list)
    for m in r["designs"]:
        by[m["rule"]].append(m)
    mean = lambda rule, k: float(np.mean([m[k] for m in by[rule]])) if by.get(rule) else None
    rows.append({"site": r["site"], "tree": r["tree"], "city": city(r["site"]), "base_ok": r["base_matches_ped_eval"],
                 "cool_A_ok": all(abs(m["cool_A"] - m["cool_A_logged"]) < 1e-9 for m in r["designs"]),
                 "base": e["V0"]["base"], "greedy": e["V0"]["greedy"], "policy": e["V0"]["policy"],
                 "rule": {k: {"ped_cool": mean(k, "ped_cool"), "exceed_55": mean(k, "exceed_55"),
                              "exceed_60": mean(k, "exceed_60")} for k in T1 + T2 if by.get(k)},
                 "single": {k: max(m["ped_cool"] for m in by[k]) for k in T1 + T2 if by.get(k)}})

cs = [r["city"] for r in rows]
g = np.array([r["greedy"]["ped_cool"] for r in rows]); p = np.array([r["policy"]["ped_cool"] for r in rows])
out = {"n_conditions": len(rows), "errors": errors,
       "checks": {"base_matches": all(r["base_ok"] for r in rows), "rule_cool_A_matches_log": all(r["cool_A_ok"] for r in rows)},
       "per_rule": {}}
for k in T1 + T2:
    have = [i for i, r in enumerate(rows) if k in r["rule"]]
    v = np.array([rows[i]["rule"][k]["ped_cool"] for i in have])
    out["per_rule"][k] = {"n": len(have), "mean_K": float(v.mean()),
                          "over_greedy": cboot(v / g[have], [cs[i] for i in have]),
                          "share_beating_greedy": float(np.mean(v > g[have]))}

best = [max((k for k in T1 if k in r["rule"]), key=lambda k: r["rule"][k]["ped_cool"]) for r in rows]
b = np.array([r["rule"][k]["ped_cool"] for r, k in zip(rows, best)])
allbest = np.array([max([r["greedy"]["ped_cool"], r["policy"]["ped_cool"]] + [x["ped_cool"] for x in r["rule"].values()]) for r in rows])
out["best_ped_tier1"] = {"rule_counts": dict(Counter(best).most_common()), "mean_K": float(b.mean()),
                         "greedy_over_rule": cboot(g / b, cs), "policy_over_rule": cboot(p / b, cs),
                         "share_greedy_beats_rule": float(np.mean(g > b)), "greedy_minus_rule_K": cboot(g - b, cs)}
out["ped_dividend"] = {"best_evaluated_mean_K": float(allbest.mean()), "dividend_K": cboot(allbest - b, cs),
                       "dividend_pct_of_rule": cboot(100 * (allbest - b) / b, cs),
                       "best_evaluated_counts": dict(Counter(
                           max([("greedy", r["greedy"]["ped_cool"]), ("policy", r["policy"]["ped_cool"])] +
                               [(k, x["ped_cool"]) for k, x in r["rule"].items()], key=lambda t: t[1])[0] for r in rows).most_common())}
lo, hi = out["best_ped_tier1"]["greedy_over_rule"][1:3]
out["reading"] = ("a simulation-free rule matched or beat greedy in the pedestrian zone" if lo <= 1 else
                  "greedy beat the best pedestrian tier-1 rule; report the pedestrian dividend")
out["C2"] = {}
for th in (55, 60):
    k = f"exceed_{th}"
    keep = [i for i, r in enumerate(rows) if r["base"][k] > 0]
    base = np.array([rows[i]["base"][k] for i in keep], float)
    red = lambda vals: np.array(vals, float)
    rg = red([base[j] - rows[i]["greedy"][k] for j, i in enumerate(keep)])
    rp = red([base[j] - rows[i]["policy"][k] for j, i in enumerate(keep)])
    rb = red([base[j] - rows[i]["rule"][best[i]][k] for j, i in enumerate(keep)])
    c2 = [cs[i] for i in keep]
    out["C2"][f"{th}C"] = {"n_dropped": len(rows) - len(keep), "greedy": cboot(rg, c2), "best_ped_tier1": cboot(rb, c2),
                           "policy": cboot(rp, c2), "greedy_minus_rule": cboot(rg - rb, c2)}
# Added 2026-12-22, after the fixed analysis: best single design per condition (every rule seed on its own), the
# definition used for the block-mean dividend. The fixed analysis above enters rules at their seed means.
single = [max([("greedy", r["greedy"]["ped_cool"]), ("policy", r["policy"]["ped_cool"])] + list(r["single"].items()),
              key=lambda t: t[1]) for r in rows]
s = np.array([v for _, v in single])
out["ped_dividend_single_design"] = {"best_design_mean_K": float(s.mean()), "dividend_K": cboot(s - b, cs),
                                     "dividend_pct_of_rule": cboot(100 * (s - b) / b, cs),
                                     "ratio_of_means_pct": float(100 * (s.mean() / b.mean() - 1)),
                                     "best_design_counts": dict(Counter(k for k, _ in single).most_common())}
(HERE / "ped_rules_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
