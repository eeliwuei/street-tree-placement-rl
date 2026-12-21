# -*- coding: utf-8 -*-
"""Analysis of pedestrian-zone cooling and 30 % transmissivity, as fixed in the study protocol (frozen 2026-12-20 before the run).
Reads ped_out/*.json, writes ped_summary.json. City-cluster bootstrap: 10,000 draws, seed 0 (as cluster_ci.py).
Extra diagnostics (denominator signs, ratio of sums) are labelled 'diagnostic' and are not part of the decision."""
import json, re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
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


R = [json.loads(f.read_text()) for f in sorted((HERE / "ped_out").glob("*.json"))]
err = [[r["site"], r["tree"]] for r in R if "error" in r]
R = [r for r in R if "error" not in r]
cs = [city(r["site"]) for r in R]
g = np.array([r["V0"]["greedy"]["ped_cool"] for r in R])
p = np.array([r["V0"]["policy"]["ped_cool"] for r in R])
ru = np.array([np.mean([m["ped_cool"] for m in r["V0"]["rule"]]) for r in R])
gA = np.array([r["V0"]["greedy"]["cool_A"] for r in R]); pA = np.array([r["V0"]["policy"]["cool_A"] for r in R])

out = {"n_conditions": len(R), "errors": err,
       "check_block_ratio_policy_greedy": cboot(pA / gA, cs),
       "check_rule_cool_A_matches_log": bool(all(abs(m["cool_A"] - m["cool_A_logged"]) < 1e-9
                                                 for r in R for m in r["V0"]["rule"])),
       "n_P_cells_median": float(np.median([r["n_P"] for r in R])),
       "share_P_of_A_mean": float(np.mean([r["n_P"] / r["n_A"] for r in R])),
       "best_tier1_rule_counts": {k: sum(r["best_tier1_rule"] == k for r in R) for k in sorted({r["best_tier1_rule"] for r in R})}}

# C1
out["C1"] = {"mean_K": {"greedy": float(g.mean()), "policy": float(p.mean()), "best_tier1": float(ru.mean())},
             "policy_over_greedy": cboot(p / g, cs),
             "policy_over_best_tier1": cboot(p / ru, cs),
             "policy_minus_greedy_K": cboot(p - g, cs),
             "policy_minus_best_tier1_K": cboot(p - ru, cs),
             "win_vs_greedy": float(np.mean(p > g)), "win_vs_best_tier1": float(np.mean(p > ru)),
             "diagnostic": {"n_greedy_ped_le_0": int(np.sum(g <= 0)), "n_rule_ped_le_0": int(np.sum(ru <= 0)),
                            "n_policy_ped_le_0": int(np.sum(p <= 0)),
                            "ratio_of_sums_vs_greedy": float(p.sum() / g.sum()),
                            "ratio_of_sums_vs_best_tier1": float(p.sum() / ru.sum()),
                            "median_ratio_vs_greedy": float(np.median(p / g))}}
lo = out["C1"]["policy_over_greedy"][1]; hi = out["C1"]["policy_over_greedy"][2]
out["C1"]["decision"] = ("policy stays the main result" if lo > 1 else
                         "main line becomes the rule benchmark; policy worse than greedy at pedestrian level" if hi < 1 else
                         "main line becomes the rule benchmark")

# C2
out["C2"] = {}
for th in (55, 60):
    k = f"exceed_{th}"
    keep = [i for i, r in enumerate(R) if r["V0"]["base"][k] > 0]
    b = np.array([R[i]["V0"]["base"][k] for i in keep], float)
    red = lambda d: np.array([R[i]["V0"]["base"][k] - R[i]["V0"][d][k] for i in keep], float)
    rg, rp = red("greedy"), red("policy")
    rr = np.array([R[i]["V0"]["base"][k] - np.mean([m[k] for m in R[i]["V0"]["rule"]]) for i in keep])
    c2 = [cs[i] for i in keep]
    out["C2"][f"{th}C"] = {"n_dropped_no_exceedance": len(R) - len(keep),
                           "reduction_cell_hours": {"greedy": cboot(rg, c2), "policy": cboot(rp, c2), "best_tier1": cboot(rr, c2)},
                           "reduction_pct_of_base": {"greedy": cboot(100 * rg / b, c2), "policy": cboot(100 * rp / b, c2),
                                                     "best_tier1": cboot(100 * rr / b, c2)},
                           "policy_minus_greedy_cell_hours": cboot(rp - rg, c2),
                           "policy_minus_best_tier1_cell_hours": cboot(rp - rr, c2)}

# B
g30 = np.array([r["T30"]["greedy"]["cool_A"] for r in R]); p30 = np.array([r["T30"]["policy"]["cool_A"] for r in R])
out["B_T30"] = {"policy_over_greedy": cboot(p30 / g30, cs), "win": float(np.mean(p30 > g30)),
                "greedy_cool_K": float(g30.mean()), "policy_cool_K": float(p30.mean()),
                "greedy_T30_over_V0": float((g30 / gA).mean())}

# Unseen-city row for the sensitivity table (appended after the frozen analysis, so earlier draws are unchanged).
_sp = json.loads((HERE.parent / "exit" / "split_v1.json").read_text())
_un = {tuple(k) for k in _sp["unseen"]}
_u = np.array([(r["site"], r["tree"]) in _un for r in R])
out["B_T30"]["unseen_policy_over_greedy"] = cboot((p30 / g30)[_u], [c for c, x in zip(cs, _u) if x])
out["B_T30"]["pooled_ratio"] = float(p30.sum() / g30.sum())
(HERE / "ped_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
