# -*- coding: utf-8 -*-
"""Extra summaries asked for in review, from stored results only (no simulation): held-out dividends by Koeppen group and
recovery, greedy and policy against the best tier-1 rule, equal-budget search with city intervals, policy ratio by city.
City-cluster bootstrap, 10,000 draws, seed 0. Writes review_checks.json."""
import json, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
R = [r for r in json.loads((H / "rules_rows.json").read_text()) if r["held"]]


def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    return re.sub(r"_t\d+_\d+$", "", s).replace("g3_", "")


def boot(num, den, cs):
    """ratio of sums (den = ones gives a mean) with its city interval"""
    U = np.unique(cs)
    a, b = (np.array([np.asarray(x, float)[cs == u].sum() for u in U]) for x in (num, den))
    d = np.random.default_rng(0).integers(0, len(U), (10000, len(U)))
    q = a[d].sum(1) / b[d].sum(1)
    return [round(float(v), 5) for v in (a.sum() / b.sum(), *np.percentile(q, [2.5, 97.5]))] + [len(cs), len(U)]


out = {}
sets = {"all": lambda r: True, "A": lambda r: r["kop"] == "A", "B": lambda r: r["kop"] == "B", "C": lambda r: r["kop"] == "C",
        "D": lambda r: r["kop"] == "D", "small": lambda r: r["k"][1] == "small", "large": lambda r: r["k"][1] == "large"}
for n, f in sets.items():
    S = [r for r in R if f(r)]; c = np.array([r["city"] for r in S]); one = np.ones(len(S))
    X = {k: np.array([r[k] for r in S], float) for k in ("greedy", "pol", "best", "J_best_tier1", "J_best_tier1_anyseed", "J_sunny_row")}
    rule = X["J_best_tier1"]
    out[n] = {"dividend_K": boot(X["best"] - rule, one, c), "dividend_pct": boot(X["best"] / rule - 1, one, c), "rule_over_greedy": boot(rule / X["greedy"], one, c),
              "greedy_vs_rule_pct": boot(X["greedy"] / rule - 1, one, c), "greedy_vs_rule_pooled_pct": boot(X["greedy"] - rule, rule, c),
              "greedy_vs_rule_K": boot(X["greedy"] - rule, one, c), "greedy_wins": float((X["greedy"] > rule).mean()),
              "best_vs_rule_pooled_pct": boot(X["best"] - rule, rule, c), "policy_gain_pct": boot(X["pol"] / rule - 1, one, c),
              "recovery": boot(X["pol"] - rule, X["best"] - rule, c), "mean_K": {k: float(v.mean()) for k, v in X.items()}}
G = [json.loads(f.read_text()) for f in sorted((H.parent / "e123/e4_out").glob("*.json"))]
G = [r for r in G if r.get("done")]
UNSEEN = {"athens", "baghdad", "buenosaires", "istanbul", "kinshasa", "lima", "manila", "montreal", "nairobi"}
subs = {"all": lambda r: True, "small": lambda r: r["tree"] == "small", "large": lambda r: r["tree"] == "large", "unseen": lambda r: city(r["site"]) in UNSEEN}
for m in ("V0", "ISO"):
    for n, f in subs.items():
        S = [r for r in G if f(r)]; c = np.array([city(r["site"]) for r in S])
        for i in (0, 6):
            d = [100 * (r[m]["policy"]["trace"][i] - r[m]["ref"]["trace"][i]) / r[m]["ref0"] for r in S]
            out[f"search_{m}_{n}_{96 if i else 0}"] = boot(d, np.ones(len(d)), c)
by = {}
for r in R: by.setdefault((r["city"], r["kop"], r["unseen"]), []).append(r["pol"] / r["greedy"])
out["policy_by_city"] = {k[0]: [k[1], bool(k[2]), len(v), round(float(np.mean(v)), 4), round(float(np.min(v)), 4)] for k, v in sorted(by.items())}
(H / "review_checks.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, json.dumps(v))
