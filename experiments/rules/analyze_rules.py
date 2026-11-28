# -*- coding: utf-8 -*-
"""Summary of the rule baselines. Per condition J (mean Tmrt reduction over the analysis ground, K):
  rules: shade_area, sunny_row, even_spread, random, ... (mean of 5 seeds); plus the best rule per condition
  (the comparison most favourable to rules).
  greedy: TreePlanter greedy (npz greedy_A). policy: p16surr argmax at iteration 40 (zero physics evaluations).
  best: best known design = maximum cool_A over all training logs of the corrected-physics runs + E3 + E4 (V0) +
  rule designs (+ E6 with WITH_E6=1) (note: training conditions had a much larger search budget than held-out ones).
Metrics: dividend D = J_best - J_rule (K); equivalent trees = 10*D/J_rule; policy vs rule J_pol - J_rule;
recovery rho = (J_pol - J_rule)/(J_best - J_rule).
Confidence intervals: city-cluster bootstrap. Groups: all / train / held-out / unseen cities (9) / climate group
(first Köppen letter) x tree size. Usage: WITH_E6=1 python analyze_rules.py > rules_analysis95_e6.txt"""
import json, re, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402
EXP = ROOT / "experiments"
HERE = Path(__file__).resolve().parent
RUNS = ["p10g_grpo_fix2_dil_s42", "p10g_grpo_fix2_dil_s43", "p11_grpo_fix2_dil_s42", "p12d_grpo_fix2_dil_s42",
        "p13ratio_grpo_fix2_dil_s42", "p15ctl_from_p11", "p15surr_from_p11", "p16ctl_from_p11", "p16surr_from_p11"]
split = json.loads((EXP / "exit/split_v1.json").read_text())
held = {tuple(k) for k in split["held_out"]}; unseen = {tuple(k) for k in split["unseen"]}
cid = json.loads((HERE / "cities_index.json").read_text())
KOP_CITY = {"gothenburg": "Cfb", "bilbao": "Cfb", "athens": "Csa", "amsterdam": "Cfb", "marseille": "Csa", "phoenix": "BWh"}
for d in cid["sites"]:
    KOP_CITY.setdefault(d["city"], d["koppen"])
def city(s):
    if s in ("jarntorget", "kronhuset"): return "gothenburg"
    if s.startswith("bilbao"): return "bilbao"
    return re.sub(r"_t\d{4}_\d{4}$", "", s)
best, pol = {}, {}
def upd(k, v):
    if v > best.get(k, -1e9): best[k] = v
for r in RUNS:
    for l in open(data_path("policy/runs") / r / "designs.jsonl"):
        d = json.loads(l); k = (d["site"], d["tree"])
        if len(d["pos"]) != 10: continue
        upd(k, d["cool_A"])
        if r == "p16surr_from_p11" and d["tag"] == "eval" and d["it"] == 40: pol[k] = d["cool_A"]
for f in glob.glob(str(EXP / "e123/e4_out/*.json")):
    e = json.loads(open(f).read())
    if "V0" in e:
        for st in ("ref", "policy"):
            if st in e["V0"]: upd((e["site"], e["tree"]), max(e["V0"][st]["trace"]))
for f in glob.glob(str(EXP / "e123/e3_out/*.json")):
    try:
        e = json.loads(open(f).read())
    except Exception: continue
    for v in e.values() if isinstance(e, dict) else []:
        if isinstance(v, dict) and "site" in e:
            if "A" in v: upd((e["site"], e["tree"]), float(v["A"]))
            if "trace" in v:
                tv = [t for t in v["trace"] if isinstance(t, (int, float))]
                if tv: upd((e["site"], e["tree"]), max(tv))
if __import__("os").environ.get("WITH_E6"):
    for f in glob.glob(str(HERE / "e6_out/*.json")):
        e = json.loads(open(f).read())
        if not e.get("done"): continue
        for m in ("GA_rand", "GA_greedy", "ILS_greedy", "ILS_policy"):
            if m in e: upd((e["site"], e["tree"]), max(e[m]["trace"]))
rows = []
for f in sorted(glob.glob(str(HERE / "rules_v2_out/*.json"))):
    R = json.loads(open(f).read())
    if not R.get("done"): continue
    k = (R["site"], R["tree"]); g = R["greedy_A"]
    J, bad = {}, 0
    for d in R["designs"]:
        if d["n"] != 10 or not d["spacing_ok"] or not d["cand_ok"] or d["cool_A"] != d["cool_A"]:
            bad += 1; continue
        J.setdefault(d["rule"], []).append(d["cool_A"]); upd(k, d["cool_A"])
    if not J or k not in pol: continue
    T1 = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]
    if not any(r in J for r in T1): continue
    anyseed_t1 = max(max(J[r]) for r in T1 if r in J)
    J = {r: float(np.mean(v)) for r, v in J.items()}
    J["best_tier1"] = max(J[r] for r in T1 if r in J)          # best rule after averaging each rule over its 5 seeds
    J["best_tier1_anyseed"] = anyseed_t1                         # most favourable to rules: best of any rule and any seed
    J["best_tier1_rule"] = max((r for r in T1 if r in J), key=lambda r: J[r])
    t2 = [J[r] for r in ("shade_area", "hotspot") if r in J]
    if t2: J["best_tier2"] = max(t2)
    rows.append(dict(bad=bad, k=k, city=city(k[0]), kop=KOP_CITY.get(city(k[0]).replace("g3_", ""), "?")[:1], held=k in held, unseen=k in unseen, greedy=g, pol=pol[k], best=best[k], **{"J_" + r: v for r, v in J.items()}))
print(f"conditions {len(rows)}; with Köppen {sum(r['kop'] != '?' for r in rows)}; excluded designs {sum(r['bad'] for r in rows)}")
from collections import Counter
print("excluded designs by rule:", Counter(d["rule"] for f in sorted(glob.glob(str(HERE / "rules_v2_out/*.json"))) for d in json.loads(open(f).read())["designs"] if d["n"] != 10 or not d["spacing_ok"] or not d["cand_ok"]))
print("best tier-1 rule per condition:", Counter(r["J_best_tier1_rule"] for r in rows).most_common())
for lab, key in (("greedy", "greedy"), ("policy", "pol"), ("best known", "best")):
    print(f"  {lab} mean J {np.mean([r[key] for r in rows]):.4f} K")
rng = np.random.default_rng(0)
def boot(rs, fn):
    cs = sorted({r["city"] for r in rs}); by = {c: [r for r in rs if r["city"] == c] for c in cs}
    v = fn(rs); bs = []
    for _ in range(4000):
        samp = [r for c in rng.choice(cs, len(cs)) for r in by[c]]
        bs.append(fn(samp))
    return v, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
RULES = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random", "shade_area", "hotspot", "best_tier1", "best_tier1_anyseed", "best_tier2", "sunny_row_sp1.5", "sunny_row_sp3.0"]
groups = {"all": rows, "train": [r for r in rows if not r["held"]], "held_out": [r for r in rows if r["held"]], "unseen_cities": [r for r in rows if r["unseen"]]}
for c in "ABCD":
    groups[f"Köppen {c}"] = [r for r in rows if r["kop"] == c]
for t in ("small", "large"):
    groups[f"tree {t}"] = [r for r in rows if r["k"][1] == t]
out = {}
for gname, rs in groups.items():
    if not rs: continue
    print(f"\n== {gname} (n={len(rs)}, cities {len({r['city'] for r in rs})})  mean J K: greedy {np.mean([r['greedy'] for r in rs]):.3f} policy {np.mean([r['pol'] for r in rs]):.3f} best {np.mean([r['best'] for r in rs]):.3f}")
    out[gname] = {}
    for rule in RULES:
        rr = [r for r in rs if "J_" + rule in r and isinstance(r["J_" + rule], float)]
        if not rr: continue
        Jr = lambda x: np.mean([r["J_" + rule] for r in x])
        D = boot(rr, lambda x: np.mean([r["best"] - r["J_" + rule] for r in x]))
        Dr = boot(rr, lambda x: np.mean([(r["best"] - r["J_" + rule]) / r["J_" + rule] for r in x]) * 100)
        Neq = boot(rr, lambda x: np.mean([10 * (r["best"] - r["J_" + rule]) / r["J_" + rule] for r in x]))
        P = boot(rr, lambda x: np.mean([(r["pol"] - r["J_" + rule]) / r["J_" + rule] for r in x]) * 100)
        rho = boot(rr, lambda x: np.sum([r["pol"] - r["J_" + rule] for r in x]) / np.sum([r["best"] - r["J_" + rule] for r in x]))
        win = np.mean([r["pol"] > r["J_" + rule] for r in rr])
        rat = boot(rr, lambda x: np.mean([r["J_" + rule] / r["greedy"] for r in x]))
        out[gname][rule] = dict(ratio_to_greedy=rat, J=Jr(rr), D=D, Drel=Dr, Neq=Neq, pol_vs_rule=P, rho=rho, win=win)
        print(f"  {rule:18s} /greedy {rat[0]:.3f} [{rat[1]:.3f},{rat[2]:.3f}] J {Jr(rr):.3f} K | dividend {D[0]:.3f} K [{D[1]:.3f},{D[2]:.3f}] = +{Dr[0]:.1f}% ~ {Neq[0]:.1f} trees | policy vs rule +{P[0]:.1f}% [{P[1]:.1f},{P[2]:.1f}] win {win:.0%} | recovery {rho[0]:.2f} [{rho[1]:.2f},{rho[2]:.2f}]")
(HERE / "rules_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
(HERE / "rules_rows.json").write_text(json.dumps(rows, ensure_ascii=False, default=list))
