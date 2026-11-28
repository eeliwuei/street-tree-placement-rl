# -*- coding: utf-8 -*-
"""E5 follow-up analysis (not pre-specified, exploratory): each arm vs menu_random; correlation of the cheap increment
with the true gain within the offline menu; how LLM picks relate to the cheap ranking; split by start."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_report as R
C = R.load()
arms = R.ARMS + ["E4random"]
def gain(c, a, st):
    tr = np.array(c["arms"][f"{a}|{st}"]["trace"]) / c["ref0"]; return 100 * (tr[-1] - tr[0])
for st in ("both", "ref", "policy"):
    print(f"\n--- start {st}: arm - menu_random (paired Wilcoxon, exploratory)")
    for a in arms:
        if a == "menu_random": continue
        d = []
        for c in C.values():
            sts = ("ref", "policy") if st == "both" else (st,)
            d.append(np.mean([gain(c, a, s) - gain(c, "menu_random", s) for s in sts]))
        d = np.array(d); p = wilcoxon(d).pvalue if np.any(d) else 1
        print(f"{a:10s} {d.mean():+.2f}  p={p:.3g}  win {(d>0).mean():.2f}")
# offline: within-menu spearman(dcheap, true gain), and gains of the move/nudge kinds
print("\n--- offline menu: cheap increment vs true gain")
rs = []; km = {"move": [], "nudge": []}; frac = {}
for f in sorted(Path(R.ROOT / "e5_off/e5_offline_out").glob("*.json")):
    r = json.loads(f.read_text())
    for st, S in r["starts"].items():
        v = np.array(S["menu_true"]) - S["a0"]; dc = np.array([m["dcheap"] for m in S["menu"]])
        rho = spearmanr(dc, v).statistic; rs.append(rho)
        kinds = np.array([m["kind"] for m in S["menu"]])
        for k in km: km[k].append((v[kinds == k] > 0).mean() if (kinds == k).any() else np.nan)
        print(f"{r['site'][:22]:22s} {r['tree']:5s} {st:6s} n={len(v):3d} rho={rho:+.2f}  positive share {(v>0).mean():.2f}  pool best {v.max()*1000:+.1f}mK")
        for rep in S["reps"]:
            for a, x in rep.items(): frac.setdefault(a, []).append(x["frac_kind_move"])
print(f"rho median {np.median(rs):+.2f}  mean {np.mean(rs):+.2f}; positive share move {np.nanmean(km['move']):.2f} nudge {np.nanmean(km['nudge']):.2f}")
print("share of move among picks:", {a: round(float(np.mean(v)), 2) for a, v in frac.items()})
# online: position of LLM picks on dcheap (dcheap quantile stored in rounds)
print("\n--- online dcheap quantile from per-round info of each arm (if present)")
for a in ("rule", "rule_hist", "llm", "llm_think", "menu_random"):
    q = [r.get("dcheap_q") for c in C.values() for s in ("ref", "policy") for r in c["arms"][f"{a}|{s}"].get("rounds", []) if r.get("dcheap_q") is not None]
    if q: print(a, np.round(np.nanmean(np.array(q, float), axis=0), 4).tolist())
