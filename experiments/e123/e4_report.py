# -*- coding: utf-8 -*-
"""E4 summary: hill climbing from the policy start vs from the greedy start at equal numbers of evaluations.
Site-cluster bootstrap (small and large tree of a site form one cluster). Usage: python e4_report.py > e4_report.txt"""
import json, glob, re
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
city = lambda s: re.sub(r"^g3_", "", re.sub(r"_t\d+_\d+$", "", s))
FULL = {"athens","baghdad","buenosaires","istanbul","kinshasa","lima","manila","montreal","nairobi"}
R = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(H / "e4_out/*.json")))]
R = [r for r in R if r.get("done")]
print("configs", len(R), "V0 ref0 max dev", max(r["V0"]["ref0_dev"] for r in R))
rng = np.random.default_rng(0)
sites = sorted({r["site"] for r in R})
def cboot(vals_by_site, n=4000):
    keys = list(vals_by_site); m = []
    for _ in range(n):
        ks = rng.integers(0, len(keys), len(keys))
        v = np.concatenate([vals_by_site[keys[k]] for k in ks]); m.append(v.mean())
    return np.percentile(m, [2.5, 97.5])
out = {}
for mode in ("V0", "ISO"):
    print(f"\n=== {mode}: best so far / greedy start under this physics (ref0) ===")
    for sub, keep in (("all", lambda r: True), ("small", lambda r: r["tree"] == "small"), ("large", lambda r: r["tree"] == "large"),
                      ("full_heldout", lambda r: city(r["site"]) in FULL)):
        S = [r for r in R if keep(r)]
        line = []
        for i in range(0, 7):
            ev_r = np.mean([r[mode]["ref"]["evals"][i] for r in S]); ev_p = np.mean([r[mode]["policy"]["evals"][i] for r in S])
            a = np.array([r[mode]["ref"]["trace"][i] / r[mode]["ref0"] for r in S])
            b = np.array([r[mode]["policy"]["trace"][i] / r[mode]["ref0"] for r in S])
            by = {}
            for r, d in zip(S, b - a): by.setdefault(r["site"], []).append(d)
            lo, hi = cboot({k: np.array(v) for k, v in by.items()}, 1500)
            line.append(dict(evals_ref=ev_r, evals_pol=ev_p, ref=a.mean(), pol=b.mean(), diff=(b - a).mean(), ci=[lo, hi], pol_win=float((b > a).mean())))
            if sub == "all" or i in (0, 6):
                print(f"  {sub:12s} evals~{ev_r:5.1f}/{ev_p:5.1f}  greedy start {a.mean():.4f}  policy start {b.mean():.4f}  diff {100*(b-a).mean():+.2f} pp [{100*lo:+.2f},{100*hi:+.2f}]  policy start better {(b>a).mean():.2f}")
        out[f"{mode}_{sub}"] = line
    # how many evaluations the greedy start needs to catch up with the policy start (0 evaluations)
    S = R
    p0 = np.array([r[mode]["policy"]["trace"][0] / r[mode]["ref0"] for r in S])
    cat = []
    for r, p in zip(S, p0):
        tr = np.array(r[mode]["ref"]["trace"]) / r[mode]["ref0"]; ev = r[mode]["ref"]["evals"]
        k = next((ev[i] for i in range(len(tr)) if tr[i] >= p), None); cat.append(k)
    n_never = sum(c is None for c in cat)
    print(f"  greedy start reaches the policy start (0 evals) within 96 evals: {len(cat)-n_never}/{len(cat)}; median evals to catch up {np.median([c for c in cat if c is not None]) if n_never<len(cat) else None}")
    out[f"{mode}_catchup_never"] = n_never
(H / "e4_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
