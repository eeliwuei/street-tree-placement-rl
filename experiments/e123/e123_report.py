# -*- coding: utf-8 -*-
"""Summary of E1/E2/E3. Usage: python e123_report.py > e12_final_report.txt   (prints and writes e123_report.json)"""
import json
import re
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
city = lambda s: re.sub(r"^g3_", "", re.sub(r"_t\d+_\d+$", "", s))
FULL = {"athens", "baghdad", "buenosaires", "istanbul", "kinshasa", "lima", "manila", "montreal", "nairobi"}
rng = np.random.default_rng(0)


def boot(x, n=4000):
    x = np.asarray(x, float)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def e1e2():
    rows = {}
    f = H / "e12_results.jsonl"
    if not f.exists():
        return None
    for line in open(f, encoding="utf-8"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if "error" not in d:
            rows[(d["site"], d["tree"])] = d
    rows = list(rows.values())
    if not rows:
        return None
    out = {"n_configs": len(rows), "E1": {}, "E2": {}}
    vns = ["V0", "T01", "T05", "T15", "ISO", "LC", "GS", "TRK50"]
    print(f"\n=== E1 robustness ({len(rows)} held-out conditions): policy / greedy ===")
    v0chk = [abs(d["var"]["V0"]["greedy"]["cool_A"] - d["greedy_A_ref"]) / d["greedy_A_ref"] for d in rows
             if "error" not in d["var"].get("V0", {"error": 1})]
    print(f"V0 reproduces the greedy denominator: max relative deviation {max(v0chk):.2e}")
    for vn in vns:
        res = {}
        for sub, keep in (("all", lambda d: True), ("small", lambda d: d["tree"] == "small"),
                          ("large", lambda d: d["tree"] == "large"), ("full_heldout_city", lambda d: city(d["site"]) in FULL)):
            ok = [d for d in rows if keep(d) and vn in d["var"] and "error" not in d["var"][vn]]
            if not ok:
                continue
            g = np.array([d["var"][vn]["greedy"]["cool_A"] for d in ok])
            p = np.array([d["var"][vn]["policy"]["cool_A"] for d in ok])
            r = p / g
            m, lo, hi = boot(r)
            res[sub] = dict(n=len(ok), mean_ratio=m, ci=[lo, hi], ratio_of_means=float(p.sum() / g.sum()),
                            win=float((p > g).mean()), greedy_mean_K=float(g.mean()), policy_mean_K=float(p.mean()))
        nerr = sum(1 for d in rows if "error" in d["var"].get(vn, {"error": 1}))
        out["E1"][vn] = dict(res, n_error=nerr)
        a = res.get("all")
        if a:
            print(f"{vn:6s} mean ratio {a['mean_ratio']:.4f} [{a['ci'][0]:.4f},{a['ci'][1]:.4f}]  ratio of means {a['ratio_of_means']:.4f}  "
                  f"win {a['win']:.2f}  greedy {a['greedy_mean_K']:.3f} K  small {res['small']['mean_ratio']:.4f}  "
                  f"large {res['large']['mean_ratio']:.4f}  fully held-out cities {res['full_heldout_city']['mean_ratio']:.4f}  errors {nerr}")
    # per condition: change of the ratio under ISO/GS relative to V0/LC
    for a_, b_ in (("ISO", "V0"), ("GS", "LC"), ("LC", "V0")):
        ok = [d for d in rows if all(v in d["var"] and "error" not in d["var"][v] for v in (a_, b_))]
        ra = np.array([d["var"][a_]["policy"]["cool_A"] / d["var"][a_]["greedy"]["cool_A"] for d in ok])
        rb = np.array([d["var"][b_]["policy"]["cool_A"] / d["var"][b_]["greedy"]["cool_A"] for d in ok])
        m, lo, hi = boot(ra - rb)
        out["E1"][f"delta_{a_}_vs_{b_}"] = dict(n=len(ok), mean=m, ci=[lo, hi])
        print(f"paired difference {a_}-{b_}: {m:+.4f} [{lo:+.4f},{hi:+.4f}] (n={len(ok)})")

    print("\n=== E2 decomposition: contribution of each region to the area-mean cooling (K, mean over conditions) ===")
    regs = ["canopy", "shade", "near", "mid", "far"]
    comps = ["kdown", "kup", "ldown", "lup"]
    for vn in ("V0", "ISO"):
        ok = [d for d in rows if vn in d["var"] and "error" not in d["var"][vn]]
        tab = {}
        for reg in regs:
            g = np.array([d["var"][vn]["greedy"][reg]["tmrt"] for d in ok])
            p = np.array([d["var"][vn]["policy"][reg]["tmrt"] for d in ok])
            gd = np.array([d["var"][vn]["greedy"]["cool_A"] for d in ok])
            m, lo, hi = boot((p - g) / gd)
            tab[reg] = dict(greedy=float(g.mean()), policy=float(p.mean()), diff_frac_of_greedy=m, ci=[lo, hi],
                            comps={c: dict(greedy=float(np.mean([d["var"][vn]["greedy"][reg].get(c, np.nan) for d in ok])),
                                           policy=float(np.mean([d["var"][vn]["policy"][reg].get(c, np.nan) for d in ok])))
                                   for c in comps})
        out["E2"][vn] = tab
        print(f"-- {vn} (n={len(ok)}) region: greedy K / policy K / (policy-greedy) / greedy total cooling [95% CI]")
        for reg in regs:
            t = tab[reg]
            print(f"   {reg:6s} {t['greedy']:.4f} / {t['policy']:.4f} / {100 * t['diff_frac_of_greedy']:+.2f}% "
                  f"[{100 * t['ci'][0]:+.2f},{100 * t['ci'][1]:+.2f}]  "
                  + " ".join(f"{c} d{t['comps'][c]['policy'] - t['comps'][c]['greedy']:+.3f}" for c in comps))
    return out


def e3():
    fs = sorted((H / "e3_out").glob("*.json"))
    if not fs:
        return None
    rows = []
    for f in fs:
        try:
            rows.append(json.loads(f.read_text(encoding="utf-8")))
        except ValueError:
            pass
    done = [r for r in rows if r.get("done")]
    keys = ["policy", "PG", "HC_ref", "HC_policy", "HC_PG"]
    out = {"n_done": len(done), "n_files": len(rows), "methods": {}}
    print(f"\n=== E3 strong baselines and upper bounds (finished {len(done)}/{len(rows)}, / TreePlanter greedy) ===")
    for k in keys:
        v = [r[k]["A"] / r["greedy_A_ref"] for r in done if k in r]
        if v:
            m, lo, hi = boot(v)
            out["methods"][k] = dict(n=len(v), mean=m, ci=[lo, hi], median=float(np.median(v)))
            print(f"{k:10s} mean {m:.4f} [{lo:.4f},{hi:.4f}] median {np.median(v):.4f}  n={len(v)}")
    best = [max(r[k]["A"] for k in keys if k in r) / r["greedy_A_ref"] for r in done]
    if best:
        m, lo, hi = boot(best)
        out["methods"]["best_found"] = dict(mean=m, ci=[lo, hi])
        print(f"{'best known':10s} mean {m:.4f} [{lo:.4f},{hi:.4f}]")
        gap = [(r["policy"]["A"] / r["greedy_A_ref"] - 1) / (b - 1) if b > 1 else np.nan for r, b in zip(done, best)]
        print(f"share of (best known - greedy) reached by the policy: median {np.nanmedian(gap):.2f}")
    for k in ("HC_ref", "HC_policy", "HC_PG"):
        tr = [np.array(r[k]["trace"]) / r["greedy_A_ref"] for r in done if k in r]
        if tr:
            L = min(len(t) for t in tr)
            pts = {16 * i: float(np.mean([t[i] for t in tr])) for i in (0, 6, 12, 18, L - 1)}
            out["methods"][k]["trace_by_evals"] = pts
            print(f"{k} by number of evaluations: " + "  ".join(f"{e}:{v:.4f}" for e, v in pts.items()))
    for tree in ("small", "large"):
        sub = [r for r in done if r["tree"] == tree]
        if sub:
            print(f"  {tree}: " + "  ".join(f"{k} {np.mean([r[k]['A'] / r['greedy_A_ref'] for r in sub if k in r]):.4f}"
                                            for k in keys))
    return out


if __name__ == "__main__":
    rep = {"E1E2": e1e2(), "E3": e3()}
    (H / "e123_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
