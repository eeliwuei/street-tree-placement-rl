# -*- coding: utf-8 -*-
"""E5 summary. Primary endpoint (fixed in advance): gain after 96 evaluations (trace[-1] - trace[0]) / greedy ref0,
in percentage points; per condition averaged over the two starts, then paired Wilcoxon signed-rank tests across
conditions + condition bootstrap 95 % CI.
Planned contrasts (Holm correction): rule-menu_random, rule_hist-rule, llm-rule_hist, llm_think-rule_hist,
llm_think-llm.
Secondary: E4 random proposals (different proposal space) as reference, per-round curves, fill rate/status,
LLM run time; offline fixed-state evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT as _REPO  # noqa: E402

ROOT = _REPO / "experiments"
ARMS = ["menu_random", "rule", "rule_hist", "llm", "llm_think"]
rng = np.random.default_rng(0)


def load():
    C = {}
    # the online runs were split over two machines with identical file names but different arms:
    # put the second set in e5/e5_out_2; arms are merged per condition
    for d in (ROOT / "e5/e5_out_2", ROOT / "e5/e5_out"):
        for f in d.glob("*.json"):
            r = json.loads(f.read_text())
            c = C.setdefault((r["site"], r["tree"]), {"ref0": r["ref0"], "policy0": r["policy0"], "arms": {}, "code": set()})
            c["arms"].update(r["arms"]); c["code"].add(r["code"])
    for (s, t), c in C.items():
        f = ROOT / "e123/e4_out" / f"{s}__{t}.json"
        if f.exists():
            v = json.loads(f.read_text())["V0"]
            for st in ("ref", "policy"):
                c["arms"][f"E4random|{st}"] = {"trace": v[st]["trace"]}
    return C


def boot(x, n=4000):
    x = np.asarray(x, float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    C = load()
    arms = ARMS + ["E4random"]
    full = {k: c for k, c in C.items() if all(f"{a}|{s}" in c["arms"] for a in arms for s in ("ref", "policy"))}
    print(f"conditions {len(C)}, with all five arms + E4 {len(full)}; code versions {set().union(*[c['code'] for c in C.values()])}")
    if not full:
        return
    G = {a: [] for a in arms}; F = {a: [] for a in arms}; CURVE = {a: [] for a in arms}
    for k, c in sorted(full.items()):
        for a in arms:
            gs, fs, cv = [], [], []
            for st in ("ref", "policy"):
                tr = np.array(c["arms"][f"{a}|{st}"]["trace"]) / c["ref0"]
                gs.append(100 * (tr[-1] - tr[0])); fs.append(tr[-1]); cv.append(100 * (tr - tr[0]))
            G[a].append(np.mean(gs)); F[a].append(fs); CURVE[a].append(np.mean(cv, axis=0))
    out = {"n": len(full), "arms": {}, "contrasts": {}}
    print("\n=== gain after 96 evaluations (percentage points, mean of both starts) and final ratio ===")
    for a in arms:
        m, lo, hi = boot(G[a])
        fr = np.array(F[a])
        cur = np.mean(CURVE[a], axis=0)
        out["arms"][a] = dict(gain=m, ci=[lo, hi], final_ref=float(fr[:, 0].mean()), final_policy=float(fr[:, 1].mean()),
                              curve=cur.tolist())
        print(f"{a:12s} gain {m:+.2f} [{lo:+.2f},{hi:+.2f}]  final: greedy start {fr[:, 0].mean():.4f} policy start {fr[:, 1].mean():.4f}  "
              f"curve " + " ".join(f"{v:+.2f}" for v in cur))
    print("\n=== planned contrasts (paired, n = conditions; Holm correction) ===")
    pairs = [("rule", "menu_random"), ("rule_hist", "rule"), ("llm", "rule_hist"), ("llm_think", "rule_hist"), ("llm_think", "llm")]
    res = []
    for a, b in pairs:
        d = np.array(G[a]) - np.array(G[b])
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        m, lo, hi = boot(d)
        res.append([a, b, m, lo, hi, p, float((d > 0).mean())])
    order = np.argsort([r[5] for r in res]); padj = [0.0] * len(res); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, res[k][5] * (len(res) - i))); padj[k] = run
    for r, pa in zip(res, padj):
        out["contrasts"][f"{r[0]}-{r[1]}"] = dict(diff=r[2], ci=[r[3], r[4]], p=r[5], p_holm=pa, win=r[6])
        print(f"{r[0]:10s} - {r[1]:12s} {r[2]:+.2f} [{r[3]:+.2f},{r[4]:+.2f}]  p={r[5]:.3g}  Holm={pa:.3g}  first better {r[6]:.2f}")
    d = np.array(G["menu_random"]) - np.array(G["E4random"]); m, lo, hi = boot(d)
    print(f"menu itself: menu_random - E4random {m:+.2f} [{lo:+.2f},{hi:+.2f}] (different proposal space, reported separately)")
    out["contrasts"]["menu_random-E4random"] = dict(diff=m, ci=[lo, hi])
    print("\n=== LLM arm runs ===")
    for a in ("llm", "llm_think"):
        rs = [r for c in full.values() for st in ("ref", "policy") for r in c["arms"][f"{a}|{st}"]["rounds"] if "status" in r]
        st = {}
        for r in rs:
            st[r["status"]] = st.get(r["status"], 0) + 1
        fill = np.mean([r["fill"] for r in rs]); bf = np.mean([r["best_filled"] for r in rs])
        sec = np.array([r["llm_sec"] for r in rs]); tok = np.array([r["llm_tokens"] or 0 for r in rs])
        out["arms"][a].update(status=st, fill=float(fill), best_filled=float(bf), sec_median=float(np.median(sec)), tok_median=float(np.median(tok)))
        print(f"{a:10s} rounds {len(rs)} status {st} mean fill {fill:.2f}/16 best from fill {bf:.3f}  median time per call {np.median(sec):.0f}s  median output tokens {np.median(tok):.0f}")
    # offline
    off = sorted((ROOT / "e5_off/e5_offline_out").glob("*.json"))
    if off:
        print("\n=== offline fixed state (48 items revealed, 16 picked from the rest; metrics averaged over condition x start) ===")
        per = {a: {"best": [], "mean": [], "rec": []} for a in ARMS}
        for f in off:
            r = json.loads(f.read_text())
            for st, S in r["starts"].items():
                for a in ARMS:
                    xs = [rep[a] for rep in S.get("reps", []) if a in rep]
                    if not xs:
                        continue
                    per[a]["best"].append(np.mean([x["best_gain"] / max(x["pool_best"], 1e-9) for x in xs]))
                    per[a]["mean"].append(np.mean([x["mean_gain"] for x in xs]) * 1000)
                    per[a]["rec"].append(np.mean([x["recall_topB"] for x in xs]))
        out["offline"] = {}
        for a in ARMS:
            if per[a]["best"]:
                out["offline"][a] = {k: float(np.mean(v)) for k, v in per[a].items()} | {"n": len(per[a]["best"])}
                print(f"{a:12s} n={len(per[a]['best'])}  best-of-16/pool best {np.mean(per[a]['best']):.3f}  mean of picks {np.mean(per[a]['mean']):+.2f} mK  top-16 recall {np.mean(per[a]['rec']):.3f}")
        for a, b in (("llm_think", "rule_hist"), ("llm_think", "llm"), ("rule_hist", "rule")):
            if per[a]["best"] and len(per[a]["best"]) == len(per[b]["best"]):
                d = np.array(per[a]["best"]) - np.array(per[b]["best"])
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                print(f"  offline {a} - {b}: {d.mean():+.3f}  p={p:.3g}  first better {(d > 0).mean():.2f}")
    (ROOT / "e5/e5_report.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
