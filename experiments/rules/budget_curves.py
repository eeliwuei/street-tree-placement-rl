# Curves for fig_budget panel a: E4 hill climbing (greedy/policy start), V0 and ISO, 332 held-out, block bootstrap 95 %.
import json, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT  # noqa: E402
E4 = ROOT / "experiments/e123/e4_out"
BUD = [0, 16, 32, 48, 64, 80, 96]
out = {}
for sky in ("V0", "ISO"):
    R = []
    for f in sorted(glob.glob(str(E4 / "*.json"))):
        e = json.load(open(f))
        if sky not in e: continue
        v = e[sky]; g = v["ref0"]
        def cur(d): return [max(t for t, x in zip(d["trace"], d["evals"]) if x <= b) / g for b in BUD]
        R.append({"site": e["site"], "ref": cur(v["ref"]), "pol": cur(v["policy"])})
    S = np.array(sorted({r["site"] for r in R})); rng = np.random.default_rng(0)
    idx = {s: [i for i, r in enumerate(R) if r["site"] == s] for s in S}
    BS = [np.concatenate([idx[s] for s in rng.choice(S, len(S))]) for _ in range(4000)]
    o = {"n": len(R)}
    for k in ("ref", "pol"):
        A = np.array([r[k] for r in R]); m = A.mean(0); bs = np.array([A[b].mean(0) for b in BS])
        o[k] = {"mean": m.tolist(), "lo": np.percentile(bs, 2.5, 0).tolist(), "hi": np.percentile(bs, 97.5, 0).tolist()}
    out[sky] = o
json.dump(out, open(Path(__file__).resolve().parent / "budget_curves.json", "w"))
print({s: (out[s]["n"], round(out[s]["ref"]["mean"][-1], 4), round(out[s]["pol"]["mean"][-1], 4), round(out[s]["pol"]["mean"][0], 4)) for s in out})
