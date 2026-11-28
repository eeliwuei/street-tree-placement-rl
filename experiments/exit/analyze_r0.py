# -*- coding: utf-8 -*-
"""Pre-registered analysis of ExIt round 0: per-condition differences (percentage points), city-cluster bootstrap
90 % CI; primary endpoint = held-out set without the val cities (312)."""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402
R = data_path("policy/runs"); EX = ROOT / "experiments/exit"
sp = json.loads((EX / "split_v1.json").read_text())
city = lambda s: re.sub(r"_t\d{4}_\d{4}$", "", s)
vc = set(sp["val_cities"])
sets = {"primary: held-out excl. val cities": [k for k in sp["held_out"] if city(k[0]) not in vc], "held-out all": sp["held_out"], "unseen": sp["unseen"],
        "seen": sp["seen"], "imit": sp["imit"], "val": sp["val"]}
def ev(run, which="final_best_eval"):
    d = json.loads((R / run / "done.json").read_text())
    return {k: v[0] for k, v in d[which].items()}
C0 = ev("exit_c0_init")
arms = {"E0-lse(s1,s2)": [ev("exit_r0_lse_s1"), ev("exit_r0_lse_s2")], "E0-max": [ev("exit_r0_max_s1")],
        "C1(best)": [ev("exit_c1_self_s1"), ev("exit_c1_self_s2")],
        "C1(last,diag)": [ev("exit_c1_self_s1", "final_last_eval"), ev("exit_c1_self_s2", "final_last_eval")],
        "E0-lse(last,diag)": [ev("exit_r0_lse_s1", "final_last_eval") if "final_last_eval" in json.loads((R/"exit_r0_lse_s1/done.json").read_text()) else ev("exit_r0_lse_s1"), ev("exit_r0_lse_s2", "final_last_eval")],
        "E0-lse lr2e-5": [ev("exit_r0_lse_lr2e5_s1")], "C1 lr2e-5(last,diag)": [ev("exit_c1_self_lr2e5_s1", "final_last_eval")]}
rng = np.random.default_rng(0)
def boot(keys, a, b):
    d = np.array([100 * (np.mean([x[f"{s}_{t}"] for x in a]) - np.mean([x[f"{s}_{t}"] for x in b])) for s, t in keys])
    cs = np.array([city(s) for s, _ in keys]); U = np.unique(cs); idx = [np.where(cs == u)[0] for u in U]
    bs = [np.concatenate([idx[i] for i in rng.integers(0, len(U), len(U))]) for _ in range(10000)]
    m = np.array([d[b_].mean() for b_ in bs])
    return d.mean(), np.percentile(m, 5), np.percentile(m, 95), (d > 0).mean(), (d < 0).mean()
for nm, ks in sets.items():
    print(f"\n== {nm} (n={len(ks)}) C0 mean {np.mean([C0[f'{s}_{t}'] for s, t in ks]):.4f}")
    for an, a in arms.items():
        m, lo, hi, w, l = boot(ks, a, [C0])
        print(f"  {an:22s} - C0  {m:+.3f} pp [{lo:+.3f},{hi:+.3f}]  better {w:.2f} worse {l:.2f}")
    m, lo, hi, w, l = boot(ks, arms["E0-lse(s1,s2)"], arms["C1(last,diag)"])
    print(f"  E0-lse - C1(last)       {m:+.3f} pp [{lo:+.3f},{hi:+.3f}]")
# fit: demonstration R vs argmax after imitation on imit
dm = {(d["site"], d["tree"]): d for d in map(json.loads, open(EX / "demos_r0.jsonl"))}
g = np.array([dm[tuple(k)]["gap"] for k in sp["imit"]]) * 100
got = np.array([100 * (np.mean([x[f"{s}_{t}"] for x in arms["E0-lse(s1,s2)"]]) - C0[f"{s}_{t}"]) for s, t in sp["imit"]])
print(f"\nimit: demo gap mean {g.mean():.2f} pp, recovered after imitation {got.mean():.2f} pp ({got.mean()/g.mean():.0%}); corr(gap, recovered) {np.corrcoef(g, got)[0,1]:.2f}")
