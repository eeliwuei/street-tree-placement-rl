# -*- coding: utf-8 -*-
"""Post-review follow-up: robust offline metrics (median ratio, absolute mK, exact expectation of random); online and
offline both split by start."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from math import comb
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5_report as R
ARMS = R.ARMS; B = 16
def exp_best(g):  # exact expectation of the max when drawing 16 items at random from the pool
    s = np.sort(g); n = len(s)
    w = np.array([comb(i, B - 1) for i in range(n)], float) / comb(n, B)
    return float((w * s).sum())
rows = {st: {a: [] for a in ARMS + ["random_exact"]} for st in ("ref", "policy")}
for f in sorted(Path(R.ROOT / "e5_off/e5_offline_out").glob("*.json")):
    r = json.loads(f.read_text())
    for st, S in r["starts"].items():
        g_all = np.array(S["menu_true"]) - S["a0"]
        import zlib
        ex = []
        for rep, res in enumerate(S["reps"]):
            perm = np.random.default_rng(zlib.crc32(f"off|{r['site']}|{r['tree']}|{st}|{rep}".encode())).permutation(len(g_all))
            ex.append(exp_best(g_all[perm[48:]]))
        rows[st]["random_exact"].append(np.mean(ex) * 1000)
        for a in ARMS:
            rows[st][a].append(np.mean([rep[a]["best_gain"] for rep in S["reps"]]) * 1000)
print("offline best-of-16 absolute true gain (mK, configuration x start, mean of 3 repeats)")
for st in ("ref", "policy", "both"):
    get = (lambda a: np.array(rows["ref"][a] + rows["policy"][a])) if st == "both" else (lambda a: np.array(rows[st][a]))
    base = get("random_exact")
    print(f" start {st}: exact random expectation {base.mean():.3f}")
    for a in ARMS:
        d = get(a) - base
        p = wilcoxon(d).pvalue
        print(f"   {a:12s} {get(a).mean():.3f}  minus random expectation {d.mean():+.3f}  p={p:.3g}  win {(d>0).sum()}/{len(d)}")
C = R.load()
def gain(c, a, st):
    tr = np.array(c["arms"][f"{a}|{st}"]["trace"]) / c["ref0"]; return 100 * (tr[-1] - tr[0])
print("\nonline gain difference after 96 evaluations (percentage points, by start)")
for st in ("ref", "policy"):
    for a, b in (("llm", "rule_hist"), ("llm_think", "rule_hist"), ("llm_think", "llm"), ("llm", "menu_random"), ("llm_think", "menu_random"), ("rule_hist", "menu_random")):
        d = np.array([gain(c, a, st) - gain(c, b, st) for c in C.values()])
        print(f" {st:6s} {a:10s}-{b:12s} {d.mean():+.2f}  p={wilcoxon(d).pvalue:.3g}  win {(d>0).sum()}/30")
