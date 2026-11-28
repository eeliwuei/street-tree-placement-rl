# -*- coding: utf-8 -*-
"""ExIt demonstrations. From the corrected-physics training logs designs.jsonl, pick for every imit condition the
best physics-evaluated design (read-only).
Filters: exactly n trees; pairwise spacing >= crown diameter; every tree on a candidate cell (inside the clip
window). Score R = cool_A / greedy_A (from the npz, original-kernel TreePlanter greedy).
Outputs (one line per condition): demos_r0.jsonl (best design), demos_c1.jsonl (control: the own argmax design of
p16surr at iteration 40, gap=0).
Usage: python build_demos.py [extra hill-climbing result directories ...]"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import data_path  # noqa: E402
P = data_path("policy")
HERE = Path(__file__).resolve().parent
RUNS = ["p10g_grpo_fix2_dil_s42", "p10g_grpo_fix2_dil_s43", "p11_grpo_fix2_dil_s42", "p12d_grpo_fix2_dil_s42",
        "p13ratio_grpo_fix2_dil_s42", "p15ctl_from_p11", "p15surr_from_p11", "p16ctl_from_p11", "p16surr_from_p11"]
INIT_RUN, INIT_IT = "p16surr_from_p11", 40
N = 10
split = json.loads((HERE / "split_v1.json").read_text())
imit = {tuple(k) for k in split["imit"]}
forbid = {tuple(k) for k in split["val"] + split["held_out"]}
info = {}
for k in imit:
    z = np.load(P / "exported_fix2" / f"{k[0]}__{k[1]}.npz")
    info[k] = dict(r0=int(z["clip"][0]), c0=int(z["clip"][2]), cand=z["cand"].astype(bool), dia=float(z["dia"]), gA=float(z["greedy_A"]))
def flat(k, pos):
    I = info[k]; h, w = I["cand"].shape; out = []
    for r, c in pos:
        y, x = r - I["r0"], c - I["c0"]
        if not (0 <= y < h and 0 <= x < w and I["cand"][y, x]):
            return None
        out.append(y * w + x)
    q = np.array(pos, float)
    d = np.hypot(q[:, None, 0] - q[None, :, 0], q[:, None, 1] - q[None, :, 1]) + np.eye(len(q)) * 1e9
    if len(set(out)) != N or d.min() < I["dia"] - 1e-9:
        return None
    return out
best, init, nrow, nbad, n_forbid = {}, {}, {}, 0, 0
srcs = [(P / "runs" / r / "designs.jsonl", r) for r in RUNS] + [(Path(d), Path(d).name) for d in sys.argv[1:]]
for f, rn in srcs:
    files = [f] if f.suffix == ".jsonl" else sorted(f.glob("*.jsonl"))
    for ff in files:
        for line in ff.open():
            d = json.loads(line); k = (d["site"], d["tree"])
            if k in forbid:
                n_forbid += 1; continue
            if k not in imit or len(d["pos"]) != N:
                continue
            fl = flat(k, d["pos"])
            if fl is None:
                nbad += 1; continue
            R = d["cool_A"] / info[k]["gA"]
            nrow[k] = nrow.get(k, 0) + 1
            if rn == INIT_RUN and d.get("tag") == "eval" and d.get("it") == INIT_IT:
                init[k] = (fl, R, d["pos"])
            if k not in best or R > best[k][1] + 1e-12:
                best[k] = (fl, R, d["pos"], rn, d.get("tag"), d.get("it"))
miss = sorted(imit - set(best)); miss_init = sorted(imit - set(init))
print(f"imit {len(imit)}  with best design {len(best)}  with init argmax {len(init)}  bad rows {nbad}  skipped val/held-out rows {n_forbid}")
assert not miss, miss[:5]
w0 = open(HERE / "demos_r0.jsonl", "w"); w1 = open(HERE / "demos_c1.jsonl", "w")
gaps = []
for k in sorted(imit):
    fl, R, pos, rn, tag, it_ = best[k]
    Rpi = init[k][1] if k in init else float("nan")
    gaps.append(R - Rpi)
    w0.write(json.dumps({"site": k[0], "tree": k[1], "flat": fl, "pos": pos, "R": R, "R_pi": Rpi, "gap": R - Rpi,
                         "src_run": rn, "src_tag": tag, "src_it": it_, "n_evals_cfg": nrow[k]}) + "\n")
    if k in init:
        w1.write(json.dumps({"site": k[0], "tree": k[1], "flat": init[k][0], "pos": init[k][2], "R": init[k][1], "R_pi": init[k][1],
                             "gap": 0.0, "src_run": INIT_RUN, "src_tag": "eval", "src_it": INIT_IT}) + "\n")
w0.close(); w1.close()
g = np.array(gaps); g = g[np.isfinite(g)]
Rb = np.array([best[k][1] for k in imit])
print(f"demo mean R {Rb.mean():.4f}  init argmax mean {np.mean([v[1] for v in init.values()]):.4f}  gap mean {100*g.mean():+.2f} median {100*np.median(g):+.2f} pp; gap=0 {int((g<=1e-12).sum())}, >2 pp {int((g>0.02).sum())}; missing init {len(miss_init)}")
for n in ("demos_r0.jsonl", "demos_c1.jsonl"):
    print(n, hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16])
