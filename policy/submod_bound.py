# -*- coding: utf-8 -*-
"""Submodular upper bound: on the cheap objective f0 (weighted shade coverage), how much better than greedy can
any 10-tree design be? Reads only the exported site files; no physics, no model.
f0+(S) = sum W+ * max_s K_s is monotone submodular (W+ = W with negative weights set to zero, f0 <= f0+), so for
any design S:
    optimum <= f0+(S) + max_{feasible T, |T|=n} sum_{e in T} [f0+(S+e) - f0+(S)]
Under the spacing constraint a block of side b = ceil(crown diameter / sqrt 2) holds at most one tree, so the sum
on the right is <= the sum of the n largest per-block maximum marginal gains.
The smaller of the bounds from S = greedy design and S = empty set is reported.
Usage: python submod_bound.py --exported exported_fix2 --out runs/submod_bound [--max 5]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train_policy as tp


def top_blocks(M, cand, b, n):
    m = torch.where(cand, M, torch.zeros_like(M)).clamp(min=0)[None, None]
    blk = F.max_pool2d(m, b, b, ceil_mode=True).flatten()
    return float(blk.topk(min(n, blk.numel())).values.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exported", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-trees", type=int, default=10)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.exported.glob("*__*.npz"))
    if a.max:
        files = files[:: max(1, len(files) // a.max)][: a.max]
    rows = []
    for i, f in enumerate(files):
        s = tp.Site(f, dev)
        neg = float((-s.W.clamp(max=0)).sum() / s.W.abs().sum().clamp(min=1e-9))
        Wraw = s.W
        z = torch.zeros(1, s.nt, s.h, s.w, device=dev)
        u = z.clone()
        for Y, X in s.greedy_pos:
            y, x = int(Y) - s.r0, int(X) - s.c0
            u = s.stamp(u, torch.tensor([y * s.w + x], device=dev))
        f0g = float((Wraw[None] * u).sum())
        s.W = Wraw.clamp(min=0)                                    # marginal gains from here on use W+
        f0g_plus = float((s.W[None] * u).sum())
        b = int(math.ceil(math.sqrt(s.dia2) / math.sqrt(2.0)))
        ub_g = f0g_plus + top_blocks(s.marginal(u)[0], s.cand, b, a.n_trees)
        ub_0 = top_blocks(s.marginal(z)[0], s.cand, b, a.n_trees)
        rows.append(dict(site=s.site, tree=s.tree, f0_greedy=f0g, greedy_obj_file=s.greedy_obj, neg_weight_share=neg, block=b,
                         ub_from_greedy=ub_g / f0g, ub_from_empty=ub_0 / f0g, ub=min(ub_g, ub_0) / f0g))
        del s
        if i % 50 == 0:
            print(f"{i}/{len(files)} {rows[-1]}", flush=True)
    (a.out / f"bound_{a.max}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    for tree in ("small", "large"):
        r = [x for x in rows if x["tree"] == tree]
        if not r:
            continue
        ub = np.array([x["ub"] for x in r])
        chk = np.array([abs(x["f0_greedy"] / x["greedy_obj_file"] - 1) for x in r])
        print(f"[{tree}] configs {len(r)}  bound/greedy: mean {ub.mean():.4f}  median {np.median(ub):.4f}  10%-90% {np.quantile(ub, 0.1):.4f}-{np.quantile(ub, 0.9):.4f}  max {ub.max():.4f}"
              f"  | configs with bound <= 1.02: {int((ub <= 1.02).sum())}  <= 1.05: {int((ub <= 1.05).sum())}"
              f"  | negative-weight share (mean) {np.mean([x['neg_weight_share'] for x in r]):.4f}  f0 recompute error (max) {chk.max():.1e}")


if __name__ == "__main__":
    main()
