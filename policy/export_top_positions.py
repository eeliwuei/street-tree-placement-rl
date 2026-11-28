# -*- coding: utf-8 -*-
"""Positions the formula rates best, for multisite/gen_out_labels.py.
For each condition: take the top 5 % of candidate cells by the formula's single-tree score (f0 + spill) and draw
several sets of mutually distant positions from them (filled from the top 20 % if needed). These are the places
the policy actually picks, so labels are measured there. Output: <out>/<site>__<tree>.json (full-raster coordinates).
Usage: python export_top_positions.py --exported exported_fix2 --out ../multisite/logs_fix2/outlab_top
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_policy as tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exported", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--designs", type=int, default=4)
    ap.add_argument("--per-design", type=int, default=8)
    ap.add_argument("--sep", type=float, default=35.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    tp.Site.USE_SPILL2 = True
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    files = sorted(a.exported.glob("*__*.npz"))
    for i, f in enumerate(files):
        s = tp.Site(f, dev)
        z = torch.zeros(1, s.nt, s.h, s.w, device=dev)
        J = (s.marginal(z)[0] + s.marginal_spill(z)[0]).cpu().numpy()
        cand = np.argwhere(s.cand.cpu().numpy())
        v = J[cand[:, 0], cand[:, 1]]
        order = np.argsort(-v)
        top5, top20 = order[: max(8, len(order) // 20)], order[: max(8, len(order) // 5)]
        designs = []
        for _ in range(a.designs):
            pos = []
            for pool in (top5, top20):
                for k in rng.permutation(pool):
                    c = cand[k]
                    if len(pos) < a.per_design and all((c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 >= a.sep ** 2 for q in pos):
                        pos.append((int(c[0]), int(c[1])))
            designs.append([[y + s.r0, x + s.c0] for y, x in pos])
        (a.out / f"{s.site}__{s.tree}.json").write_text(json.dumps(designs), encoding="utf-8")
        del s
        if i % 100 == 0:
            print(i, len(files), [len(d) for d in designs], flush=True)


if __name__ == "__main__":
    main()
