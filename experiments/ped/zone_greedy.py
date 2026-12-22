# -*- coding: utf-8 -*-
"""Zone greedy: greedy placement whose cheap objective counts only the pedestrian zone P.

Protocol, fixed 2026-12-22 before any run of this script and after the results of ped_eval.py and ped_rules.py
were known (the earlier steps compared the rules only with designs optimized for the whole block):
  Design Z   greedy with the corrected kernel and the common spacing rule (as greedy_spacing.py). The only change is
             that the shade gain is summed over the cells of P (ped_eval.ped_mask) instead of all ground cells.
             Candidate cells, tree sizes and the number of trees are unchanged. No SOLWEIG run guides the design.
  Control G  the same algorithm with the whole-block objective. It must reproduce greedy_spacing_out where given.
  Scoring    both designs once with SOLWEIG under the main settings: cooling of P, cell-hours in P above 55 and
             60 degC, block-mean cooling.
  Main measure   Z minus the best zone tier-1 rule of the condition (seed mean, as ped_rules_analyze.py), in K, and
             the ratio of the two mean coolings; 95 % city-cluster bootstrap (10,000 draws, seed 0).
  Reading    interval of the difference above 0: aiming greedy at the zone beats the rules there, and the paper
             drops the claim that rule choice mattered more than optimization. Interval containing 0: no clear
             difference. Interval below 0: the simulation-free rule beats this greedy too.
  Also reported whatever the outcome: Z against the building-side rule, against G, against the best single design
             scored so far, and the block-mean cooling of Z relative to G.
  Conditions: the 332 held-out conditions. Designs with fewer than ten trees are counted and excluded.

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python zone_greedy.py --part k --parts N
Writes zone_greedy_out/<site>__<tree>.json.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402

OUT = HERE / "zone_greedy_out"
N_TREES = 10


def greedy_over(p, zone=None):
    """TreePlanter greedy (tp_baselines.greedy) with full recomputation at each step and the argmax restricted to
    the free candidate cells. zone: full-grid mask of the cells that count (None = all, as the original)."""
    G = p.G
    if zone is not None:
        G = G * zone[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
    free = p.cand_greedy.astype(bool).copy()
    S, T = p.S.copy(), p.Tts.copy()
    t1 = p.tmrt_1d[:, None, None]
    yy, xx = np.mgrid[0:p.rows, 0:p.cols]
    ys, xs, gains = [], [], []
    for _ in range(N_TREES):
        if not free.any():
            break
        sun, shade = p.shade_sums(G * S * T, G * S * t1)
        d = np.where(free, np.around(sun, 1) - np.around(shade, 1), -np.inf)
        y, x = (int(v) for v in np.unravel_index(int(np.argmax(d)), d.shape))
        ys.append(y); xs.append(x); gains.append(float(d[y, x]))
        ks_y, ks_x, rs_y, rs_x = p.tree_slice(y, x)
        keep = 1 - p.K[:, ks_y, ks_x]
        S[:, rs_y, rs_x] *= keep
        T[:, rs_y, rs_x] *= keep
        free &= np.hypot(yy - y, xx - x) >= p.dia
    return [tuple(int(v) for v in q) for q in p.to_full(np.array(ys), np.array(xs))], gains


def job(c):
    assert os.environ.get("MS_TREE_GROUND") == "0", "set MS_TREE_GROUND=0 (corrected kernel)"
    t0 = time.time()
    s, t = c["site"], c["tree"]
    p = E.L.load_problem(s, t)
    P = E.ped_mask(p)
    prev = json.loads((E.OUT / f"{s}__{t}.json").read_text())
    base = E.fields_steps(p, None, {})
    out = {"site": s, "tree": t, "n_P": int(P.sum())}
    out["base_matches_ped_eval"] = all(int((base["tmrt_steps"][:, P] > th).sum()) == prev["V0"]["base"][f"exceed_{int(th)}"]
                                       for th in E.THRESH)
    for name, zone in (("Z", P), ("G", None)):
        pos, gains = greedy_over(p, zone)
        m = E.metrics(p, P, base, E.fields_steps(p, pos, {}))
        cm = p.candidate_mask
        m.update(pos=[list(q) for q in pos], n=len(pos), min_gain=min(gains), spacing_ok=bool(p.spacing_ok(pos)),
                 cand_ok=bool(all(cm[r, q] for r, q in pos)), trunks_in_P=int(sum(P[r, q] for r, q in pos)))
        out[name] = m
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only", nargs=2)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cs = E.e12.configs()
    assert len(cs) == 332, len(cs)
    if a.only:
        cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    for k, c in enumerate(cs):
        if not a.only and k % a.parts != a.part:
            continue
        f = OUT / f"{c['site']}__{c['tree']}.json"
        if f.exists():
            continue
        try:
            r = job(c)
        except Exception:
            r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
        f.write_text(json.dumps(r))
        print(c["site"], c["tree"], r.get("sec", "ERR"), flush=True)
