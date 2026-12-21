# -*- coding: utf-8 -*-
"""Spacing-aligned greedy on the held-out conditions: TreePlanter greedy with the corrected kernel, but after
each placement it removes the candidate cells closer than one crown diameter (Euclidean, the rule the policy,
hill climbing and the practice rules use: SiteProblem.spacing_ok) instead of the original crown footprint plus
one radius of 4-neighbour dilations. Everything else in the greedy is unchanged. Each design is scored once
with SOLWEIG in the corrected physics (same settings as policy/run_p10.sh export).

Run in the solweig environment with the run_p10.sh export settings:
    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 \
    $TREE_RL_PY_SOLWEIG greedy_spacing.py --part 0 --parts 16
    $TREE_RL_PY_SOLWEIG greedy_spacing.py --check jarntorget small     # control: unmodified greedy, compare to greedy_k0_A
Writes greedy_spacing_out/<site>__<tree>.json (skips conditions already done).
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402
sys.path.insert(0, str(ROOT / "multisite"))
sys.path.insert(0, str(ROOT / "globalgen" / "canopy_fix"))
from site_problem import SiteProblem, greedy  # noqa: E402
import noplant_patch  # noqa: E402

E12 = ROOT / "experiments/e123/e12_results.jsonl"
NPZ = data_path("policy", "exported_fix2")
OUT = Path(__file__).resolve().parent / "greedy_spacing_out"
N_TREES = 10


def euclid_free_mask(p):
    yy, xx = np.mgrid[0:p.rows, 0:p.cols]

    def free(y, x):
        return (np.hypot(yy - y, xx - x) >= p.dia).astype(float)
    return free


def build(p, spacing_aligned):
    if spacing_aligned:
        p.greedy_free_mask = euclid_free_mask(p)
    g = greedy(p, N_TREES)
    full = False
    if len(g["ys"]) < N_TREES:
        g = noplant_patch.greedy_full(p, N_TREES)
        full = True
    return p.to_full(g["ys"], g["xs"]), full


def run(site, tree, spacing_aligned=True):
    assert os.environ.get("MS_TREE_GROUND") == "0", "set MS_TREE_GROUND=0 (corrected kernel)"
    t0 = time.time()
    p = SiteProblem(site, tree, (9, 16))
    pos, full = build(p, spacing_aligned)
    chk = p.check(pos)
    z = np.load(NPZ / f"{site}__{tree}.npz")
    return {"site": site, "tree": tree, "spacing_aligned": spacing_aligned, "positions": [list(map(int, q)) for q in pos],
            "n_placed": len(pos), "greedy_full_used": full, "spacing_ok": p.spacing_ok(pos),
            "cool_A": chk["cool_A"], "cool_B": chk["cool_B"], "objective": chk["objective"],
            "greedy_A_npz": float(z["greedy_A"]), "greedy_k0_A_npz": float(z["greedy_k0_A"]),
            "sec": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--check", nargs=2, metavar=("SITE", "TREE"))
    a = ap.parse_args()
    if a.check:
        r = run(*a.check, spacing_aligned=False)
        print(json.dumps({k: r[k] for k in ("site", "tree", "n_placed", "cool_A", "greedy_k0_A_npz", "sec")}))
        sys.exit(0)
    OUT.mkdir(exist_ok=True)
    conds = [(json.loads(l)["site"], json.loads(l)["tree"]) for l in open(E12)]
    for k, (s, t) in enumerate(conds):
        if k % a.parts != a.part:
            continue
        f = OUT / f"{s}__{t}.json"
        if f.exists():
            continue
        try:
            r = run(s, t)
        except Exception as e:  # keep going; failures are listed in the output
            r = {"site": s, "tree": t, "error": repr(e)}
        f.write_text(json.dumps(r))
        print(s, t, r.get("cool_A"), r.get("error", ""), flush=True)
