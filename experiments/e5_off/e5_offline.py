# -*- coding: utf-8 -*-
"""E5 offline fixed-state evaluation (paired evidence without path dependence).
For one start (ref / policy) of one condition:
  1. Build the menu on the start design (same as e5_llm.build_menu) and simulate every menu item with SOLWEIG
     -> true ranking.
  2. In each repetition (REPS): reveal the true results of N_REVEAL random items as "history"; the other items
     form the pool. Each selector picks B items from the pool: menu_random, rule (cheap increment), rule_hist
     (ridge regression fitted on the revealed history), llm, llm_think.
  3. Metrics (on the pool only): best-of-B true gain / best gain in the pool (complement of regret), mean true
     gain of the picks, top-B recall.
Within one repetition all selectors face exactly the same revealed set and pool (paired).
Usage: python e5_offline.py <site> <tree> <n_processes>  results in e5_offline_out/<site>__<tree>.json
Environment as for e5_llm.py; E5_REPS (default 3), E5_REVEAL (default 48), E5_OFF_ARMS (default all; e.g. run the
non-LLM arms first and add the LLM arms later on a machine that serves the model)."""
import json
import multiprocessing as mp
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e5"))   # e5_llm.py lives in ../e5
import e5_llm as E  # noqa: E402

REPS = int(os.environ.get("E5_REPS", 3))
N_REVEAL = int(os.environ.get("E5_REVEAL", 48))
ARMS = os.environ.get("E5_OFF_ARMS", "menu_random,rule,rule_hist,llm,llm_think").split(",")
B = E.B


def main(site, tree, nproc):
    here = Path(__file__).resolve().parent
    outd = here / "e5_offline_out"; outd.mkdir(exist_ok=True)
    logd = here / "e5_log"; logd.mkdir(exist_ok=True)
    fout = outd / f"{site}__{tree}.json"
    R = json.loads(fout.read_text()) if fout.exists() else {"site": site, "tree": tree, "B": B, "reveal": N_REVEAL, "starts": {}}
    p = E.L.load_problem(site, tree)
    ref, pol, gref = E.load_designs(site, tree)
    with mp.get_context("spawn").Pool(nproc, initializer=E._init, initargs=(site, tree)) as pool, \
            open(logd / f"offline_{site}__{tree}.jsonl", "a", encoding="utf-8") as log:
        for sname, start in (("ref", ref), ("policy", pol)):
            S = R["starts"].get(sname)
            if S is None or "menu_true" not in S:
                a0 = pool.map(E._eval, [start])[0]
                menu, hots, contrib = E.build_menu(p, [list(q) for q in start], {E.key(start)})
                t0 = time.time()
                vals = pool.map(E._eval, [m["design"] for m in menu], chunksize=1)
                S = {"a0": a0, "menu_true": vals, "menu": [{k: m[k] for k in ("act", "design", "kind", "step", "tree", "contrib", "dcheap")} for m in menu],
                     "hots": [list(map(int, h)) for h in hots], "contrib": contrib, "eval_min": (time.time() - t0) / 60, "reps": []}
                R["starts"][sname] = S
                fout.write_text(json.dumps(R))
            menu, vals, a0 = S["menu"], np.array(S["menu_true"]), S["a0"]
            gains = vals - a0
            for rep in range(REPS):
                if rep >= len(S["reps"]):
                    S["reps"].append({})
                res = S["reps"][rep]
                todo = [a for a in ARMS if a not in res]
                if not todo:
                    continue
                rng = np.random.default_rng(zlib.crc32(f"off|{site}|{tree}|{sname}|{rep}".encode()))
                perm = rng.permutation(len(menu))
                rev, pool_ix = perm[:N_REVEAL], perm[N_REVEAL:]
                history = [{"round": 0, "act": menu[k]["act"], "from": a0, "val": float(vals[k]), "acc": False,
                            "dcheap": menu[k]["dcheap"], "feats": E.feats(menu[k])} for k in rev]
                cand = [menu[k] for k in pool_ix]
                g = gains[pool_ix]
                top = set(np.argsort(-g)[:B].tolist())
                for arm in todo:
                    order = np.random.default_rng(zlib.crc32(f"ord|{site}|{tree}|{sname}|{rep}|{arm}".encode())).permutation(len(cand))
                    shown = [cand[k] for k in order]
                    if arm == "menu_random":
                        pk = list(range(min(B, len(shown)))); st = "n/a"; sec = 0
                    elif arm == "rule":
                        pk = list(np.argsort([-m["dcheap"] for m in shown], kind="stable")[:B]); st = "n/a"; sec = 0
                    elif arm == "rule_hist":
                        pk = E.rule_hist_pick(shown, history); st = "n/a"; sec = 0
                    else:
                        pk, sec, _, st = E.llm_pick(shown, S["hots"], S["contrib"], [list(q) for q in start], a0, a0, history,
                                                    arm == "llm_think", log, float(p.pix), zlib.crc32(f"{arm}|{rep}".encode()) % 1_000_000, 0)
                    pk = [int(k) for k in pk][:B]
                    nf = 0
                    if len(pk) < min(B, len(shown)):
                        rest = [int(k) for k in np.random.default_rng(rep).permutation(len(shown)) if int(k) not in pk]
                        nf = min(B, len(shown)) - len(pk); pk += rest[:nf]
                    orig = [int(order[k]) for k in pk]
                    gp = g[orig]
                    res[arm] = {"best_gain": float(gp.max()), "mean_gain": float(gp.mean()), "pool_best": float(g.max()),
                                "recall_topB": len(set(orig) & top) / B, "fill": nf, "status": st, "sec": sec,
                                "frac_kind_move": float(np.mean([cand[k]["kind"] == "move" for k in orig]))}
                    fout.write_text(json.dumps(R))
                print(site, tree, sname, rep, {a: round(v["best_gain"] / max(v["pool_best"], 1e-9), 3) for a, v in res.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    os._exit(0)
