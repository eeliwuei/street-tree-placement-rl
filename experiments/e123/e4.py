# -*- coding: utf-8 -*-
"""E4 search comparison at equal evaluation budget (evaluation only, no training).
Question: for the same number k of full SOLWEIG evaluations, does hill climbing from the policy design always
beat hill climbing from the TreePlanter greedy design?
Conditions: 332 held-out conditions (same as e12).
For every condition and physics setting (V0 = training setting, p.check; ISO = isotropic sky, e123_lib.fields):
  starts ref (the greedy used as ratio denominator) and policy (p16surr, iteration 40), each followed by ROUNDS
  rounds of batched hill climbing with B=16 proposals per round. Proposal rule as in e3.py (60 % local, 40 %
  global; spacing_ok; accept only if strictly better), but the radius switch 8 -> 3 happens at half of this
  experiment's rounds (round 12 in e3), so e4 curves cannot be compared point by point with truncated e3 curves.
  Both starts use the same seed, but the trajectories diverge quickly, so this is not treated as paired variance
  reduction; only statistics across conditions are reported.
  Records the best-so-far value after every round, trace (length ROUNDS+1, entry 0 = start), and the cumulative
  number of evaluations, evals (less than 16*i when fewer than B proposals were found).
Claiming: e4_out/<site>__<tree>.lock is created exclusively with O_EXCL; on error the error is written and the
lock removed; finished settings are kept when resuming.
Usage: python e4.py <site> <tree> <n_processes>   results in e4_out/<site>__<tree>.json (atomic writes; several
workers skip each other by file).
Environment: SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0; E4_ROUNDS (default 6), E4_B (default 16),
E4_MODES (default V0,ISO)."""
import json
import os
import socket
import sys
import time
import zlib
import multiprocessing as mp
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e123_lib as L  # noqa: E402

POL = L.ROOT / "policy"              # site registry (in the repository)
POLD = L.data_path("policy")         # exported conditions and training runs (data)
ROUNDS = int(os.environ.get("E4_ROUNDS", 6))
B = int(os.environ.get("E4_B", 16))
MODES = os.environ.get("E4_MODES", "V0,ISO").split(",")
VAR = {"V0": None, "ISO": {"aniso": False}}
_P = None
_MODE = None
_BASE = None


def _init(site, tree, mode, base_tmrt):
    global _P, _MODE, _BASE
    _P = L.load_problem(site, tree)
    _MODE, _BASE = mode, base_tmrt


def _eval_once(pos):
    pos = [tuple(int(v) for v in q) for q in pos]
    if _MODE == "V0":
        return _P.check(pos)["cool_A"]
    des = L.fields(_P, pos, VAR[_MODE])
    return float((_BASE - des["tmrt"])[_P.area_A].mean())


def _eval(pos):
    for k in range(3):            # retry occasional disk-write/GDAL errors (as in e3)
        try:
            return _eval_once(pos)
        except Exception:
            if k == 2:
                raise
            time.sleep(20)


def load_designs(site, tree):
    z = np.load(POLD / f"exported_fix2/{site}__{tree}.npz")
    ref = (z["greedy_tp_pos"] if "greedy_tp_pos" in z.files else z["greedy_pos"]).tolist()
    pol = None
    for line in open(POLD / "runs/p16surr_from_p11/designs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["tag"] == "eval" and d["it"] == 40 and d["site"] == site and d["tree"] == tree:
            pol = d["pos"]
    if pol is None:
        raise RuntimeError(f"no policy design for {site} {tree}")
    return ref, pol, float(z["greedy_A"])


def climb(p, pool, start, a0, seed, R):
    """Same batched hill climbing as e3.py; returns (trace, evals, final design)."""
    rng = np.random.default_rng(seed)
    cm = p.candidate_mask
    cand = np.argwhere(cm)

    def propose(cur, local_r):
        for _ in range(500):
            i = int(rng.integers(len(cur)))
            if rng.random() < 0.6:
                y = cur[i][0] + int(rng.integers(-local_r, local_r + 1))
                x = cur[i][1] + int(rng.integers(-local_r, local_r + 1))
            else:
                y, x = (int(v) for v in cand[int(rng.integers(len(cand)))])
            if not (0 <= y < cm.shape[0] and 0 <= x < cm.shape[1]):
                continue
            if not cm[y, x] or [y, x] == list(cur[i]):
                continue
            new = [list(q) for q in cur]
            new[i] = [y, x]
            if p.spacing_ok(new):
                return new
        return None

    cur, cv = [list(q) for q in start], a0
    tr, ev = [cv], [0]
    for rd in range(ROUNDS):
        lr = 8 if rd < ROUNDS // 2 else 3
        props = [q for q in (propose(cur, lr) for _ in range(B)) if q is not None]
        if props:
            vals = pool.map(_eval, props, chunksize=1)
            R["n_evals"] += len(props)
            j = int(np.argmax(vals))
            if vals[j] > cv:
                cur, cv = props[j], vals[j]
        tr.append(cv)
        ev.append(ev[-1] + len(props))
    return tr, ev, cur


def main(site, tree, nproc):
    import traceback
    outd = Path(__file__).resolve().parent / "e4_out"
    outd.mkdir(exist_ok=True)
    fout = outd / f"{site}__{tree}.json"
    lock = outd / f"{site}__{tree}.lock"
    old = {}
    if fout.exists():
        try:
            old = json.loads(fout.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    if old.get("done"):
        print("skip done", site, tree, flush=True)
        return
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
        os.close(fd)
    except FileExistsError:
        print("skip locked", site, tree, flush=True)
        return
    t0 = time.time()
    R = {"site": site, "tree": tree, "host": socket.gethostname(), "rounds": ROUNDS, "B": B, "n_evals": 0}
    # resume: keep settings already finished in the old file with the same ROUNDS/B
    if old.get("rounds") == ROUNDS and old.get("B") == B:
        for m in MODES:
            if m in old and "policy" in old[m]:
                R[m] = old[m]

    def save():
        R["minutes"] = (time.time() - t0) / 60
        tmpf = fout.with_suffix(f".{socket.gethostname()}.{os.getpid()}.tmp")
        tmpf.write_text(json.dumps(R), encoding="utf-8")
        tmpf.replace(fout)

    try:
        save()
        p = L.load_problem(site, tree)
        ref, pol, gref = load_designs(site, tree)
        R["greedy_A_ref"] = gref
        seed = zlib.crc32(f"e4|{site}|{tree}".encode())
        for mode in MODES:
            if mode in R and "policy" in R[mode]:
                continue
            base = None
            if mode != "V0":
                base = L.fields(p, None, VAR[mode])["tmrt"]
            # spawn: forking after the main process has run SOLWEIG (ISO baseline) deadlocks the workers
            with mp.get_context("spawn").Pool(nproc, initializer=_init, initargs=(site, tree, mode, base)) as pool:
                a_ref, a_pol = pool.map(_eval, [ref, pol], chunksize=1)
                R["n_evals"] += 2
                M = {"ref0": a_ref, "policy0": a_pol}
                if mode == "V0":
                    M["ref0_dev"] = abs(a_ref - gref) / gref
                for name, start, a0 in (("ref", ref, a_ref), ("policy", pol, a_pol)):
                    tr, ev, best = climb(p, pool, start, a0, seed, R)
                    M[name] = {"trace": tr, "evals": ev, "pos": best}
                    R[mode] = M
                    save()
        R["done"] = True
        save()
    except Exception:
        R["error"] = traceback.format_exc()[-1500:]
        save()
        raise
    finally:
        lock.unlink(missing_ok=True)
    s = {m: {k: [round(v / R[m]["ref0"], 4) for v in R[m][k]["trace"][::2]] for k in ("ref", "policy")} for m in MODES}
    print("done", site, tree, json.dumps(s), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    os._exit(0)
