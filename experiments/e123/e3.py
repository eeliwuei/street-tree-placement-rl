# -*- coding: utf-8 -*-
"""E3 strong baselines and upper bounds (training physics setting, cool_A of p.check). For one condition:
  ref     original TreePlanter greedy (ratio denominator, greedy_tp_pos)
  policy  deterministic design of p16surr at iteration 40
  PG      physics greedy: place trees one at a time; at each step take the M candidates with the highest
          cheap-objective marginal gain (non-maximum suppression radius 2 cells) and pick the one with the
          largest full-SOLWEIG cooling (trees already placed + candidate); M=24, 240 evaluations in total
  HC_*    batched hill climbing: each round proposes B=16 random "move one tree" designs (60 % local:
          radius 8 cells in the first half, 3 cells in the second half; 40 % global: any candidate cell)
          that respect the candidate cells and the minimum spacing (crown diameter); they are evaluated in
          parallel and the best is accepted if it beats the current design; 400 evaluations per start.
          Starts: ref, policy, PG.
Usage: python e3.py <site> <tree> <n_processes>   writes e3_out/<site>__<tree>.json (overwritten at every step)."""
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e123_lib as L  # noqa: E402

POL = L.ROOT / "policy"              # site registry (in the repository)
POLD = L.data_path("policy")         # exported conditions and training runs (data)
M, B, HC_BUDGET = (int(os.environ.get(k, v)) for k, v in (("E3_M", 24), ("E3_B", 16), ("E3_HC", 400)))
_P = None


def _init(site, tree):
    global _P
    _P = L.load_problem(site, tree)


def _eval(pos):
    # retry occasional disk-write/GDAL errors up to 3 times (a full root partition once crashed a whole batch)
    for k in range(3):
        try:
            return _P.check([tuple(int(v) for v in q) for q in pos])["cool_A"]
        except Exception:
            if k == 2:
                raise
            time.sleep(20)


def cheap_pool(p, placed, m):
    S, T = p.S.copy(), p.Tts.copy()
    free = p.cand_greedy.astype(float)
    for y, x in placed:
        ty, tx = y - p.clip_rows[0], x - p.clip_cols[0]
        ks_y, ks_x, rs_y, rs_x = p.tree_slice(ty, tx)
        keep = 1 - p.K[:, ks_y, ks_x]
        S[:, rs_y, rs_x] *= keep
        T[:, rs_y, rs_x] *= keep
        free = free * p.greedy_free_mask(ty, tx)
    t1 = p.tmrt_1d[:, None, None]
    sun, shade = p.shade_sums(p.G * S * T, p.G * S * t1)
    d = (sun - shade).astype(np.float64)
    d[(free != 1) | ~p.cand] = -np.inf
    # same feasibility as hill climbing: Euclidean distance to placed trees >= crown diameter
    yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    for y, x in placed:
        ty, tx = y - p.clip_rows[0], x - p.clip_cols[0]
        d[np.hypot(yy - ty, xx - tx) < p.dia] = -np.inf
    out = []
    while len(out) < m and np.isfinite(d).any():
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        out.append([int(y) + p.clip_rows[0], int(x) + p.clip_cols[0]])
        d[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = -np.inf
    return out


def main(site, tree, nproc):
    outd = Path(__file__).resolve().parent / "e3_out"
    outd.mkdir(exist_ok=True)
    fout = outd / f"{site}__{tree}.json"
    if fout.exists():
        # already finished or being run by another worker (several machines can share e3_out)
        print("skip existing", site, tree, flush=True)
        return
    import socket
    fout.write_text(json.dumps({"site": site, "tree": tree, "claimed": socket.gethostname()}), encoding="utf-8")
    t0 = time.time()
    p = L.load_problem(site, tree)
    z = np.load(POLD / f"exported_fix2/{site}__{tree}.npz")
    ref = (z["greedy_tp_pos"] if "greedy_tp_pos" in z.files else z["greedy_pos"]).tolist()
    pol = None
    for line in open(POLD / "runs/p16surr_from_p11/designs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["tag"] == "eval" and d["it"] == 40 and d["site"] == site and d["tree"] == tree:
            pol = d["pos"]
    rng = np.random.default_rng(zlib.crc32(f"{site}|{tree}".encode()))
    cm = p.candidate_mask
    cand = np.argwhere(cm)
    R = {"site": site, "tree": tree, "greedy_A_ref": float(z["greedy_A"]), "n_evals": 0}

    def save():
        R["minutes"] = (time.time() - t0) / 60
        tmpf = fout.with_suffix(".tmp")
        tmpf.write_text(json.dumps(R), encoding="utf-8")
        tmpf.replace(fout)

    with Pool(nproc, initializer=_init, initargs=(site, tree)) as pool:
        def ev(designs):
            R["n_evals"] += len(designs)
            return pool.map(_eval, designs, chunksize=1)

        r0, p0 = ev([ref, pol])
        R["ref"] = {"A": r0, "pos": ref}
        R["policy"] = {"A": p0, "pos": pol}
        save()
        # ---- physics greedy ----
        placed, trace = [], []
        for k in range(10):
            pool_c = cheap_pool(p, placed, M)
            if not pool_c:
                R["PG_short"] = len(placed)
                break
            vals = ev([placed + [c] for c in pool_c])
            j = int(np.argmax(vals))
            placed.append(pool_c[j])
            trace.append({"k": k + 1, "A": vals[j], "rank_in_cheap": j, "pool": len(pool_c)})
            R["PG"] = {"A": vals[j], "pos": placed, "trace": trace}
            save()

        # ---- hill climbing ----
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

        starts = [("HC_ref", ref, r0), ("HC_policy", pol, p0)]
        if len(R["PG"]["pos"]) == 10:
            starts.append(("HC_PG", R["PG"]["pos"], R["PG"]["A"]))
        for name, start, a0 in starts:
            cur, cv = [list(q) for q in start], a0
            tr = [cv]
            rounds = HC_BUDGET // B
            for rd in range(rounds):
                lr = 8 if rd < rounds // 2 else 3
                props = [q for q in (propose(cur, lr) for _ in range(B)) if q is not None]
                if not props:
                    break
                vals = ev(props)
                j = int(np.argmax(vals))
                if vals[j] > cv:
                    cur, cv = props[j], vals[j]
                tr.append(cv)
                R[name] = {"A": cv, "pos": cur, "trace": tr}
                save()
    R["done"] = True
    save()
    print("done", site, tree, json.dumps({k: R[k]["A"] / R["greedy_A_ref"] for k in
                                          ("ref", "policy", "PG", "HC_ref", "HC_policy", "HC_PG") if k in R}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    os._exit(0)
