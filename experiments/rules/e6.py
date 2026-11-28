# -*- coding: utf-8 -*-
"""E6 search algorithms at equal budget (evaluation only, no training): genetic algorithm (GA) and iterated local
search (ILS), on the same budget axis as the E4 hill climbing (HC).
Conditions: the 162 conditions of the 9 cities the learned policy never saw (unseen in split_v1.json), V0 physics
(SiteProblem.check), 96 evaluations per method (6 rounds x 16).
Methods (16 new evaluations per round; records the best value after every round, trace, and cumulative evals):
  GA_rand    genetic algorithm, initial population of 16 random feasible designs (uniform random candidate cells,
             respecting spacing). Then each generation: binary tournament selection of parents, crossover = 10
             spacing-respecting positions drawn at random from the union of both parents' trees (filled with random
             candidate cells if short), mutation = each tree moves with probability 0.2 (60 % within radius 8 cells,
             40 % to a global random candidate cell), elitism (the best individual so far is kept, no extra evaluations).
  GA_greedy  as above, but initial population = TreePlanter greedy design + 15 variants (3 random trees moved each).
  ILS_greedy iterated local search from greedy: if the previous round improved, this round makes 16 single-tree moves
             (E4 proposal rule, radius 8 in the first 3 rounds, 3 in the last 3) and accepts the best only if strictly
             better; if the previous round did not improve, this round makes 16 "kicks" (3 random trees moved to global
             random candidate cells) and the current solution becomes the best of them (even if worse); the best value
             is tracked throughout.
  ILS_policy as above, starting from the learned policy design (p16surr, iteration 40).
E4 already has HC on the same footing (from greedy and from policy) and is merged directly for comparison.
Usage: python e6.py <site> <tree> <n_processes>; results in e6_out/<site>__<tree>.json (lock and atomic writes as in e4)."""
import json, os, socket, sys, time, zlib, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e123"))
import e123_lib as L  # noqa: E402
from e4 import load_designs, _init, _eval  # noqa: E402  (_init/_eval take the V0 branch)
ROUNDS, B = 6, 16
METHODS = os.environ.get("E6_METHODS", "GA_rand,GA_greedy,ILS_greedy,ILS_policy").split(",")


class Moves:
    def __init__(self, p, rng):
        self.p, self.rng = p, rng
        self.cm = p.candidate_mask
        self.cand = np.argwhere(self.cm)

    def ok(self, d):
        return self.p.spacing_ok([tuple(q) for q in d]) and all(self.cm[y, x] for y, x in d)

    def move_one(self, cur, i, local_r):
        for _ in range(200):
            if self.rng.random() < 0.6:
                y = cur[i][0] + int(self.rng.integers(-local_r, local_r + 1)); x = cur[i][1] + int(self.rng.integers(-local_r, local_r + 1))
            else:
                y, x = (int(v) for v in self.cand[int(self.rng.integers(len(self.cand)))])
            if not (0 <= y < self.cm.shape[0] and 0 <= x < self.cm.shape[1]) or not self.cm[y, x] or [y, x] == list(cur[i]):
                continue
            new = [list(q) for q in cur]; new[i] = [y, x]
            if self.p.spacing_ok([tuple(q) for q in new]):
                return new
        return None

    def single(self, cur, local_r):
        return self.move_one(cur, int(self.rng.integers(len(cur))), local_r)

    def kick(self, cur, k=3):
        for _ in range(200):
            new = [list(q) for q in cur]
            for i in self.rng.choice(len(cur), k, replace=False):
                y, x = (int(v) for v in self.cand[int(self.rng.integers(len(self.cand)))]); new[i] = [y, x]
            if self.ok(new):
                return new
        return None

    def random_design(self, n=10):
        for _ in range(200):
            out = []
            for _ in range(2000):
                y, x = (int(v) for v in self.cand[int(self.rng.integers(len(self.cand)))])
                if all((y - a) ** 2 + (x - b) ** 2 >= self.p.dia ** 2 for a, b in out):
                    out.append([y, x])
                    if len(out) == n:
                        return out
        return None

    def crossover(self, a, b, n=10):
        pool = [list(q) for q in a] + [list(q) for q in b]
        order = self.rng.permutation(len(pool)); out = []
        for j in order:
            y, x = pool[j]
            if [y, x] not in out and all((y - c) ** 2 + (x - d) ** 2 >= self.p.dia ** 2 for c, d in out):
                out.append([y, x])
            if len(out) == n:
                return out
        while len(out) < n:
            y, x = (int(v) for v in self.cand[int(self.rng.integers(len(self.cand)))])
            if all((y - c) ** 2 + (x - d) ** 2 >= self.p.dia ** 2 for c, d in out):
                out.append([y, x])
        return out

    def mutate(self, d, pm=0.2, local_r=8):
        cur = [list(q) for q in d]
        for i in range(len(cur)):
            if self.rng.random() < pm:
                new = self.move_one(cur, i, local_r)
                if new is not None:
                    cur = new
        return cur


def run_ga(p, pool, init, rng, R):
    mv = Moves(p, rng)
    popd = [d for d in init if d is not None]
    vals = pool.map(_eval, popd, chunksize=1); R["n_evals"] += len(popd)
    best_i = int(np.argmax(vals)); best, bv = popd[best_i], vals[best_i]
    tr, ev = [bv], [len(popd)]
    seen = {json.dumps(sorted(map(tuple, d))) for d in popd}
    for g in range(ROUNDS - 1):
        kids = []
        tries = 0
        while len(kids) < B and tries < 2000:
            tries += 1
            def tour():
                i, j = rng.integers(len(popd), size=2)
                return popd[i] if vals[i] >= vals[j] else popd[j]
            c = mv.mutate(mv.crossover(tour(), tour()), local_r=8 if g < (ROUNDS - 1) // 2 else 3)
            k = json.dumps(sorted(map(tuple, c)))
            if mv.ok(c) and k not in seen:
                seen.add(k); kids.append(c)
        kv = pool.map(_eval, kids, chunksize=1); R["n_evals"] += len(kids)
        allp = popd + kids; allv = list(vals) + list(kv)
        order = np.argsort(allv)[::-1][:B]                      # (mu+lambda) truncation selection, elitism automatic
        popd = [allp[i] for i in order]; vals = [allv[i] for i in order]
        if vals[0] > bv:
            best, bv = popd[0], vals[0]
        tr.append(bv); ev.append(ev[-1] + len(kids))
    return tr, ev, best


def run_ils(p, pool, start, a0, rng, R):
    mv = Moves(p, rng)
    cur, cv = [list(q) for q in start], a0
    best, bv = cur, cv
    tr, ev = [bv], [0]
    improved = True
    for rd in range(ROUNDS):
        lr = 8 if rd < ROUNDS // 2 else 3
        props = [q for q in ((mv.single(cur, lr) if improved else mv.kick(cur)) for _ in range(B)) if q is not None]
        if props:
            vals = pool.map(_eval, props, chunksize=1); R["n_evals"] += len(props)
            j = int(np.argmax(vals))
            if improved:
                if vals[j] > cv:
                    cur, cv = props[j], vals[j]
                else:
                    improved = False
            else:
                cur, cv = props[j], vals[j]; improved = True
            if vals[j] > bv:
                best, bv = props[j], vals[j]
        tr.append(bv); ev.append(ev[-1] + len(props))
    return tr, ev, best


def main(site, tree, nproc):
    outd = Path(__file__).resolve().parent / "e6_out"; outd.mkdir(exist_ok=True)
    fout, lock = outd / f"{site}__{tree}.json", outd / f"{site}__{tree}.lock"
    old = json.loads(fout.read_text()) if fout.exists() else {}
    if old.get("done"):
        print("skip done", site, tree); return
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode()); os.close(fd)
    except FileExistsError:
        print("skip locked", site, tree); return
    R = {"site": site, "tree": tree, "host": socket.gethostname(), "rounds": ROUNDS, "B": B, "n_evals": 0}
    for m in METHODS:
        if m in old: R[m] = old[m]
    t0 = time.time()
    def save():
        R["minutes"] = (time.time() - t0) / 60
        tmp = fout.with_suffix(f".{socket.gethostname()}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(R)); tmp.replace(fout)
    try:
        p = L.load_problem(site, tree)
        ref, pol, gref = load_designs(site, tree)
        with mp.get_context("spawn").Pool(nproc, initializer=_init, initargs=(site, tree, "V0", None)) as pool:
            a_ref, a_pol = pool.map(_eval, [ref, pol], chunksize=1)
            R["ref0"], R["policy0"], R["ref0_dev"] = a_ref, a_pol, abs(a_ref - gref) / gref
            for m in METHODS:
                if m in R: continue
                rng = np.random.default_rng(zlib.crc32(f"e6|{m}|{site}|{tree}".encode()))
                mv = Moves(p, rng)
                if m == "GA_rand":
                    tr, ev, best = run_ga(p, pool, [mv.random_design() for _ in range(B)], rng, R)
                elif m == "GA_greedy":
                    tr, ev, best = run_ga(p, pool, [ref] + [mv.kick(ref) for _ in range(B - 1)], rng, R)
                elif m == "ILS_greedy":
                    tr, ev, best = run_ils(p, pool, ref, a_ref, rng, R)
                elif m == "ILS_policy":
                    tr, ev, best = run_ils(p, pool, pol, a_pol, rng, R)
                R[m] = {"trace": tr, "evals": ev, "pos": best}
                save()
        R["done"] = True; save()
    except Exception:
        R["error"] = traceback.format_exc()[-1500:]; save(); raise
    finally:
        lock.unlink(missing_ok=True)
    print("done", site, tree, {m: [round(v / R["ref0"], 4) for v in R[m]["trace"]] for m in METHODS}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    os._exit(0)
