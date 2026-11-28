# -*- coding: utf-8 -*-
"""Ports of TreePlanter's own optimisers (greedy and hill-climbing) on top of tp_problem.TPProblem.

Ported from UMEP-processing (GPL-3.0): functions/TreePlanter/TreePlanter/GreedyAlgorithm.py,
HillClimberAlgorithm.py (topt), TreePlanterHillClimber.py (treeoptinit), StartingPositions.py
(random_start, genetic_start) and adjustments.py (treenudge). This file is GPL-3.0 as well.

The control flow, the tie rules and the (partly inconsistent) evaluation branches of the original are
kept; the pixel sums are computed with windowed numpy operations instead of full-raster loops, and
`numpy.random.RandomState(seed)` replaces the unseeded global `numpy.random`. The value that is
reported as "objective" is always tp_problem.TPProblem.objective() of the final positions; the value
the algorithm itself believed in is reported as "internal_value". See SPEC.md.

CLI (prints one JSON object):
    python tp_baselines.py --method greedy    --n-trees 5 --tree small --hours 9 16
    python tp_baselines.py --method hillclimb --n-trees 5 --tree small --hours 9 16 --iterations 2000 --seed 0
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
from scipy import ndimage

from tp_problem import TPProblem, TREE_SIZES

DEFAULT_ITERATIONS = 2000          # QGIS advanced parameter "Number of restart iterations"


# ======================================================================================
# Greedy (GreedyAlgorithm.greedyplanter)
# ======================================================================================
def greedy(p: TPProblem, n_trees: int):
    bld_copy = p.cand_greedy.astype(float)                 # eroded buildings raster * selected area
    best_y, best_x = np.zeros(n_trees), np.zeros(n_trees)
    tmrt_copy, shadows_copy = p.Tts.copy(), p.S.copy()
    tmrt_max = 0.0
    sum_tmrt_tsh = np.zeros((p.rows, p.cols))
    sum_tmrt = np.zeros((p.rows, p.cols))
    res_y, res_x = np.where(bld_copy == 1)
    t1 = p.tmrt_1d[:, None, None]
    placed = 0
    for tree in range(n_trees):
        # sum of Tmrt under the tree shadow (sunlit pixels only) for every position in res_y/res_x
        sun_map, shade_map = p.shade_sums(p.G * shadows_copy * tmrt_copy, p.G * shadows_copy * t1)
        sum_tmrt[res_y, res_x] += sun_map[res_y, res_x]
        sum_tmrt_tsh[res_y, res_x] += shade_map[res_y, res_x]
        d_tmrt = np.around(sum_tmrt, 1) - np.around(sum_tmrt_tsh, 1)      # treerasters.tmrt(...)
        temp_y, temp_x = np.where(d_tmrt == np.max(d_tmrt))
        tmrt_max += np.max(d_tmrt)
        ty, tx = int(temp_y[0]), int(temp_x[0])
        best_y[tree], best_x[tree] = ty, tx
        placed += 1
        # add the new tree shade: those pixel-timesteps no longer count
        ks_y, ks_x, rs_y, rs_x = p.tree_slice(ty, tx)
        keep = 1 - p.K[:, ks_y, ks_x]
        shadows_copy[:, rs_y, rs_x] *= keep
        tmrt_copy[:, rs_y, rs_x] *= keep
        # window in which d_tmrt has to be recalculated
        y1 = max(ty - p.buffer_y[0] - p.buffer_y[1], 0)
        y2 = min(ty + p.buffer_y[1] + p.buffer_y[0], p.rows)
        x1 = max(tx - p.buffer_x[0] - p.buffer_x[1], 0)
        x2 = min(tx + p.buffer_x[1] + p.buffer_x[0], p.cols)
        recalc = np.zeros((p.rows, p.cols))
        recalc[y1:y2, x1:x2] = 1
        sum_tmrt[y1:y2, x1:x2] = 0
        sum_tmrt_tsh[y1:y2, x1:x2] = 0
        # remove the canopy footprint + one radius (bd_b 4-neighbour dilations) from the possible positions
        bld_copy = bld_copy * p.greedy_free_mask(ty, tx)
        recalc = recalc * bld_copy
        res_y, res_x = np.where(recalc == 1)
        if (np.max(recalc) == 0) and (tree != n_trees - 1):
            break                                           # "Not enough space for all trees!"
    ys, xs = best_y[:placed].astype(int), best_x[:placed].astype(int)
    return {"ys": ys, "xs": xs, "internal_value": float(tmrt_max), "n_placed": int(placed)}


# ======================================================================================
# Hill climbing (TreePlanterHillClimber.treeoptinit + HillClimberAlgorithm.topt + adjustments.treenudge)
# ======================================================================================
class HillClimber:
    DOMAIN = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])

    def __init__(self, p: TPProblem, seed=0, max_moves_per_iteration=200000):
        self.p = p
        self.rng = np.random.RandomState(seed)
        self.dia = p.dia
        self.pos_id = p.pos[:, 0].astype(int)
        self.pos_x = p.pos[:, 1].astype(int)
        self.pos_y = p.pos[:, 2].astype(int)
        self.pos_m_pad = np.pad(p.pos_m, 1)
        t1 = p.tmrt_1d[:, None, None]
        sunlit = (p.S == 1) * (p.G == 1)
        self.B_sun = sunlit * p.Tts                 # "(shadow == 1) * (buildings == 1)" variant of topt
        self.B_shade = sunlit * t1
        self.max_moves = max_moves_per_iteration
        self.capped_iterations = 0
        self.n_topt = 0
        self.n_nudges = 0

    # -- shadows of a set of trees (tsh_gen_ts) ----------------------------------------
    def tsh_gen_ts(self, ys, xs):
        cnt, foot = self.p.shade_counts(ys, xs)
        compare = 1 if (len(ys) > 1 and np.any(cnt > 1)) else 0
        return cnt > 0, foot > 0, compare

    def valid(self, y, x):
        return 0 <= y < self.p.rows and 0 <= x < self.p.cols and self.p.pos_m[int(y), int(x)] > 0

    # -- one move attempt of tree ti (HillClimberAlgorithm.topt) -------------------------
    def topt(self, y, x, ti, p_tmrt):
        p = self.p
        self.n_topt += 1
        t_y, t_x = int(y[ti]), int(x[ti])
        p_tmrt[0, 3], p_tmrt[0, 4] = t_y, t_x
        t_pos = (self.pos_m_pad[t_y:t_y + 3, t_x:t_x + 3] * self.DOMAIN).flatten()
        t_pos = t_pos[t_pos != 0]
        t_yx = np.stack([self.pos_y[t_pos - 1], self.pos_x[t_pos - 1]], axis=1).astype(int).reshape(-1, 2)

        not_t = (x != t_x) | (y != t_y)
        y_n, x_n = y[not_t], x[not_t]
        ncand = t_yx.shape[0]
        e_bool = np.ones(ncand)
        e_bool_sh = np.zeros(ncand)
        if ncand and len(y_n):
            eucl = np.hypot(t_yx[None, :, 0] - y_n[:, None], t_yx[None, :, 1] - x_n[:, None])
            e_bool[(eucl < self.dia).any(axis=0)] = 0
            e_bool_sh[(eucl < p.euclidean_d).any(axis=0)] = 1
        e_bool = e_bool.astype(bool)
        t_yx = t_yx[e_bool, :]              # NB: e_bool_sh is NOT filtered in the original either
        e_bool_sh = e_bool_sh.astype(bool)

        any_nmt = False
        for i, j in itertools.combinations(range(len(y_n)), 2):
            if np.hypot(y_n[i] - y_n[j], x_n[i] - x_n[j]) < p.euclidean_d:
                any_nmt = True
                break

        nt_yx = t_yx.shape[0]
        tree_tmrt = np.zeros((nt_yx + 1, 5))      # tmrt shade, tmrt sun, diff, y, x
        tree_tmrt[-1, :] = p_tmrt[0]
        compare_mt = np.zeros(nt_yx)
        compare = 0
        nb = None

        def exact(j):
            """Union of the non-moving shadows and the shadow of candidate j, sunlit ground only."""
            ks_y, ks_x, rs_y, rs_x = p.tree_slice(t_yx[j, 0], t_yx[j, 1])
            extra = (p.K[:, ks_y, ks_x] > 0) & ~nb[:, rs_y, rs_x]
            tree_tmrt[j, 0] = base_b_shade + np.sum(extra * self.B_shade[:, rs_y, rs_x])
            tree_tmrt[j, 1] = base_b_sun + np.sum(extra * self.B_sun[:, rs_y, rs_x])
            compare_mt[j] = 1

        if any_nmt or np.any(e_bool_sh):
            nb, nb_large, compare = self.tsh_gen_ts(y_n, x_n)
            base_b_shade = np.sum(nb * self.B_shade)
            base_b_sun = np.sum(nb * self.B_sun)
            if compare == 0:
                # do the candidate footprints touch the footprints of the other trees at all?
                touches = np.zeros(nt_yx, dtype=bool)
                for j in range(nt_yx):
                    ks_y, ks_x, rs_y, rs_x = p.tree_slice(t_yx[j, 0], t_yx[j, 1])
                    touches[j] = np.any(p.K_any[ks_y, ks_x] & nb_large[rs_y, rs_x])
                if touches.any():
                    for j in range(nt_yx):
                        if e_bool_sh[j] and touches[j]:
                            exact(j)
                        tree_tmrt[j, 2] = tree_tmrt[j, 1] - tree_tmrt[j, 0]
            else:
                for j in range(nt_yx):
                    if e_bool_sh[j]:
                        exact(j)
                    tree_tmrt[j, 2] = tree_tmrt[j, 1] - tree_tmrt[j, 0]

        if compare == 1:
            base_shade = np.sum(nb * p.A_shade)       # multiplication by the (fractional) shadow raster
            base_sun = np.sum(nb * p.A_sun)
        for i in range(nt_yx):
            y_t, x_t = t_yx[i, 0], t_yx[i, 1]
            tree_tmrt[i, 3], tree_tmrt[i, 4] = y_t, x_t
            if compare == 1 and compare_mt[i] == 0:
                tree_tmrt[i, 0] += base_shade + p.tmrt_shade[y_t, x_t]
                tree_tmrt[i, 1] += base_sun + p.tmrt_sun[y_t, x_t]
                tree_tmrt[i, 2] = tree_tmrt[i, 1] - tree_tmrt[i, 0]
            elif compare == 0 and compare_mt[i] == 0:
                tree_tmrt[i, 0] += p.tmrt_shade[y_n, x_n].sum() + p.tmrt_shade[y_t, x_t]
                tree_tmrt[i, 1] += p.tmrt_sun[y_n, x_n].sum() + p.tmrt_sun[y_t, x_t]
                tree_tmrt[i, 2] += p.d_tmrt[y_n, x_n].sum() + p.d_tmrt[y_t, x_t]

        nc = 0
        if np.sum(e_bool) > 0:
            t_max = np.where(tree_tmrt[:, 2] == np.max(tree_tmrt[:, 2]))[0]
            if len(t_max) > 1:
                stay = False
                for iy in t_max:
                    t_out = tree_tmrt[[iy], :]
                    if t_out[0, 3] == t_y and t_out[0, 4] == t_x:
                        stay = True
                        nc = 1
                        break
                if not stay:
                    t_out = tree_tmrt[self.rng.choice(t_max, 1), :]
                    y[ti], x[ti] = t_out[0, 3], t_out[0, 4]
            else:
                t_out = tree_tmrt[t_max, :]
                if int(t_out[0, 3]) == t_y and int(t_out[0, 4]) == t_x:
                    nc = 1
                else:
                    y[ti], x[ti] = t_out[0, 3], t_out[0, 4]
        else:
            t_out = tree_tmrt          # no candidate: tree_tmrt is 1 x 5 here
            nc = 1
        return t_out, nc

    # -- moving a group of stuck trees with a common shadow (adjustments.treenudge) ------
    def treenudge(self, y, x, tp_nc, tp_nc_a, i, t1, best_so_far):
        p = self.p
        if np.sum(tp_nc[:, 0]) <= 1:
            return
        nc_r = np.where(tp_nc[:, 0] == 1)[0]
        _, tsh_bool, compare = self.tsh_gen_ts(y[nc_r], x[nc_r])
        if compare != 1:
            return
        label_nc, _ = ndimage.label(tsh_bool)
        nc_label = np.zeros(y.shape[0])
        for iy in range(nc_r.shape[0]):          # original indexes y_out[iy], i.e. the FIRST k trees
            nc_label[iy] = label_nc[int(y[iy]), int(x[iy])]
        nc_i = label_nc[int(y[i]), int(x[i])]
        grp = np.where(nc_label == nc_i)[0]
        nc_sum = np.sum(tp_nc[grp, 0])
        if not (len(grp) > 1 and nc_sum == len(grp)):
            return
        y_dir = np.array([1, -1, 0, 0])
        x_dir = np.array([0, 0, 1, -1])
        ok = np.ones(4, dtype=bool)
        for k in range(4):
            for g in grp:
                if not self.valid(y[g] + y_dir[k], x[g] + x_dir[k]):
                    ok[k] = False
        y_dir, x_dir = y_dir[ok], x_dir[ok]
        if y_dir.shape[0] == 0:
            return
        tmrt_nc = np.zeros(y_dir.shape[0])
        for k in range(y_dir.shape[0]):
            yc, xc = y.copy(), x.copy()
            yc[grp] = y[grp] + y_dir[k]
            xc[grp] = x[grp] + x_dir[k]
            cnt, _ = p.shade_counts(yc, xc)
            u = cnt > 0
            tmrt_nc[k] = np.sum(u * p.A_sun) - np.sum(u * p.A_shade)
        if np.around(np.max(tmrt_nc), 1) > np.around(best_so_far, 1):
            k_max = np.where(tmrt_nc == np.max(tmrt_nc))[0]
            if len(k_max) > 1:
                k_max = self.rng.choice(k_max, 1)
            k = int(k_max[0])
            y[grp] = y[grp] + y_dir[k]
            x[grp] = x[grp] + x_dir[k]
            t1[0, 2] = tmrt_nc[k]
            t1[0, 3], t1[0, 4] = y[i], x[i]
            tp_nc[grp, 0] = 0
            tp_nc_a[grp] = 1
            self.n_nudges += 1

    # -- starting positions (StartingPositions.py) ---------------------------------------
    def random_start(self, trees, tree_pos_all, r_iters):
        tree_pos = self.rng.choice(self.pos_id, trees)
        tp_c, break_loop = 0, 0
        # np.any(np.where(...)): true only if a matching row with index > 0 exists (kept as is)
        while np.any(np.where((tree_pos_all == np.sort(tree_pos)).all(axis=1))[0]):
            tree_pos = self.rng.choice(self.pos_id, trees)
            tp_c += 1
            if tp_c == 100:
                break_loop = r_iters + 1
                break
        return tree_pos, tp_c, break_loop

    def genetic_start(self, tree_pos_x, tree_pos_y, tree_pos_c, trees, tree_pos_all, r_iters, counter):
        rng = self.rng
        tp_c, break_loop = 0, 0
        tree_pos = np.zeros(trees)
        if counter == 0:
            tree_pos, tp_c, break_loop = self.random_start(trees, tree_pos_all, r_iters)
        else:
            distance = 0
            tries = np.zeros(trees)
            while distance < 1:
                exists = np.zeros(trees)
                ti = itertools.cycle(range(trees))
                new_y, new_x = np.zeros(trees), np.zeros(trees)
                tree_pos_c_temp = tree_pos_c.copy()
                while np.sum(exists) < trees:
                    i = next(ti)
                    if (tree_pos_c[i] > 3) or (tries[i] > 50):          # mutation: random y or x
                        if rng.choice([0, 1], 1)[0] == 0:
                            new_x[i] = tree_pos_x[i]
                            new_y[i] = rng.choice(self.pos_y[self.pos_x == new_x[i]], 1)[0]
                        else:
                            new_y[i] = tree_pos_y[i]
                            new_x[i] = rng.choice(self.pos_x[self.pos_y == new_y[i]], 1)[0]
                        tree_pos[i] = self.p.pos_m[int(new_y[i]), int(new_x[i])]
                        exists[i] = 1
                        tree_pos_c_temp[i] = 0
                        tries[i] = 0
                    elif exists[i] == 0:                                   # parents
                        y_temp = rng.choice(tree_pos_y, 1)[0]
                        x_temp = rng.choice(tree_pos_x, 1)[0]
                        if self.valid(y_temp, x_temp):
                            tree_pos[i] = self.p.pos_m[int(y_temp), int(x_temp)]
                            new_y[i], new_x[i] = y_temp, x_temp
                            exists[i] = 1
                dmin = min(np.hypot(new_y[a] - new_y[b], new_x[a] - new_x[b])
                           for a, b in itertools.combinations(range(trees), 2))
                if dmin >= self.dia:
                    distance = 1
                tries[i] += 1
            tree_pos_c = tree_pos_c_temp
            tree_pos_y, tree_pos_x = new_y, new_x
        return np.int_(tree_pos_y), np.int_(tree_pos_x), tree_pos, tree_pos_c, tp_c, break_loop

    # -- main loop (TreePlanterHillClimber.treeoptinit) ----------------------------------
    def run(self, trees, r_iters=DEFAULT_ITERATIONS, start="random", history=False):
        p = self.p
        sa = 0 if start == "random" else 1
        if trees == 1:                                   # wrapper: argmax of the delta Tmrt raster
            t_y, t_x = np.where(p.d_tmrt == np.max(p.d_tmrt))
            return {"ys": t_y[:1].astype(int), "xs": t_x[:1].astype(int),
                    "internal_value": float(np.max(p.d_tmrt)), "iterations_done": 0}
        i_tmrt = np.zeros(r_iters)
        i_y = np.zeros((r_iters, trees))
        i_x = np.zeros((r_iters, trees))
        tree_pos_all = np.zeros((r_iters, trees))
        break_loop = 0
        tp_c = 0
        tree_pos_y = tree_pos_x = 0
        if sa == 1:
            tree_pos_c = np.zeros(trees)
            d_tmrt_p = np.zeros(trees)
            i_tmrt_max = 0.0
        done = 0
        for counter in range(r_iters):
            r_count = 0
            while r_count < 1:
                if sa == 0:
                    tree_pos, tp_c, break_loop = self.random_start(trees, tree_pos_all, r_iters)
                else:
                    tree_pos_y, tree_pos_x, tree_pos, tree_pos_c, tp_c, break_loop = self.genetic_start(
                        tree_pos_x, tree_pos_y, tree_pos_c, trees, tree_pos_all, r_iters, counter)
                if tp_c == 100:
                    break                               # "Possibly too many trees to fit in planting area"
                if (counter == 0) or (sa == 0):
                    idx = np.asarray(tree_pos, dtype=int) - 1
                    tree_pos_x = self.pos_x[idx].copy()
                    tree_pos_y = self.pos_y[idx].copy()
                idx = np.asarray(tree_pos, dtype=int) - 1
                dmin = min(np.hypot(self.pos_y[a] - self.pos_y[b], self.pos_x[a] - self.pos_x[b])
                           for a, b in itertools.combinations(idx, 2))
                if dmin >= self.dia:
                    r_count = 1
                tree_pos_all[counter] = np.sort(tree_pos)
            if break_loop == (r_iters + 1):
                break

            tp_nc = np.zeros((trees, 1))
            tp_nc_a = np.zeros(trees)
            ti = itertools.cycle(range(trees))
            t1 = np.zeros((1, 5))
            moves = 0
            while np.sum(tp_nc[:, 0]) < trees:
                i = next(ti)
                t1, nc = self.topt(tree_pos_y, tree_pos_x, i, t1)
                tp_nc[i, 0] = nc
                if tp_nc[i, 0] == 0:
                    tp_nc_a[i] = 0
                elif (tp_nc_a[i] == 0) and (tp_nc[i, 0] == 1):
                    self.treenudge(tree_pos_y, tree_pos_x, tp_nc, tp_nc_a, i, t1, i_tmrt[counter])
                if t1[0, 2] > i_tmrt[counter]:
                    i_tmrt[counter] = t1[0, 2]
                    i_x[counter, :] = tree_pos_x[:]
                    i_y[counter, :] = tree_pos_y[:]
                moves += 1
                if moves >= self.max_moves:             # safety net, not in the original
                    self.capped_iterations += 1
                    break

            if sa == 1:
                if i_tmrt[counter] > i_tmrt_max:
                    i_tmrt_max = np.max(i_tmrt)
                    d_tmrt_p = p.d_tmrt[tree_pos_y, tree_pos_x].copy()
                else:
                    d_tmrt_temp = p.d_tmrt[tree_pos_y, tree_pos_x]
                    tree_pos_c[d_tmrt_temp <= d_tmrt_p] += 1
                    tree_pos_c[d_tmrt_temp > d_tmrt_p] = 0
            done = counter + 1
            if tp_c == 100:
                break

        t_max = np.max(i_tmrt)
        best = np.where(i_tmrt == t_max)[0][0]
        out = {"ys": i_y[best].astype(int), "xs": i_x[best].astype(int), "internal_value": float(t_max),
               "iterations_done": int(done), "best_iteration": int(best),
               "topt_calls": int(self.n_topt), "nudges": int(self.n_nudges),
               "capped_iterations": int(self.capped_iterations)}
        if history:
            out["i_tmrt"] = i_tmrt
        return out


# ======================================================================================
def run_method(p: TPProblem, method: str, n_trees: int, iterations=DEFAULT_ITERATIONS, seed=0,
               start="random", check=False):
    t0 = time.time()
    if method == "greedy":
        r = greedy(p, n_trees)
    elif method == "hillclimb":
        r = HillClimber(p, seed=seed).run(n_trees, r_iters=iterations, start=start)
    else:
        raise ValueError(method)
    seconds = time.time() - t0
    positions = p.to_full(r.pop("ys"), r.pop("xs"))
    out = {"method": method, "n_trees": n_trees, "tree": p.tree_name,
           "hours": [p.h_start, p.h_end], "objective": p.objective(positions),
           "seconds": round(seconds, 3), "positions": positions,
           "feasible_hillclimber_rule": p.is_feasible(positions, "hillclimber"),
           "feasible_greedy_rule": p.is_feasible(positions, "greedy")}
    if method == "hillclimb":
        out.update({"iterations": iterations, "seed": seed, "start": start})
    out.update(r)
    if check:
        out["solweig_check"] = p.solweig_check(positions)
    return out


def main():
    ap = argparse.ArgumentParser(description="TreePlanter greedy / hill-climbing baselines (JSON output)")
    ap.add_argument("--method", choices=["greedy", "hillclimb"], required=True)
    ap.add_argument("--n-trees", type=int, default=3)                   # QGIS default: 3 trees
    ap.add_argument("--tree", default="small", choices=list(TREE_SIZES))
    ap.add_argument("--hours", type=int, nargs=2, default=(9, 16), metavar=("START", "END"),
                    help="hour window, END exclusive (9 16 -> 09:00 ... 15:00)")
    ap.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", choices=["random", "genetic"], default="random",
                    help="starting positions of the hill climber (QGIS default is genetic)")
    ap.add_argument("--check", action="store_true", help="also rerun SOLWEIG with the trees (solweig_check)")
    a = ap.parse_args()
    p = TPProblem(tree=a.tree, hours=a.hours)
    print(json.dumps(run_method(p, a.method, a.n_trees, a.iterations, a.seed, a.start, a.check)))


if __name__ == "__main__":
    main()
