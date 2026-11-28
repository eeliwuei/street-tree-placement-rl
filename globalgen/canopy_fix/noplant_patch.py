# -*- coding: utf-8 -*-
"""Correct way to apply the "no-plant" mask: restrict only the cells where a trunk may stand (candidate positions),
without changing the area over which the objective is computed.

Why a separate module: SiteProblem's planting area (the _rasterize_planting_area path used for water.tif) decides in
TreePlanter both where trees may be planted and where shade counts as benefit (G, S and Tts are all multiplied by the
planting area). Putting the occupancy mask into the planting area would stop shade on excluded cells from counting
and change the problem itself (this is why greedy could not place 10 trees on 33 sites in the first g3 physics
check). The correct way is to remove these cells from the candidate sets only, after SiteProblem is built:
cand_greedy, cand (hill-climbing positions), pos / pos_m, cand_list, and to recompute evaluation area B (candidate
cells dilated by the crown radius) with site_problem's definition. Evaluation area A (all ground) and the SOLWEIG
inputs are unchanged.

    import noplant_patch; noplant_patch.install(SP, getter)   # getter(problem) -> full-grid boolean mask or None
    noplant_patch.from_file(problem)                         # default getter: reads noplant.tif in the site folder
"""
from __future__ import annotations

import numpy as np


def from_file(p):
    f = p.data_dir / "noplant.tif"
    if not f.exists():
        return None
    import rasterio
    with rasterio.open(f) as s:
        return s.read(1) > 0


def restrict(p, nm_full):
    """On a built SiteProblem p, remove the cells of nm_full (full-grid boolean) from the candidate positions."""
    from scipy import ndimage
    if nm_full is None:
        return p
    nm = nm_full[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
    p.cand_greedy = p.cand_greedy & ~nm
    p.cand = p.cand & ~nm
    res_y, res_x = np.where(p.cand)
    p.pos = np.zeros((len(res_y), 6))
    p.pos[:, 0] = np.arange(1, len(res_y) + 1)
    p.pos[:, 1], p.pos[:, 2] = res_x, res_y
    p.pos[:, 3] = p.sum_tmrt_tsh[res_y, res_x]
    p.pos[:, 4] = p.sum_tmrt[res_y, res_x]
    p.pos[:, 5] = 1
    p.pos_m = np.zeros((p.rows, p.cols), dtype=int)
    p.pos_m[res_y, res_x] = np.arange(1, len(res_y) + 1)
    if not getattr(p, "is_jarntorget", False):
        rad = p.dia / 2.0 / p.pix
        n = int(np.ceil(rad))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        disc = (yy ** 2 + xx ** 2) <= rad ** 2
        p.area_B = ndimage.binary_dilation(p.candidate_mask, structure=disc) & p.ground_full
    p.cand_list = np.argwhere(p.candidate_mask)
    p.noplant_cells = int(nm_full.sum())
    return p


def install(SP, getter=from_file):
    """Wrap SiteProblem.__init__: after building, restrict the candidate positions with the mask from getter."""
    if getattr(SP.SiteProblem, "_noplant_installed", False):
        SP.SiteProblem._noplant_getter = staticmethod(getter)
        return
    orig = SP.SiteProblem.__init__

    def __init__(self, *a, **k):
        orig(self, *a, **k)
        restrict(self, SP.SiteProblem._noplant_getter(self))
    SP.SiteProblem.__init__ = __init__
    SP.SiteProblem._noplant_getter = staticmethod(getter)
    SP.SiteProblem._noplant_installed = True


def greedy_full(p, n_trees):
    """Same algorithm as the TreePlanter greedy (tp_baselines.greedy) with one change: the original stops when the
    recomputation window around the tree just placed has no candidate left (even if candidates remain elsewhere;
    original comment "Not enough space for all trees!"). Once the mask fragments the candidate set this stops too
    early (only 6 trees on Amsterdam t0600_0600). Here, in that case, all remaining candidates are recomputed and the
    search continues. When this case does not occur the result is bit-identical to the original."""
    bld_copy = p.cand_greedy.astype(float)
    best_y, best_x = np.zeros(n_trees), np.zeros(n_trees)
    tmrt_copy, shadows_copy = p.Tts.copy(), p.S.copy()
    tmrt_max = 0.0
    sum_tmrt = np.zeros((p.rows, p.cols))
    sum_tmrt_tsh = np.zeros((p.rows, p.cols))
    res_y, res_x = np.where(bld_copy == 1)
    t1 = p.tmrt_1d[:, None, None]
    placed = 0
    refills = 0
    for tree in range(n_trees):
        if len(res_y) == 0:
            break
        sun_map, shade_map = p.shade_sums(p.G * shadows_copy * tmrt_copy, p.G * shadows_copy * t1)
        sum_tmrt[res_y, res_x] += sun_map[res_y, res_x]
        sum_tmrt_tsh[res_y, res_x] += shade_map[res_y, res_x]
        d_tmrt = np.around(sum_tmrt, 1) - np.around(sum_tmrt_tsh, 1)
        d_tmrt = np.where(bld_copy == 1, d_tmrt, -np.inf) if refills else d_tmrt
        temp_y, temp_x = np.where(d_tmrt == np.max(d_tmrt))
        tmrt_max += float(np.max(d_tmrt))
        ty, tx = int(temp_y[0]), int(temp_x[0])
        best_y[tree], best_x[tree] = ty, tx
        placed += 1
        ks_y, ks_x, rs_y, rs_x = p.tree_slice(ty, tx)
        keep = 1 - p.K[:, ks_y, ks_x]
        shadows_copy[:, rs_y, rs_x] *= keep
        tmrt_copy[:, rs_y, rs_x] *= keep
        y1 = max(ty - p.buffer_y[0] - p.buffer_y[1], 0)
        y2 = min(ty + p.buffer_y[1] + p.buffer_y[0], p.rows)
        x1 = max(tx - p.buffer_x[0] - p.buffer_x[1], 0)
        x2 = min(tx + p.buffer_x[1] + p.buffer_x[0], p.cols)
        recalc = np.zeros((p.rows, p.cols))
        recalc[y1:y2, x1:x2] = 1
        sum_tmrt[y1:y2, x1:x2] = 0
        sum_tmrt_tsh[y1:y2, x1:x2] = 0
        bld_copy = bld_copy * p.greedy_free_mask(ty, tx)
        recalc = recalc * bld_copy
        res_y, res_x = np.where(recalc == 1)
        if np.max(recalc) == 0 and tree != n_trees - 1:
            # the original stops here; instead reset and recompute all remaining candidates
            refills += 1
            sum_tmrt[:] = 0
            sum_tmrt_tsh[:] = 0
            res_y, res_x = np.where(bld_copy == 1)
    ys, xs = best_y[:placed].astype(int), best_x[:placed].astype(int)
    return {"ys": ys, "xs": xs, "internal_value": float(tmrt_max), "n_placed": int(placed), "refills": refills}
