# -*- coding: utf-8 -*-
"""Shared evaluation: turn "canopy probability + height" into the generator's CDSM (exactly the post-processing of
make_global_sites.compose) and compare it with the LiDAR truth.

Post-processing (= generator): canopy = probability >= threshold, not on buildings or their 1 m outer ring, not water,
height <= 30 m, patches < 4 cells removed; CDSM = max(predicted height, 2 m). Raw Meta baseline = probability
replaced by "Meta height >= 2 m", height = Meta height.
"""
from __future__ import annotations

import numpy as np


def compose_canopy(present, height, bld, water, ring_m=1, min_cells=4, max_h=30.0, min_h=2.0):
    from scipy import ndimage
    ring = ndimage.binary_dilation(bld, structure=np.ones((3, 3), bool), iterations=ring_m) if ring_m > 0 else bld
    h = np.maximum(height, min_h)
    veg = present & ~ring & ~water & (h <= max_h)
    if min_cells > 1 and veg.any():
        lab, nl = ndimage.label(veg, structure=np.ones((3, 3), bool))
        size = ndimage.sum(veg, lab, index=np.arange(1, nl + 1))
        veg &= np.concatenate([[0], size])[lab] >= min_cells
    return np.where(veg, h, 0.0).astype(np.float32)


def _pair(a, b):
    if a.size < 5:
        return dict(n=int(a.size), bias=np.nan, mae=np.nan, r=np.nan)
    d = a - b
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    return dict(n=int(a.size), bias=float(d.mean()), mae=float(np.abs(d).mean()), r=r)


def metrics(pred_cdsm, true_cdsm, valid):
    """pred_cdsm / true_cdsm: vegetation height (0 = none); valid: cells compared. Returns a dict."""
    p = (pred_cdsm > 0) & valid
    t = (true_cdsm > 0) & valid
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    m = dict(n_valid=int(valid.sum()), frac_pred=float(p.sum() / max(valid.sum(), 1)),
             frac_true=float(t.sum() / max(valid.sum(), 1)),
             iou=float(tp / max(tp + fp + fn, 1)), precision=float(tp / max(tp + fp, 1)) if (tp + fp) else np.nan,
             recall=float(tp / max(tp + fn, 1)) if (tp + fn) else np.nan)
    m["f1"] = float(2 * tp / max(2 * tp + fp + fn, 1))
    both = p & t
    for k, v in _pair(pred_cdsm[both], true_cdsm[both]).items():
        m[f"h_{k}"] = v
    # height error over the whole window (non-vegetation = 0): reflects both position and height
    dv = pred_cdsm[valid] - true_cdsm[valid]
    m["map_mae"] = float(np.abs(dv).mean())
    m["vol_ratio"] = float(pred_cdsm[valid].sum() / max(true_cdsm[valid].sum(), 1e-9))
    low = t & (true_cdsm < 4.0)
    m["low_frac_true"] = float(low.sum() / max(valid.sum(), 1))
    m["low_recall_any"] = float((low & p).sum() / low.sum()) if low.sum() else np.nan
    m["low_recall_low"] = float((low & p & (pred_cdsm < 4.0)).sum() / low.sum()) if low.sum() else np.nan
    for k, v in _pair(pred_cdsm[low & p], true_cdsm[low & p]).items():
        m[f"lowh_{k}"] = v
    tall = t & (true_cdsm >= 4.0)
    m["tall_recall"] = float((tall & p).sum() / tall.sum()) if tall.sum() else np.nan
    for k, v in _pair(pred_cdsm[tall & p], true_cdsm[tall & p]).items():
        m[f"tallh_{k}"] = v
    return m


def tiles_of(valid, T=300):
    """citygen test cities: valid is a mosaic of 300 m sites; returns the slice of each site (for per-site means, as in
    VALIDATION.md)."""
    out = []
    H, W = valid.shape
    for r in range(0, H - T + 1, T):
        for c in range(0, W - T + 1, T):
            if valid[r:r + T, c:c + T].all():
                out.append((slice(r, r + T), slice(c, c + T)))
    return out
