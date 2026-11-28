# -*- coding: utf-8 -*-
"""Baseline methods (same train / validation / test city split as the learned model):

  raw        raw Meta CHM v2 (the original generator rule: >= 2 m is canopy, height = Meta height)
  lin        Meta v2 + threshold t (chosen on validation cities) + linear height correction h' = a h + b (least
             squares on training-city LiDAR)
  lin_ndvi   lin + NDVI rule: cells Meta misses count as low vegetation if Sentinel-2 NDVI >= n0 and WorldCover is
             tree/shrub/grass, height = median truth of such cells in the training cities (n0 chosen on validation)
  xgb        per-pixel gradient boosted trees (XGBoost, GPU): presence classifier + height regressor, features = all
             network input channels + multi-scale neighbourhood statistics
Each method writes runs/<method>/pred_<city>.npz (prob = presence score, height) and runs/<method>/params.json.

    "${TREE_RL_PY_CANOPY:-python3}" -I globalgen/canopy_fix/baselines.py            # needs xgboost
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import evalcore as E  # noqa: E402
import features as F  # noqa: E402

CH = {n: i for i, n in enumerate(F.CHANNELS)}


def load(city):
    X = np.load(C.DATA / f"{city}_X.npy", mmap_mode="r")
    z = np.load(C.DATA / f"{city}_Y.npz")
    g = C.window_grid(city)
    zi = np.load(C.WORK / C.wkey(city, g) / "inputs.npz", allow_pickle=False)
    return X, {k: z[k] for k in z.files}, zi["bld"].astype(bool), zi["water"].astype(bool), zi["cdsm_meta"]


def truth_cdsm(Y):
    return np.where(Y["can"] == 1, Y["h"].astype(np.float32), 0), Y["can"] != 255


def save(name, city, prob, height, params=None):
    d = C.RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"pred_{city}.npz", prob=prob.astype(np.float16), height=height.astype(np.float16))
    if params is not None:
        (d / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")


def ctx_feats(X):
    """Extra neighbourhood features of xgb: mean and maximum of Meta v2 / NDVI at 3, 11 and 31 m scales."""
    from scipy import ndimage
    v2 = np.asarray(X[CH["chm_v2"]], np.float32)
    nd = np.asarray(X[CH["ndvi"]], np.float32)
    out = []
    for s in (3, 11, 31):
        out += [ndimage.uniform_filter(v2, s), ndimage.maximum_filter(v2, s), ndimage.uniform_filter(nd, s)]
    return np.stack(out)


def main():
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    tr = sorted(c for c, v in idx.items() if v["split"] == "train")
    va = sorted(c for c, v in idx.items() if v["split"] == "val")
    ev = sorted(c for c, v in idx.items() if v["split"] in ("val", "test"))
    D = {c: load(c) for c in sorted(idx)}
    rng = np.random.default_rng(42)

    # ---------------- raw ----------------
    for c in ev:
        X, Y, bld, water, cm = D[c]
        save("raw", c, (cm > 0).astype(np.float32), cm, dict(rule="generator canopy (Meta CHM v2 >= 2 m)"))

    # ---------------- lin ----------------
    v2 = lambda c: np.asarray(D[c][0][CH["chm_v2"]], np.float32) * 10.0     # noqa: E731
    xs, ys = [], []
    for c in tr:
        tc, valid = truth_cdsm(D[c][1])
        m = valid & (tc > 0) & (v2(c) >= 1.0)
        k = np.flatnonzero(m.ravel())
        k = rng.choice(k, min(200000, len(k)), replace=False)
        xs.append(v2(c).ravel()[k])
        ys.append(tc.ravel()[k])
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    a, b = np.polyfit(xs, ys, 1)
    best = (-1, None)
    for t in np.arange(0.5, 3.01, 0.25):
        ious = []
        for c in va:
            X, Y, bld, water, _ = D[c]
            tc, valid = truth_cdsm(Y)
            h = v2(c)
            pc = E.compose_canopy(h >= t, a * h + b, bld, water)
            ious.append(E.metrics(pc, tc, valid)["iou"])
        if np.mean(ious) > best[0]:
            best = (float(np.mean(ious)), float(t))
    t_lin = best[1]
    p_lin = dict(a=float(a), b=float(b), t=t_lin, val_iou=best[0])
    print("lin", p_lin, flush=True)
    for c in ev:
        h = v2(c)
        save("lin", c, (h >= t_lin).astype(np.float32), a * h + b, p_lin)

    # ---------------- lin_ndvi ----------------
    wc_ok = lambda c: (np.asarray(D[c][0][CH["wc10"]]) + np.asarray(D[c][0][CH["wc20"]]) + np.asarray(D[c][0][CH["wc30"]])) > 0  # noqa: E731
    ndvi = lambda c: np.asarray(D[c][0][CH["ndvi"]], np.float32)            # noqa: E731
    hl = []
    for c in tr:
        tc, valid = truth_cdsm(D[c][1])
        m = valid & (tc > 0) & (v2(c) < t_lin) & (ndvi(c) >= 0.4) & wc_ok(c)
        hl.append(tc[m])
    h_low = float(np.median(np.concatenate(hl))) if hl else 3.0
    best = (-1, None)
    for n0 in np.arange(0.3, 0.81, 0.05):
        ious = []
        for c in va:
            X, Y, bld, water, _ = D[c]
            tc, valid = truth_cdsm(Y)
            h = v2(c)
            add = (h < t_lin) & (ndvi(c) >= n0) & wc_ok(c)
            pc = E.compose_canopy((h >= t_lin) | add, np.where(add, h_low, a * h + b), bld, water)
            ious.append(E.metrics(pc, tc, valid)["iou"])
        if np.mean(ious) > best[0]:
            best = (float(np.mean(ious)), float(n0))
    p_nd = dict(p_lin, ndvi_min=best[1], h_low=h_low, val_iou=best[0])
    print("lin_ndvi", p_nd, flush=True)
    for c in ev:
        h = v2(c)
        add = (h < t_lin) & (ndvi(c) >= best[1]) & wc_ok(c)
        save("lin_ndvi", c, ((h >= t_lin) | add).astype(np.float32), np.where(add, h_low, a * h + b), p_nd)

    # ---------------- xgb ----------------
    import xgboost as xgb
    Xs, ycls, yh, wts = [], [], [], []
    for c in tr:
        X, Y, *_ = D[c]
        tc, valid = truth_cdsm(Y)
        Z = np.concatenate([np.asarray(X, np.float32), ctx_feats(X)])
        k = np.flatnonzero(valid.ravel())
        k = rng.choice(k, min(400000, len(k)), replace=False)
        Xs.append(Z.reshape(Z.shape[0], -1)[:, k].T)
        ycls.append((tc.ravel()[k] > 0).astype(np.float32))
        yh.append(tc.ravel()[k])
        wts.append(np.where((tc.ravel()[k] > 0) & (tc.ravel()[k] < 4), 3.0, 1.0))
    Xs, ycls, yh, wts = np.concatenate(Xs), np.concatenate(ycls), np.concatenate(yh), np.concatenate(wts)
    par = dict(tree_method="hist", device="cpu", nthread=16, max_depth=10, eta=0.08, subsample=0.8, colsample_bytree=0.8,
               min_child_weight=5, seed=42)
    clf = xgb.train(dict(par, objective="binary:logistic", eval_metric="logloss"),
                    xgb.DMatrix(Xs, label=ycls, weight=wts), num_boost_round=600)
    pos = ycls > 0
    reg = xgb.train(dict(par, objective="reg:absoluteerror"), xgb.DMatrix(Xs[pos], label=yh[pos]),
                    num_boost_round=600)
    (C.RUNS / "xgb").mkdir(parents=True, exist_ok=True)
    clf.save_model(C.RUNS / "xgb" / "clf.json")          # used for inference on the global windows (predict_xgb.py)
    reg.save_model(C.RUNS / "xgb" / "reg.json")
    preds = {}
    for c in ev:
        X, Y, bld, water, _ = D[c]
        Z = np.concatenate([np.asarray(X, np.float32), ctx_feats(X)])
        M = Z.reshape(Z.shape[0], -1).T
        dm = xgb.DMatrix(M)
        preds[c] = (clf.predict(dm).reshape(Y["can"].shape), reg.predict(dm).reshape(Y["can"].shape))
    best = (-1, None)
    for t in np.arange(0.2, 0.81, 0.05):
        ious = []
        for c in va:
            X, Y, bld, water, _ = D[c]
            tc, valid = truth_cdsm(Y)
            pc = E.compose_canopy(preds[c][0] >= t, preds[c][1], bld, water)
            ious.append(E.metrics(pc, tc, valid)["iou"])
        if np.mean(ious) > best[0]:
            best = (float(np.mean(ious)), float(t))
    p_x = dict(xgb=par, rounds=600, t=best[1], val_iou=best[0], n_train_px=int(len(ycls)))
    print("xgb", p_x, flush=True)
    for c in ev:
        save("xgb", c, preds[c][0], preds[c][1], p_x)


if __name__ == "__main__":
    main()
