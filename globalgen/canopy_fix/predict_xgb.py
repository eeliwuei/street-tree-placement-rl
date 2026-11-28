# -*- coding: utf-8 -*-
"""Inference of the XGBoost baseline on any window (46 global cities, GEDI study areas); writes
<window>/canopy_xgb.npz (prob, height).
    "${TREE_RL_PY_CANOPY:-python3}" -I globalgen/canopy_fix/predict_xgb.py --dirs <data root>/globalgen/canopy_fix/work/global/*
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import features as F  # noqa: E402
from baselines import ctx_feats  # noqa: E402


def main():
    import xgboost as xgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    a = ap.parse_args()
    clf, reg = xgb.Booster(), xgb.Booster()
    clf.load_model(C.RUNS / "xgb" / "clf.json")
    reg.load_model(C.RUNS / "xgb" / "reg.json")
    for b in (clf, reg):
        b.set_param({"nthread": 16})
    for d in map(Path, a.dirs):
        out = d / "canopy_xgb.npz"
        if out.exists() or not (d / "s2.npz").exists():
            continue
        inp, s2 = F.load_window(d)
        X = F.build(inp, s2)
        Z = np.concatenate([X.astype(np.float32), ctx_feats(X)])
        dm = xgb.DMatrix(Z.reshape(Z.shape[0], -1).T)
        sh = X.shape[1:]
        np.savez_compressed(out, prob=clf.predict(dm).reshape(sh).astype(np.float16),
                            height=reg.predict(dm).reshape(sh).astype(np.float16))
        print(d.name, "done", flush=True)


if __name__ == "__main__":
    main()
