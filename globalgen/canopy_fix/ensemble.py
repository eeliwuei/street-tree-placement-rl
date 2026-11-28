# -*- coding: utf-8 -*-
"""Ensemble: canopy presence probability = mean of the members' probabilities; height = height of one chosen member
(the U-Net with the low-vegetation head). The threshold is chosen on the validation cities only (canopy IoU).
Writes runs/<name>/pred_<city>.npz and params.json (prob_t).

    python -I globalgen/canopy_fix/ensemble.py --name ens_v2_xgb --members unet_v2 xgb --height-from unet_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import evalcore as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--height-from", required=True)
    a = ap.parse_args()
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    ev = [c for c in C.CITIES if c in idx and idx[c]["split"] in ("val", "test")]
    va = [c for c in ev if idx[c]["split"] == "val"]
    out = C.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    P = {}
    for c in ev:
        ps = [np.load(C.RUNS / m / f"pred_{c}.npz") for m in a.members]
        prob = np.mean([p["prob"].astype(np.float32) for p in ps], axis=0)
        hz = np.load(C.RUNS / a.height_from / f"pred_{c}.npz")
        P[c] = (prob, hz["height"].astype(np.float32), hz["sprob"] if "sprob" in hz.files else None)
    best = (-1, None)
    for t in np.round(np.arange(0.1, 0.951, 0.05), 2):
        ious = []
        for c in va:
            g = C.window_grid(c)
            zi = np.load(C.WORK / C.wkey(c, g) / "inputs.npz", allow_pickle=False)
            z = np.load(C.DATA / f"{c}_Y.npz")
            tc = np.where(z["can"] == 1, z["h"].astype(np.float32), 0)
            pc = E.compose_canopy(P[c][0] >= t, P[c][1], zi["bld"].astype(bool), zi["water"].astype(bool))
            ious.append(E.metrics(pc, tc, z["can"] != 255)["iou"])
        if np.mean(ious) > best[0]:
            best = (float(np.mean(ious)), float(t))
    for c in ev:
        extra = {} if P[c][2] is None else {"sprob": P[c][2]}
        np.savez_compressed(out / f"pred_{c}.npz", prob=P[c][0].astype(np.float16), height=P[c][1].astype(np.float16),
                            threshold=best[1], **extra)
    (out / "params.json").write_text(json.dumps(dict(members=a.members, height_from=a.height_from, prob_t=best[1],
                                                     val_iou=best[0]), indent=1), encoding="utf-8")
    print(a.name, best)


if __name__ == "__main__":
    main()
