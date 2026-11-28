# -*- coding: utf-8 -*-
"""Step 4: full-window inference with the trained network.

    python -I globalgen/canopy_fix/predict.py --run unet_r34 --cities toulouse honolulu ...   # LiDAR cities (val / test)
    python -I globalgen/canopy_fix/predict.py --run unet_r34 --global-all                     # 46 global windows
LiDAR cities: runs/<run>/pred_<city>.npz (prob, height, sprob);
global windows: work/global/<key>/canopy_<run>.npz (prob, height, sprob, threshold), read by the generator with
--canopy corrected. Threshold = the one chosen on the validation cities during training (best_t in runs/<run>/best.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import features as F  # noqa: E402
import train_unet as TU  # noqa: E402


def load_run(run, dev):
    import torch
    d = C.RUNS / run
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    nz = np.load(d / "norm.npz")
    model = TU.make_model(len(F.CHANNELS), cfg.get("arch", "unet"), cfg.get("encoder", "resnet34"), pretrained=False,
                          nout=cfg.get("nout", 3))
    model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
    model.to(dev)
    best = json.loads((d / "best.json").read_text(encoding="utf-8"))
    return model, nz["mu"], nz["sd"], float(best["best_t"])


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--cities", nargs="*", default=[])
    ap.add_argument("--global-all", action="store_true")
    ap.add_argument("--dirs", nargs="*", default=[], help="any window folders (with inputs.npz + s2.npz), e.g. work/gedi/*")
    a = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", str(C.DL / "weights"))
    dev = torch.device(f"cuda:{a.gpu}")
    model, mu, sd, thr = load_run(a.run, dev)
    for c in a.cities:
        X = np.load(C.DATA / f"{c}_X.npy", mmap_mode="r")
        prob, h, sp = TU.predict_window(model, X, mu, sd, dev)
        np.savez_compressed(C.RUNS / a.run / f"pred_{c}.npz", prob=prob.astype(np.float16),
                            height=h.astype(np.float16), sprob=sp.astype(np.float16), threshold=thr)
        print(c, "done", flush=True)
    dirs = [Path(x) for x in a.dirs]
    if a.global_all:
        dirs += sorted((C.WORK / "global").iterdir())
    if dirs:
        for d in dirs:
            out = d / f"canopy_{a.run}.npz"
            if out.exists() or not (d / "s2.npz").exists():
                continue
            inp, s2 = F.load_window(d)
            X = F.build(inp, s2)
            prob, h, sp = TU.predict_window(model, X, mu, sd, dev)
            np.savez_compressed(out, prob=prob.astype(np.float16), height=h.astype(np.float16),
                                sprob=sp.astype(np.float16), threshold=thr, run=a.run)
            print(d.name, "done", flush=True)


if __name__ == "__main__":
    main()
