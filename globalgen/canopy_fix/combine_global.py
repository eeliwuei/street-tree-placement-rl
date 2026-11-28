# -*- coding: utf-8 -*-
"""Apply an ensemble (runs/<name>/params.json of ensemble.py: members, height source, threshold chosen on the
validation cities) to any window: reads <window>/canopy_<member>.npz, writes <window>/canopy_<name>.npz (prob, height,
sprob, threshold, run), which the generator reads with --canopy corrected --canopy-run <name>.

    python -I globalgen/canopy_fix/combine_global.py --name ens_v2_xgb --dirs <data root>/globalgen/canopy_fix/work/global/*
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    a = ap.parse_args()
    p = json.loads((C.RUNS / a.name / "params.json").read_text(encoding="utf-8"))
    for d in map(Path, a.dirs):
        fs = [d / f"canopy_{m}.npz" for m in p["members"]]
        if not all(f.exists() for f in fs):
            print(d.name, "missing member predictions", flush=True)
            continue
        zs = [np.load(f) for f in fs]
        prob = np.mean([z["prob"].astype(np.float32) for z in zs], axis=0)
        hz = np.load(d / f"canopy_{p['height_from']}.npz")
        extra = {"sprob": hz["sprob"]} if "sprob" in hz.files else {}
        np.savez_compressed(d / f"canopy_{a.name}.npz", prob=prob.astype(np.float16), height=hz["height"],
                            threshold=float(p["prob_t"]), run=a.name, **extra)
        print(d.name, "ok", flush=True)


if __name__ == "__main__":
    main()
