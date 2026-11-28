# -*- coding: utf-8 -*-
"""Step 5: compare the methods on the validation cities and the whole held-out test cities (canopy IoU / recall /
precision, height bias and MAE, low vegetation).

Every method's prediction goes through the generator's post-processing (evalcore.compose_canopy) before comparison
with the LiDAR truth. Thresholds: raw / lin / lin_ndvi predictions are already 0/1; xgb and U-Net use their own
threshold chosen on the validation cities (test cities take no part in the choice). The citygen test cities
(Amsterdam, Marseille, Phoenix) are also computed per 300 m site and averaged, as in VALIDATION.md.

    python -I globalgen/canopy_fix/evaluate.py --methods raw lin lin_ndvi xgb unet_v2 ens_v2_xgb --tag _all
Output results/metrics_city<tag>.csv, results/metrics_site<tag>.csv, results/tables<tag>.md
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import evalcore as E  # noqa: E402

KEYS = ["iou", "recall", "precision", "f1", "frac_pred", "frac_true", "h_bias", "h_mae", "h_r", "map_mae",
        "vol_ratio", "low_recall_any", "low_recall_low", "lowh_bias", "tall_recall", "tallh_bias", "tallh_mae"]


def threshold(method):
    d = C.RUNS / method
    if (d / "best.json").exists():
        return float(json.loads((d / "best.json").read_text(encoding="utf-8"))["best_t"])
    p = json.loads((d / "params.json").read_text(encoding="utf-8")) if (d / "params.json").exists() else {}
    if "prob_t" in p:
        return float(p["prob_t"])
    return float(p.get("t", 0.5)) if method == "xgb" else 0.5


def pred_cdsm(method, city, bld, water):
    z = np.load(C.RUNS / method / f"pred_{city}.npz")
    t = threshold(method)
    return E.compose_canopy(z["prob"].astype(np.float32) >= t, z["height"].astype(np.float32), bld, water)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    cities = [c for c in C.CITIES if c in idx and idx[c]["split"] in ("val", "test")]
    rows, srows = [], []
    for c in cities:
        g = C.window_grid(c)
        zi = np.load(C.WORK / C.wkey(c, g) / "inputs.npz", allow_pickle=False)
        bld, water = zi["bld"].astype(bool), zi["water"].astype(bool)
        z = np.load(C.DATA / f"{c}_Y.npz")
        valid = z["can"] != 255
        tc = np.where(z["can"] == 1, z["h"].astype(np.float32), 0)
        for m in a.methods:
            if not (C.RUNS / m / f"pred_{c}.npz").exists():
                continue
            pc = pred_cdsm(m, c, bld, water)
            r = E.metrics(pc, tc, valid)
            rows.append(dict(city=c, split=idx[c]["split"], koppen=idx[c]["koppen"], method=m,
                             **{k: r[k] for k in KEYS}))
            if C.CITIES[c]["provider"] == "citygen":
                for k, sl in enumerate(E.tiles_of(valid)):
                    rs = E.metrics(pc[sl], tc[sl], valid[sl])
                    srows.append(dict(city=c, tile=k, method=m, **{q: rs[q] for q in KEYS}))
    C.OUT.mkdir(parents=True, exist_ok=True)
    for name, rr in (("metrics_city", rows), ("metrics_site", srows)):
        if rr:
            with open(C.OUT / f"{name}{a.tag}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
                w.writeheader()
                w.writerows(rr)
    # ---- markdown ----
    L = []
    show = ["iou", "recall", "precision", "h_bias", "h_mae", "map_mae", "low_recall_any", "low_recall_low",
            "tallh_bias", "frac_pred", "frac_true"]
    for split in ("test", "val"):
        L.append(f"\n### {split} cities (pooled pixels per city; mean over cities in the last block)\n")
        L.append("| city | method | " + " | ".join(show) + " |")
        L.append("|---|---|" + "---:|" * len(show))
        for c in [c for c in cities if idx[c]["split"] == split]:
            for r in [r for r in rows if r["city"] == c]:
                L.append(f"| {c} ({r['koppen']}) | {r['method']} | " + " | ".join(f"{r[k]:.3f}" for k in show) + " |")
        for m in a.methods:
            rr = [r for r in rows if r["split"] == split and r["method"] == m]
            if rr:
                L.append(f"| **mean** | **{m}** | " + " | ".join(f"{np.nanmean([r[k] for r in rr]):.3f}" for k in show) + " |")
    if srows:
        L.append("\n### citygen test sites (30 sites, mean of per-site metrics, VALIDATION.md convention)\n")
        L.append("| method | " + " | ".join(show) + " |")
        L.append("|---|" + "---:|" * len(show))
        for m in a.methods:
            rr = [r for r in srows if r["method"] == m]
            if rr:
                L.append(f"| {m} | " + " | ".join(f"{np.nanmean([r[k] for r in rr]):.3f}" for k in show) + " |")
    (C.OUT / f"tables{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
