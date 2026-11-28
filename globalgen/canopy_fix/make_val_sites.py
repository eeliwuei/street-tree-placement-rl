# -*- coding: utf-8 -*-
"""Step 7a: on the original validation windows of the 3 LiDAR test cities (Amsterdam, Marseille, Phoenix), recompose
the global version with the corrected canopy and cut it into the same 300 m sites as the LiDAR sites, for the physics
transfer test (phys_transfer.py); globalgen's validate_rasters.compare_tile gives raster metrics with the same
definitions as VALIDATION.md section 1.

    "${TREE_RL_PY_GLOBAL:-python3}" -I globalgen/canopy_fix/make_val_sites.py --run ens_v2_xgb --variant ens2 [--struct]
Writes canopy_fix/validation/sites/<variant>/gv_<site>/ and canopy_fix/validation/raster_metrics_<variant>.csv, and
recomputes the same metrics for the original layers best (Meta v2) as reference (raster_metrics_best.csv).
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

import make_global_sites as M  # noqa: E402
import validate_rasters as VR  # noqa: E402
from gg_common import Grid, jdump, write_tif  # noqa: E402

VAL = C.HERE / "validation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--variant", default="corrected")
    ap.add_argument("--struct", action="store_true")
    ap.add_argument("--pred-dir", help="default runs/<run>")
    a = ap.parse_args()
    pd = Path(a.pred_dir) if a.pred_dir else C.RUNS / a.run
    for variant in ("best", a.variant):
        rows = []
        for city, (epsg, win) in VR.CITIES.items():
            grid = Grid(epsg, *win)
            z = np.load(C.GG_WORK / M.window_key(f"val_{city}", grid) / "raw.npz", allow_pickle=False)
            raw = {k: z[k] for k in z.files if k != "meta"}
            raw["meta"] = json.loads(str(z["meta"]))
            opts = dict(VR.BEST)
            if variant != "best":
                p = np.load(pd / f"pred_{city}.npz")
                raw["cc_prob"], raw["cc_h"], raw["cc_thr"] = p["prob"], p["height"], float(p["threshold"])
                if "sprob" in p.files:
                    raw["cc_sprob"] = p["sprob"]
                opts.update(canopy="corrected", cc_struct=bool(a.struct))
            L = M.compose(raw, grid, opts)
            for name, notes in VR.lidar_tiles(city):
                x0, y0, x1, y1 = notes["window"]
                r, c = int(grid.y1 - y1), int(x0 - grid.x0)
                sl = (slice(r, r + 300), slice(c, c + 300))
                lid = VR.read_lidar(name)
                m = VR.compare_tile(L, sl, lid)
                rows.append(dict(city=city, site=name, variant=variant, **m))
                if variant != "best":
                    tg = Grid(epsg, x0, y0, x1, y1)
                    out = VAL / "sites" / variant / f"gv_{name}"
                    write_tif(out / "DSM.tif", L["dsm"][sl], tg)
                    write_tif(out / "DEM.tif", L["dem"][sl], tg)
                    write_tif(out / "CDSM.tif", L["cdsm"][sl], tg)
                    if L["water"][sl].any():
                        write_tif(out / "water.tif", L["water"][sl].astype(np.float32), tg)
                    jdump(dict(generator="globalgen-validation", lidar_site=name, variant=variant,
                               options={k: v for k, v in L["opts"].items()}, run=a.run, window=[x0, y0, x1, y1],
                               epsg=epsg), out / "site.json")
        VAL.mkdir(parents=True, exist_ok=True)
        with open(VAL / f"raster_metrics_{variant}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        keys = ["can_iou", "can_recall", "can_precision", "can_frac_g", "can_frac_l", "canh_px_bias", "canh_px_mae",
                "lowcan_recall_any", "lowcan_recall_low", "tallcanh_px_bias", "plant_iou", "bld_iou"]
        for city in list(VR.CITIES) + ["all"]:
            rr = [r for r in rows if city == "all" or r["city"] == city]
            print(variant, city, " ".join(f"{k}={np.nanmean([r[k] for r in rr]):.3f}" for k in keys), flush=True)


if __name__ == "__main__":
    main()
