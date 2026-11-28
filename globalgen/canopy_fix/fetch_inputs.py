# -*- coding: utf-8 -*-
"""Step 1 (inputs): prepare the globally available input layers for each window, exactly as the generator sees them
at inference time.

  * globalgen's fetch_raw reads Overture buildings, GBA/Google/GHSL heights, Meta CHM v1/v2, WorldCover, CopDEM and
    water; the generator's compose (final options) then gives the building mask, building height, water, ground
    elevation and the "raw Meta" canopy layer;
  * reads the Sentinel-2 L2A summer cloud-free composite (10 m).
Output work/<window key>/inputs.npz and s2.npz.

    python -I globalgen/canopy_fix/fetch_inputs.py --cities lyon toulouse ...   # LiDAR truth cities (cf_common.CITIES)
    python -I globalgen/canopy_fix/fetch_inputs.py --global accra bangkok ...   # 46 global cities (globalgen/work cache, adds S2 only)
    python -I globalgen/canopy_fix/fetch_inputs.py --global-all
Existing outputs are skipped. raw.npz of the global cities is only read (the globalgen/work cache is not changed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # with -I the script folder is not on sys.path
import cf_common as C  # noqa: E402

C.use_own_manifest()
import make_global_sites as M  # noqa: E402
from gg_common import Grid  # noqa: E402
import s2 as S2  # noqa: E402


def save_inputs(d, raw, grid):
    L = M.compose(raw, grid)                       # DEFAULT_OPTS = final options (CHM v2, CopDEM Gaussian 150 m)
    np.savez_compressed(d / "inputs.tmp.npz",
                        chm_v1=np.nan_to_num(raw["chm_v1"], nan=-1).astype(np.float32),
                        chm_v2=np.nan_to_num(raw["chm_v2"], nan=-1).astype(np.float32),
                        wc=np.nan_to_num(raw["wc"], nan=0).astype(np.uint8),
                        bld=L["bld"], hgt=L["hgt"].astype(np.float32), water=L["water"], ocean=L["ocean"],
                        dem=L["dem"], cdsm_meta=L["cdsm"], footprint=raw["ov_id"] > 0,
                        meta=json.dumps(dict(window=[grid.x0, grid.y0, grid.x1, grid.y1], epsg=grid.epsg,
                                             chm_v2_dates=raw["meta"].get("chm_v2", {}).get("dates", []))))
    (d / "inputs.tmp.npz").replace(d / "inputs.npz")


def do_s2(d, grid, lat, year, city, override=None):
    if (d / "s2.npz").exists():
        return
    t0 = time.time()
    g10 = grid.coarse(10.0)
    bands, nobs, info = S2.composite(g10, lat, year, city=city, override=override)
    if len(info["scenes"]) < 3 and override is None:   # too few: widen by one year on each side
        y0 = S2.season(lat, year - 1)[0]
        y1 = S2.season(lat, year + 1)[1]
        bands, nobs, info = S2.composite(g10, lat, year, city=city, override=(y0, y1))
    np.savez_compressed(d / "s2.tmp.npz", bands=bands, nobs=nobs, meta=json.dumps(info))
    (d / "s2.tmp.npz").replace(d / "s2.npz")
    print(f"  {city}: S2 {len(info['scenes'])} scenes {info['season']}, nobs median {int(np.median(nobs))}, "
          f"{time.time() - t0:.0f}s", flush=True)


def centre_lat(grid):
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(
        (grid.x0 + grid.x1) / 2, (grid.y0 + grid.y1) / 2)
    return lat


def truth_city(city):
    spec = C.CITIES[city]
    grid = C.window_grid(city)
    if spec["provider"] == "citygen":                 # test city: raw layers val_<city> cached by globalgen (read only)
        key = M.window_key(f"val_{city}", grid)
        d0 = C.GG_WORK / key
        z = np.load(d0 / "raw.npz", allow_pickle=False)
        raw = {k: z[k] for k in z.files if k != "meta"}
        raw["meta"] = json.loads(str(z["meta"]))
    else:
        M.WORK = C.WORK
        raw = M.fetch_raw(city, grid)
    d = C.WORK / C.wkey(city, grid)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "inputs.npz").exists():
        save_inputs(d, raw, grid)
    do_s2(d, grid, centre_lat(grid), spec["s2_year"], city, C.S2_SEASON.get(city))
    return d


def global_city(city):
    doc = json.loads((C.GG / "cities" / f"{city}.json").read_text(encoding="utf-8"))
    grid = Grid(doc["epsg"], *doc["window"])
    key = M.window_key(city, grid)
    z = np.load(C.GG_WORK / key / "raw.npz", allow_pickle=False)
    raw = {k: z[k] for k in z.files if k != "meta"}
    raw["meta"] = json.loads(str(z["meta"]))
    d = C.WORK / "global" / key
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "inputs.npz").exists():
        save_inputs(d, raw, grid)
    do_s2(d, grid, doc["lat"], C.GLOBAL_S2_YEAR, city)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="*", default=[])
    ap.add_argument("--global", dest="glob", nargs="*", default=[])
    ap.add_argument("--global-all", action="store_true")
    a = ap.parse_args()
    if a.global_all:
        a.glob = sorted(p.stem for p in (C.GG / "cities").glob("*.json"))
    status = C.WORK / "status_inputs.jsonl"
    for c in a.cities:
        try:
            t0 = time.time()
            d = truth_city(c)
            row = dict(city=c, ok=True, dir=str(d), s=round(time.time() - t0))
        except Exception as e:                        # noqa: BLE001
            traceback.print_exc()
            row = dict(city=c, ok=False, error=repr(e)[:300])
        print(row, flush=True)
        with open(status, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    for c in a.glob:
        try:
            d = global_city(c)
            row = dict(city=c, glob=True, ok=True, dir=str(d))
        except Exception as e:                        # noqa: BLE001
            traceback.print_exc()
            row = dict(city=c, glob=True, ok=False, error=repr(e)[:300])
        print(row, flush=True)
        with open(status, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
