# -*- coding: utf-8 -*-
"""Step 3 driver: global city set (cities.py) -> sites. Resumable; status in globalgen/status/cities.json.

    python -u globalgen/run_cities.py fetch        # download / read all products per city (network)
    python -u globalgen/run_cities.py crosscheck   # height sources vs OSM/Overture heights per city
    python -u globalgen/run_cities.py build        # compose, select tiles, write sites + registry
    python -u globalgen/run_cities.py build --only lagos --exclude g_lagos_t0300_0600

Fallback: if fewer than --n-sites tiles pass with the 1500 m window, the city is rebuilt with a 2100 m window
(same centre); the attempt is recorded in the status file and CITIES.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gg_common import jdump  # noqa: E402
import make_global_sites as M  # noqa: E402
from cities import CITIES  # noqa: E402

STATUS = HERE / "status" / "cities.json"
EXTENTS = (1500, 2100)


def status():
    return json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}


def set_status(city, **kw):
    st = status()
    st.setdefault(city, {}).update(kw, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    jdump(st, STATUS)


def grid_for(lat, lon, extent):
    return M.snap_window(lat, lon, extent)


def do_fetch(sel, extents=EXTENTS[:1]):
    for name, label, lat, lon, kg, region, held in CITIES:
        if sel and name not in sel:
            continue
        for ext in extents:
            g = grid_for(lat, lon, ext)
            key = f"fetch_{ext}"
            if status().get(name, {}).get(key) == "ok" and (M.WORK / M.window_key(name, g) / "raw.npz").exists():
                continue
            t0 = time.time()
            print(f"== {name} ({label}) extent {ext}", flush=True)
            try:
                M.fetch_raw(name, g)
                set_status(name, **{key: "ok", f"{key}_seconds": round(time.time() - t0, 1)})
            except Exception as e:                        # noqa: BLE001
                traceback.print_exc()
                set_status(name, **{key: "error", f"{key}_error": repr(e)[:500]})


def crosscheck(sel):
    """For buildings that have an Overture/OSM `height` (reference), errors of Google 2.5D, GBA and GHSL heights.
    Not a ground truth: OSM heights are themselves mapped/imported values. Written to validation/height_crosscheck.json."""
    out = {}
    for name, label, lat, lon, kg, region, held in CITIES:
        if sel and name not in sel:
            continue
        g = grid_for(lat, lon, EXTENTS[0])
        f = M.WORK / M.window_key(name, g) / "raw.npz"
        if not f.exists():
            continue
        raw = M.fetch_raw(name, g)
        attrs = raw["meta"]["attrs"]
        n = len(attrs)
        ids = raw["ov_id"]
        med = {k: M._per_building_median(ids, raw[c], n, valid=raw[c] > 0)
               for k, c in (("google", "google_h"), ("gba", "gba_h"), ("ghsl", "ghsl"))}
        ref = np.array([np.nan] + [a["h"] if (a["h"] is not None and a["h"] > 0) else np.nan for a in attrs])
        fl = np.array([np.nan] + [M.FLOOR_H * a["fl"] if (a["fl"] is not None and a["fl"] > 0) else np.nan for a in attrs])
        pix = np.bincount(ids.ravel(), minlength=n + 1)
        big = pix >= 20
        r = dict(n_buildings=n, share_with_height=float(np.isfinite(ref[1:]).mean()) if n else 0.0,
                 share_with_floors=float(np.isfinite(fl[1:]).mean()) if n else 0.0,
                 google_covered=bool(raw["meta"].get("google", {}).get("covered", False)),
                 sources={})
        r["sources_vs_floors"] = {}
        for k, v in med.items():
            r[f"share_{k}"] = float(np.isfinite(v[1:]).mean()) if n else 0.0
            for refname, rv, dst in (("height", ref, r["sources"]), ("floors", fl, r["sources_vs_floors"])):
                m = big & np.isfinite(rv) & np.isfinite(v)
                if refname == "floors":
                    m &= ~np.isfinite(ref)               # floors-only buildings (independent of the height set)
                if m.sum() >= 20:
                    d = v[m] - rv[m]
                    dst[k] = dict(n=int(m.sum()), bias=float(d.mean()), mae=float(np.abs(d).mean()),
                                  r=float(np.corrcoef(v[m], rv[m])[0, 1]) if v[m].std() > 0 and rv[m].std() > 0 else None)
        out[name] = r
        print(name, json.dumps(r), flush=True)
    jdump(out, HERE / "validation" / "height_crosscheck.json")


def do_build(sel, exclude, n_sites=10, n_test=2):
    for name, label, lat, lon, kg, region, held in CITIES:
        if sel and name not in sel:
            continue
        for ext in EXTENTS:
            a = SimpleNamespace(city=name, lat=lat, lon=lon, label=label, extent_m=ext, n_sites=n_sites, n_test=n_test,
                                seed=42, heldout_city=held, epsg=None, window=None, opts=None, no_register=False,
                                site_root=None, doc_root=None, exclude=[e for e in exclude if e.startswith(f"g_{name}_")])
            try:
                if ext != EXTENTS[0]:
                    # dry run first: only the tile count is needed before writing anything
                    pass
                a.no_register = True
                r = M.build_city(a)
                npass = len(r["passing"])
                if npass < n_sites and ext != EXTENTS[-1]:
                    print(f"  {name}: only {npass} tiles pass at {ext} m -> retry with a larger window", flush=True)
                    set_status(name, **{f"build_{ext}": f"only {npass} passing tiles"})
                    continue
                a.no_register = False
                r = M.build_city(a)
                set_status(name, build="ok", extent_m=ext, n_sites=len(r["passing"]),
                           n_test=sum(v == "test" for v in r["chosen"].values()), excluded=a.exclude, heldout=held)
            except Exception as e:                        # noqa: BLE001
                traceback.print_exc()
                set_status(name, build="error", build_error=repr(e)[:500])
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["fetch", "fetch2100", "crosscheck", "build"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--exclude", nargs="*", default=[])
    a = ap.parse_args()
    if a.phase == "fetch":
        do_fetch(a.only)
    elif a.phase == "fetch2100":
        do_fetch(a.only, extents=(2100,))
    elif a.phase == "crosscheck":
        crosscheck(a.only)
    else:
        do_build(a.only, a.exclude)


if __name__ == "__main__":
    main()
