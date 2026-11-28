# -*- coding: utf-8 -*-
"""Step 6: regenerate all 460 global sites of the 46 cities with the corrected canopy (new prefix g2_ / g3_, new
registry); the original g_ sites are never touched.

Every city uses exactly its original window (window / epsg in globalgen/cities/<city>.json), seed, held-out flag and
the tiles excluded after the physics check (excluded in status/cities.json), so tile choice and train/test split are
identical to the g_ set; only the canopy layer (and optionally predicted small structures / noplant.tif) differs.

    "${TREE_RL_PY_GLOBAL:-python3}" -I globalgen/canopy_fix/regen_v2.py --run ens_v2_xgb --prefix g3 --noplant-tag mask8
Writes multisite/sites/<prefix>_<city>_tXXXX_YYYY/, multisite/generated_sites_global_v<N>.json,
      globalgen/figs_<prefix>/, globalgen/cities_<prefix>/; status canopy_fix/logs/regen_<prefix>.status.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

import make_global_sites as M  # noqa: E402
from cities import CITIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="unet_r34")
    ap.add_argument("--prefix", default="g2")
    ap.add_argument("--struct", action="store_true", help="also add predicted small structures as buildings")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--noplant-tag", default=None, help="also write noplant.tif (occupied.py apply <tag>)")
    a = ap.parse_args()
    M.set_prefix(a.prefix)
    status_f = C.HERE / "logs" / f"regen_{a.prefix}.status.json"
    status_f.parent.mkdir(parents=True, exist_ok=True)
    st = json.loads(status_f.read_text(encoding="utf-8")) if status_f.exists() else {}
    gst = json.loads((C.GG / "status" / "cities.json").read_text(encoding="utf-8"))
    for name, label, lat, lon, kg, region, held in CITIES:
        if a.only and name not in a.only:
            continue
        if gst.get(name, {}).get("build") != "ok":
            st[name] = dict(ok=False, error="no original build")
            continue
        doc = json.loads((C.GG / "cities" / f"{name}.json").read_text(encoding="utf-8"))
        excl = [e.replace("g_", f"{a.prefix}_", 1) for e in gst[name].get("excluded", [])]
        ns = SimpleNamespace(city=name, lat=doc["lat"], lon=doc["lon"], label=label, extent_m=None,
                             n_sites=gst[name].get("n_sites", 10), n_test=2, seed=doc.get("seed", 42),
                             heldout_city=bool(doc.get("heldout_city", held)), epsg=doc["epsg"], window=doc["window"],
                             opts=json.dumps({"cc_struct": bool(a.struct)}), no_register=False, site_root=None,
                             doc_root=None, exclude=excl, canopy="corrected", canopy_run=a.run, canopy_file=None,
                             noplant_tag=a.noplant_tag)
        t0 = time.time()
        try:
            r = M.build_city(ns)
            orig = sorted(s["name"].replace("g_", f"{a.prefix}_", 1) for s in doc["sites"])
            new = sorted(r["entries"])
            st[name] = dict(ok=True, n=len(new), same_tiles_as_g=(orig == new), s=round(time.time() - t0),
                            canopy_frac=round(sum(v["canopy"] for v in r["entries"].values()) / max(len(new), 1), 4),
                            canopy_frac_g=round(sum(s["canopy"] for s in doc["sites"]) / max(len(doc["sites"]), 1), 4))
        except Exception as e:                        # noqa: BLE001
            traceback.print_exc()
            st[name] = dict(ok=False, error=repr(e)[:400])
        print(name, st[name], flush=True)
        status_f.write_text(json.dumps(st, indent=1), encoding="utf-8")
    print("done", sum(v.get("ok", False) for v in st.values()), "cities ok")


if __name__ == "__main__":
    main()
