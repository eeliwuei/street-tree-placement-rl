# -*- coding: utf-8 -*-
"""Summarise the download log download/manifest.jsonl -> MANIFEST.md (source, URL pattern, licence, bytes, sha256)
and download/manifest_files.csv (one row per whole file, with sha256). COG block reads (kind=range) store no local
file; only their bytes are logged.

    python -I globalgen/canopy_fix/make_manifest.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402

LIC = {
    "usgs_3dep_ept": "Public domain (USGS 3DEP; AWS Open Data bucket usgs-lidar-public, no account)",
    "ign_lidar_hd": "Licence Ouverte / Open Licence 2.0 (IGN France, Géoplateforme WMS-R)",
    "linz_nz_elevation": "CC BY 4.0 (Toitū Te Whenua LINZ, nz-elevation AWS Open Data)",
    "sentinel2_l2a": "Copernicus Sentinel data, free and open (Sentinel data legal notice); sentinel-cogs AWS Open Data",
    "earth_search_stac": "Element84 Earth Search STAC API (metadata; no account)",
    "ms_buildings": "ODbL 1.0 (Microsoft Global ML Building Footprints)",
    "torchvision_weights": "BSD-3-Clause (torchvision); ImageNet-1k ResNet-34 weights from download.pytorch.org",
    "usgs_lidar_boundaries": "index of the usgs-lidar-public EPT projects (github.com/hobuinc/usgs-lidar, maintainers of the AWS bucket)",
}


def pattern(url):
    u = re.sub(r"ept-data/[0-9-]+\.laz", "ept-data/<node>.laz", url)
    u = re.sub(r"ept-hierarchy/[0-9-]+\.json", "ept-hierarchy/<node>.json", u)
    u = re.sub(r"/\d{1,2}/[A-Z]/[A-Z]{2}/\d{4}/\d{1,2}/S2[AB]_[^/]+/", "/<utm>/<band>/<sq>/<yyyy>/<m>/<scene>/", u)
    u = re.sub(r"BBOX=[^&]+", "BBOX=<bbox>", u)
    u = re.sub(r"(WIDTH|HEIGHT)=\d+", r"\1=<n>", u)
    u = re.sub(r"chm/\d+\.tif", "chm/<quadkey>.tif", u)
    u = re.sub(r"[NS]\d{2}[EW]\d{3}", "<tile>", u)
    u = re.sub(r"/[A-Z]{2}\d{2}_10000_\d{4}\.(json|tiff)", r"/<sheet>.\1", u)
    return u


def main():
    rows = [json.loads(l) for l in C.MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    agg = defaultdict(lambda: dict(n=0, bytes=0, files=0, patterns=set(), lic=""))
    files = []
    for r in rows:
        a = agg[r["source"]]
        a["n"] += 1
        a["bytes"] += r["bytes"]
        a["patterns"].add(pattern(r["url"]))
        a["lic"] = a["lic"] or r.get("licence", "") or LIC.get(r["source"], "")
        if r["kind"] == "file":
            a["files"] += 1
            files.append(r)
    with open(C.DL / "manifest_files.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "city", "url", "bytes", "sha256", "t"])
        w.writeheader()
        for r in files:
            w.writerow({k: r.get(k, "") for k in ["source", "city", "url", "bytes", "sha256", "t"]})
    tot = sum(a["bytes"] for a in agg.values())
    L = ["# MANIFEST: downloads of canopy_fix (globalgen/canopy_fix/download/ below the data root)",
         "", "All sources are official open endpoints read anonymously (no account, no login, no licence click). Requests "
         "carry a generic User-Agent only. Downloaded files are treated as data (never executed); Python that reads them "
         "runs with `-I`.", "",
         f"Total network reads logged: {tot / 1e9:.2f} GB in {len(rows)} requests. Whole files stored: {len(files)} "
         f"(sha256 of every stored file in `download/manifest_files.csv`). COG window reads (`range`) store nothing on "
         "disk; their byte counts are estimates from the TIFF tile sizes.", "",
         "| source | requests | stored files | bytes | URL pattern(s) | licence |", "|---|---:|---:|---:|---|---|"]
    for s, a in sorted(agg.items(), key=lambda kv: -kv[1]["bytes"]):
        pats = "<br>".join(sorted(a["patterns"])[:4]) + (" ..." if len(a["patterns"]) > 4 else "")
        L.append(f"| {s} | {a['n']} | {a['files']} | {a['bytes'] / 1e6:.1f} MB | {pats} | {a['lic'] or LIC.get(s, '')} |")
    L += ["", "Inputs reused read-only from globalgen (already in globalgen/MANIFEST.md): the raw layers of the 46 global "
          "windows and of the 3 validation windows (`globalgen/work/*/raw.npz`), the citygen LiDAR sites of Amsterdam, "
          "Marseille and Phoenix (`multisite/sites/<city>_t*`), and the GEDI footprint tables of the satellite check "
          "(`satellite/results/tables/gedi_footprints_*.csv.gz`)."]
    (C.HERE / "MANIFEST.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12 + len(agg)]))


if __name__ == "__main__":
    main()
