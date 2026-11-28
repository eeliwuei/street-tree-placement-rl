"""Shared settings for the satellite observation check.

Layout (under tree_rl_paths.DATA_ROOT, default = repository root): satellite/
    download/<city>/...   raw downloads (data only; never executed)
    work/<city>/...       derived rasters (1 m layers in UTM, Landsat stacks)
    results/...           block tables, model tables, figures
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import data_path  # noqa: E402

ROOT = data_path("satellite")
DOWNLOAD = ROOT / "download"
WORK = ROOT / "work"
RESULTS = ROOT / "results"
UA = "open-data-research/0.1"   # generic, no personal info (Overpass rejects browser-like UAs with 406)

# Study areas: 6 km x 6 km in the national CRS of the LiDAR provider.
CITIES = {
    "amsterdam": dict(
        label="Amsterdam", provider="ahn", epsg=28992,
        box=(117500, 482000, 123500, 488000),          # RD New: Centrum (south of IJ), Oud-West, Zuid, De Pijp, Oost
        centre_ll=(4.8924, 52.3731),                   # Dam square
        utm=32631),
    "marseille": dict(
        label="Marseille", provider="ign", epsg=2154,
        box=(892900, 6244100, 898900, 6250100),        # Lambert-93: inland centre/east (Cinq-Avenues, Baille, La Blancarde, Saint-Pierre)
        centre_ll=(5.3740, 43.2951),                   # Vieux-Port
        utm=32631),
    # cities with no LiDAR used: canopy from the Meta/WRI 1 m global canopy height map only
    "milan": dict(label="Milan", provider="meta", epsg=32632, utm=32632, centre_ll=(9.1900, 45.4642), half=3000),
    "madrid": dict(label="Madrid", provider="meta", epsg=32630, utm=32630, centre_ll=(-3.7038, 40.4168), half=3000),
}


def _box_from_centre(spec):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, spec["utm"], always_xy=True).transform(*spec["centre_ll"])
    x, y = round(x / 30) * 30 + 15, round(y / 30) * 30 + 15
    return (x - spec["half"], y - spec["half"], x + spec["half"], y + spec["half"])


for _c in CITIES.values():
    if "box" not in _c:
        _c["box"] = _box_from_centre(_c)

LICENCE = {
    "ahn": "CC0 1.0 (AHN, Rijkswaterstaat / PDOK)",
    "pdok_cir": "CC BY 4.0 (Beeldmateriaal Nederland, PDOK)",
    "ign": "Licence Ouverte / Open Licence 2.0 (IGN France, Geoplateforme)",
    "osm": "ODbL 1.0, (c) OpenStreetMap contributors",
    "landsat": "Public domain (USGS Landsat Collection 2), served by Microsoft Planetary Computer",
    "meta_chm": "CC BY 4.0 (Meta / WRI High Resolution Canopy Height Maps, AWS Open Data)",
    "worldcover": "CC BY 4.0 (ESA WorldCover 10 m 2021 v200, AWS Open Data)",
    "cop_dem": "Copernicus DEM GLO-30, free licence (c) DLR/Airbus, ESA; AWS Open Data",
}


def log_download(city: str, path: Path, url: str, licence: str, note: str = "", **more):
    """Append one record to download/manifest.jsonl (used to build MANIFEST.md)."""
    rec = dict(city=city, file=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
               url=url, bytes=path.stat().st_size if path.exists() else more.pop("nbytes", 0),
               licence=licence, note=note, fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **more)
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    with (DOWNLOAD / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def http_get(url: str, data: bytes | None = None, timeout=120, tries=6) -> bytes:
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 502, 503, 504):
                time.sleep(30 * (k + 1))               # back off politely
            else:
                time.sleep(5 * (k + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:   # noqa: PERF203
            last = e
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"download failed: {url[:140]} ... ({last})")


TIFF_MAGIC = (b"II*\x00", b"MM\x00*")
PNG_MAGIC = (b"\x89PNG",)
JPEG_MAGIC = (b"\xff\xd8",)


def fetch(city: str, path: Path, url: str, licence: str, magic: tuple, data: bytes | None = None,
          note: str = "", pause: float = 0.5) -> Path:
    """Download url to path once (skips if present); checks the file header so error pages are never stored."""
    if path.exists():
        return path
    blob = http_get(url, data=data)
    if not blob.startswith(magic):
        raise RuntimeError(f"unexpected content from {url[:140]}: {blob[:200]!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(blob)
    tmp.replace(path)
    log_download(city, path, url, licence, note)
    time.sleep(pause)
    return path
