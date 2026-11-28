"""Part 3 city registry (multi-city, wall-to-wall LiDAR) and shared helpers.

Providers (all open, no account):
  ahn : Netherlands, AHN DSM/DTM via PDOK WCS + PDOK leaf-on CIR orthophoto (WMS)
  ign : France, IGN LiDAR HD MNH/MNT via Geoplateforme WMS-R + BD ORTHO IRC
  ept : USA, USGS 3DEP point clouds (EPT on AWS usgs-lidar-public) + NAIP 4-band (Planetary Computer)
Boxes: 6 km x 6 km for ahn/ign (Amsterdam and Marseille keep the Part 1 boxes), 4 km x 4 km for ept
(point-cloud volume). Box = centre +- half, snapped to 100 m in the national / UTM CRS.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CITIES as P1, DOWNLOAD, LICENCE, RESULTS, ROOT, UA, WORK, fetch, http_get, log_download  # noqa: E402,F401

P3W = WORK / "p3"             # Part 3 derived data: work/p3/<city>/...
P3R = RESULTS / "p3"          # Part 3 results

# name: (provider, lon, lat, koppen (from the Koppen-Geiger 1991-2020 map at the centre; checked later), note)
_C = {
    # Netherlands (Cfb)
    "amsterdam": ("ahn", 4.8924, 52.3731), "rotterdam": ("ahn", 4.4777, 51.9225), "den_haag": ("ahn", 4.3007, 52.0705),
    "utrecht": ("ahn", 5.1214, 52.0907), "eindhoven": ("ahn", 5.4697, 51.4416),
    # France
    "marseille": ("ign", 5.3740, 43.2951), "nice": ("ign", 7.2620, 43.7034), "montpellier": ("ign", 3.8767, 43.6108),
    "toulon": ("ign", 5.9280, 43.1242), "nimes": ("ign", 4.3601, 43.8367), "avignon": ("ign", 4.8055, 43.9493),
    "perpignan": ("ign", 2.8948, 42.6887), "toulouse": ("ign", 1.4442, 43.6047), "bordeaux": ("ign", -0.5792, 44.8378),
    "lyon": ("ign", 4.8357, 45.7640), "grenoble": ("ign", 5.7245, 45.1885), "dijon": ("ign", 5.0415, 47.3220),
    "strasbourg": ("ign", 7.7521, 48.5734), "paris": ("ign", 2.3470, 48.8590), "lille": ("ign", 3.0573, 50.6292),
    "nantes": ("ign", -1.5536, 47.2184), "rennes": ("ign", -1.6778, 48.1173),
    # USA
    "phoenix": ("ept", -112.0740, 33.4484), "tucson": ("ept", -110.9747, 32.2226), "las_vegas": ("ept", -115.1398, 36.1699),
    "albuquerque": ("ept", -106.6504, 35.0844), "el_paso": ("ept", -106.4850, 31.7619), "denver": ("ept", -104.9903, 39.7392),
    "salt_lake": ("ept", -111.8910, 40.7608), "sacramento": ("ept", -121.4944, 38.5816), "los_angeles": ("ept", -118.2851, 34.0522),
    "houston": ("ept", -95.3698, 29.7604), "new_orleans": ("ept", -90.0715, 29.9511), "miami": ("ept", -80.1918, 25.7617),
    "atlanta": ("ept", -84.3880, 33.7490), "washington": ("ept", -77.0369, 38.9072), "chicago": ("ept", -87.6298, 41.8781),
    "minneapolis": ("ept", -93.2650, 44.9778),
}

NAT_EPSG = dict(ahn=28992, ign=2154)


def utm_epsg(lon, lat):
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def _make():
    from pyproj import Transformer
    out = {}
    for name, (prov, lon, lat) in _C.items():
        utm = utm_epsg(lon, lat)
        if name in P1 and "box" in P1[name] and P1[name].get("provider") == prov:
            box, epsg = tuple(P1[name]["box"]), P1[name]["epsg"]
            utm = P1[name]["utm"]
        else:
            epsg = NAT_EPSG.get(prov, utm)
            half = 3000 if prov in ("ahn", "ign") else 2000
            x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
            x, y = round(x / 100) * 100, round(y / 100) * 100
            box = (x - half, y - half, x + half, y + half)
        out[name] = dict(name=name, provider=prov, epsg=epsg, utm=utm, box=box, centre_ll=(lon, lat), lat=lat, lon=lon)
    return out


CITIES = _make()

# Earlier LiDAR epochs (PREREG amendment 3, F4): same box and grid as the parent city, other 3DEP project
EPOCH1 = dict(denver_e1="denver", los_angeles_e1="los_angeles", las_vegas_e1="las_vegas")
for _k, _p in EPOCH1.items():
    CITIES[_k] = dict(CITIES[_p], name=_k, parent=_p)

# In-situ Tmrt sites (F6): 1 km boxes around the three LAUSD schoolyards of Zenodo 10.5281/zenodo.23433299
INSITU = dict(lausd_he=(-118.18932, 34.05433), lausd_be=(-118.41643, 33.99262), lausd_se=(-118.41521, 34.21269))


def _insitu():
    from pyproj import Transformer
    for k, (lon, lat) in INSITU.items():
        x, y = Transformer.from_crs(4326, 32611, always_xy=True).transform(lon, lat)
        x, y = round(x / 10) * 10, round(y / 10) * 10
        CITIES[k] = dict(name=k, provider="ept", epsg=32611, utm=32611, box=(x - 500, y - 500, x + 500, y + 500),
                         centre_ll=(lon, lat), lat=lat, lon=lon, insitu=True)


_insitu()


def grid(city):
    """1 m / 30 m analysis grid in UTM = box envelope + 600 m, snapped to the Landsat C2 grid (same as
    s2_landsat.utm_grid). Returns gx0, gy0, gx1, gy1, utm."""
    import math
    from pyproj import Transformer
    spec = CITIES[city]
    x0, y0, x1, y1 = spec["box"]
    t = Transformer.from_crs(spec["epsg"], spec["utm"], always_xy=True)
    xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    m = 600
    ex0 = math.floor((min(xs) - m - 15) / 30) * 30 + 15
    ey0 = math.floor((min(ys) - m - 15) / 30) * 30 + 15
    ex1 = math.ceil((max(xs) + m - 15) / 30) * 30 + 15
    ey1 = math.ceil((max(ys) + m - 15) / 30) * 30 + 15
    return float(ex0), float(ey0), float(ex1), float(ey1), int(spec["utm"])
