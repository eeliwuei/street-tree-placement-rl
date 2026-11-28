# -*- coding: utf-8 -*-
"""Synthetic flat site with objects of known geometry; SOLWEIG shadow per hour vs an analytic ray test.

Grid 200 x 200, 1 m, flat ground at 5 m a.s.l. (absolute DEM, like the real sites). Objects (height above ground):
  bldg   10 m box, 12 x 12 m
  treeA  crown top 8 m, trunk 2 m (TDSM = 0.25 CDSM)     disc radius 3 m
  treeB  crown top 12 m, trunk 3 m                      disc radius 4 m
  bush3  crown top 3 m, TDSM = 0.25*3 = 0.75 m (<1 m -> NaN after SurfaceData preprocessing)   disc radius 3 m
  bush2  crown top 2 m, TDSM 0.5 m (NaN)                disc radius 2 m
  low3f  crown top 3 m, TDSM forced 1.0 m (valid)       disc radius 3 m
Weather / location: the Kronhuset day (Gothenburg, 1997-06-06), all 24 h.
Analytic expectation (independent of SOLWEIG): a ground point p is in the shadow of object o at a sun position
(alt, az) if, walking from p towards the sun a horizontal distance d (0..d_max, step 0.05 m), the ray height
d*tan(alt) lies in [base_o, top_o] while the walked point lies inside the object footprint (building: base 0;
vegetation: base = trunk height, 0 for a 'bush' whose trunk is undefined/NaN).
Output: runs/synthetic/<tag>.npz (shadow, tmrt) and printed per-object agreement (IoU) for both conventions.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "multisite"))
(HERE / "tmp").mkdir(exist_ok=True)              # scratch folder for the SOLWEIG output rasters
N, G0 = 200, 5.0
OBJ = {  # name: (kind, center row, center col, radius/halfsize, top, trunk)
    "bldg": ("box", 40, 40, 6, 10.0, 0.0),
    "treeA": ("disc", 40, 120, 3, 8.0, 2.0),
    "treeB": ("disc", 120, 40, 4, 12.0, 3.0),
    "bush3": ("disc", 120, 120, 3, 3.0, 0.75),
    "bush2": ("disc", 160, 160, 2, 2.0, 0.5),
    "low3f": ("disc", 160, 80, 3, 3.0, 1.0),
}


def footprint(kind, r0, c0, rad):
    yy, xx = np.mgrid[:N, :N]
    if kind == "box":
        return (np.abs(yy - r0) < rad) & (np.abs(xx - c0) < rad)
    return (yy - r0) ** 2 + (xx - c0) ** 2 <= rad ** 2


def surfaces():
    dem = np.full((N, N), G0, np.float32)
    ndsm = np.zeros((N, N), np.float32)
    cdsm = np.zeros((N, N), np.float32)
    tdsm = np.zeros((N, N), np.float32)
    for name, (kind, r0, c0, rad, top, trunk) in OBJ.items():
        m = footprint(kind, r0, c0, rad)
        if kind == "box":
            ndsm[m] = top
        else:
            cdsm[m] = top
            tdsm[m] = trunk
    return dem, dem + ndsm, cdsm, tdsm


def analytic(alt, az, name, trunk_as_zero=False):
    kind, r0, c0, rad, top, trunk = OBJ[name]
    fp = footprint(kind, r0, c0, rad)
    base = 0.0 if (kind == "box" or trunk_as_zero) else trunk
    # sun direction in grid coordinates: azimuth clockwise from north; row index increases southwards
    dy, dx = -np.cos(np.radians(az)), np.sin(np.radians(az))
    t = np.tan(np.radians(alt))
    yy, xx = np.mgrid[:N, :N].astype(np.float64)
    out = np.zeros((N, N), bool)
    dmax = top / t if t > 0 else 0
    for d in np.arange(0.0, min(dmax, 300) + 1e-9, 0.05):
        h = d * t
        if h < base or h > top:
            continue
        ry, rx = np.rint(yy + d * dy).astype(int), np.rint(xx + d * dx).astype(int)
        ok = (ry >= 0) & (ry < N) & (rx >= 0) & (rx < N)
        hit = np.zeros((N, N), bool)
        hit[ok] = fp[ry[ok], rx[ok]]
        out |= hit
    if kind == "box":
        out &= ~fp          # roof pixels are not ground shadow (SOLWEIG reports the roof as sunlit)
    return out


def run(tag):
    import rasterio
    import solweig
    from site_problem import SiteProblem
    p = SiteProblem("kronhuset", "small", (9, 16))
    dem, dsm, cdsm, tdsm = surfaces()
    tmp = Path(tempfile.mkdtemp(prefix="syn_", dir=str(HERE / "tmp")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surf = solweig.SurfaceData.prepare(dsm=dsm, cdsm=cdsm, dem=dem, tdsm=tdsm, pixel_size=1.0)
        weather = p.weather()
        loc = solweig.Location(latitude=p.lat, longitude=p.lon, altitude=p.altitude, utc_offset=p.utc_offset)
        solweig.calculate(surf, weather, loc, output_dir=tmp, outputs=["tmrt", "shadow"])
        sh, tm = [], []
        for w in weather:
            st = w.datetime.strftime("%Y%m%d_%H%M")
            sh.append(rasterio.open(tmp / "shadow" / f"shadow_{st}.tif").read(1))
            tm.append(rasterio.open(tmp / "tmrt" / f"tmrt_{st}.tif").read(1))
    shutil.rmtree(tmp, ignore_errors=True)
    out = HERE / "runs" / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{tag}.npz", shadow=np.stack(sh), tmrt=np.stack(tm),
                        alt=np.array([w.sun_altitude for w in weather]), azi=np.array([w.sun_azimuth for w in weather]),
                        hours=np.array([w.datetime.hour for w in weather]),
                        cdsm_used=np.asarray(surf.cdsm), tdsm_used=np.asarray(surf.tdsm),
                        svf_veg=np.asarray(surf.svf.svf_veg), svf=np.asarray(surf.svf.svf))
    print(json.dumps({"tag": tag, "no_gpu": os.environ.get("SOLWEIG_NO_GPU"), "dispatch": solweig.gpu_dispatch_count()}))


def compare(tags):
    zs = {t: np.load(HERE / "runs" / "synthetic" / f"{t}.npz") for t in tags}
    z0 = zs[tags[0]]
    print("TDSM after preprocessing (NaN = trunk undefined):")
    for name, (kind, r0, c0, rad, top, trunk) in OBJ.items():
        if kind == "disc":
            print(f"  {name}: CDSM {z0['cdsm_used'][r0, c0]:.2f}  TDSM {z0['tdsm_used'][r0, c0]}")
    print("per hour (sun alt > 10 deg), IoU of SOLWEIG shadow (value < 0.5) inside a 60 m box around each object vs analytic")
    print("  bush/low objects: 'trunk=0' convention = crown down to the ground (UMEP bush), 'trunk' = analytic with the given trunk")
    rows = []
    for j, (alt, az, hr) in enumerate(zip(z0["alt"], z0["azi"], z0["hours"])):
        if alt < 10:
            continue
        line = [f"{hr:02d}h alt {alt:4.1f} az {az:5.1f}"]
        for name, (kind, r0, c0, rad, top, trunk) in OBJ.items():
            box = np.zeros((N, N), bool)
            box[max(r0 - 30, 0):r0 + 30, max(c0 - 30, 0):c0 + 30] = True
            exp = analytic(alt, az, name) & box
            exp0 = analytic(alt, az, name, trunk_as_zero=True) & box
            parts = []
            for t, z in zs.items():
                s = (z["shadow"][j] < 0.5) & box
                iou = (s & exp).sum() / max((s | exp).sum(), 1)
                iou0 = (s & exp0).sum() / max((s | exp0).sum(), 1)
                parts.append(f"{t}:{s.sum():4d}px iou {iou:.2f}/{iou0:.2f}")
            line.append(f"{name}[exp {exp.sum()}/{exp0.sum()}] " + " ".join(parts))
            rows.append((hr, name, {t: float(((z["shadow"][j] < 0.5) & box).sum()) for t, z in zs.items()}, int(exp.sum()), int(exp0.sum())))
        print("\n    ".join(line))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--compare", nargs="*")
    a = ap.parse_args()
    if a.run:
        run(a.run)
        sys.stdout.flush()
        os._exit(0)
    compare(a.compare)
