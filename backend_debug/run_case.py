# -*- coding: utf-8 -*-
"""Run one SOLWEIG base case of a multisite site with explicit backend toggles; save per-hour arrays.

Same inputs as multisite/site_problem.SiteProblem._run_solweig (full met day, base CDSM, TDSM = 0.25 CDSM,
land cover if present), but the solweig call is reproduced here so single components / inputs can be varied.

  cd backend_debug
  python run_case.py --site bilbao_w2 --tag gpu_a            # default (all GPU paths on)
  SOLWEIG_NO_GPU=1 python run_case.py --site bilbao_w2 --tag cpu_a
  python run_case.py --site bilbao_w2 --tag shadowcpu --shadow-gpu 0   # one component off

Output: runs/<site>/<tag>.npz  (tmrt, shadow, kdown, kup, ldown, lup [nt,H,W] float32; svf* grids; hours,
sun alt/azi) and runs/<site>/<tag>.json (toggles, GPU dispatch/fallback counters, timings).
"""
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "multisite"))
(HERE / "tmp").mkdir(exist_ok=True)              # scratch folder for the SOLWEIG output rasters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--tag", required=True)
    for k in ("shadow", "aniso", "gvf", "gvfpre"):
        ap.add_argument(f"--{k}-gpu", type=int, choices=(0, 1), default=None)
    ap.add_argument("--flat-dem", action="store_true", help="DEM := its mean, DSM keeps heights above ground")
    ap.add_argument("--no-lc", action="store_true", help="drop the land cover grid")
    ap.add_argument("--iso", action="store_true", help="isotropic sky")
    ap.add_argument("--f64", action="store_true", help="pass float64 arrays to SurfaceData.prepare")
    ap.add_argument("--tile-size", type=int, default=None)
    ap.add_argument("--hours", type=int, default=None, help="only the first N hours")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--outdir", default=str(HERE / "runs"))
    ap.add_argument("--min-canopy", type=float, default=None, help="remove canopy lower than this (m) from CDSM")
    ap.add_argument("--trunk-ratio", type=float, default=0.25, help="TDSM = ratio * CDSM (site_problem uses 0.25)")
    ap.add_argument("--trunk-floor", type=float, default=None,
                    help="TDSM := max(TDSM, floor) under canopy taller than floor (so no NaN trunk under a valid crown)")
    ap.add_argument("--bush-abs-tdsm", action="store_true",
                    help="pass TDSM as ABSOLUTE heights (tdsm_relative=False): DEM + 0.25*CDSM where that trunk >= 1 m, "
                         "else exactly DEM (explicit trunk at ground = bush) -> no NaN trunk under a crown")
    ap.add_argument("--svf-from", default=None, help="npz from another run: reuse its SVF + shadow matrices")
    a = ap.parse_args()

    import rasterio
    import solweig
    from site_problem import SiteProblem
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, stream=sys.stdout,
                        format="%(name)s %(levelname)s %(message)s")
    logging.getLogger("solweig").setLevel(logging.INFO if a.verbose else logging.ERROR)

    p = SiteProblem(a.site, "small", (9, 16))          # reuses the site's base cache (runs and writes it if missing)
    solweig._ensure_gpu_initialized()
    from solweig.rustalgos import shadowing, pipeline
    tog = {"shadow": (shadowing.enable_gpu, shadowing.disable_gpu),
           "aniso": (pipeline.enable_aniso_gpu, pipeline.disable_aniso_gpu),
           "gvf": (pipeline.enable_gvf_gpu, pipeline.disable_gvf_gpu),
           "gvfpre": (pipeline.enable_gvf_precompute_gpu, pipeline.disable_gvf_precompute_gpu)}
    for k, (on, off) in tog.items():
        v = getattr(a, f"{k}_gpu")
        if v is not None:
            (on if v else off)()
    state = {"shadow_svf": bool(shadowing.is_gpu_enabled()), "aniso": bool(pipeline.is_aniso_gpu_enabled()),
             "gvf": bool(pipeline.is_gvf_gpu_enabled()), "gvfpre": bool(pipeline.is_gvf_precompute_gpu_enabled())}
    solweig.reset_gpu_metrics()

    dt = np.float64 if a.f64 else np.float32
    dsm, dem, cdsm = p.dsm.copy(), p.dem.copy(), p.cdsm.copy()
    if a.flat_dem:
        m = float(dem.mean())
        dsm = dsm - dem + m
        dem = np.full_like(dem, m)
    if a.min_canopy is not None:
        cdsm[cdsm < a.min_canopy] = 0.0
    tdsm = a.trunk_ratio * cdsm
    if a.trunk_floor is not None:
        m = cdsm > a.trunk_floor
        tdsm[m] = np.maximum(tdsm[m], a.trunk_floor)
    kw = {}
    if a.bush_abs_tdsm:
        tr = a.trunk_ratio * cdsm
        tdsm = np.where(tr >= 1.0, dem + tr, dem)
        kw["tdsm_relative"] = False
    if p.land_cover is not None and not a.no_lc:
        kw["land_cover"] = p.land_cover
    out = Path(a.outdir) / a.site
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="bd_", dir=str(HERE / "tmp")))
    t0 = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            surface = solweig.SurfaceData.prepare(dsm=dsm.astype(dt), cdsm=cdsm.astype(dt), dem=dem.astype(dt),
                                                  tdsm=tdsm.astype(dt), pixel_size=float(p.pix), **kw)
            t_prep = time.time() - t0
            if a.svf_from:
                z = np.load(a.svf_from)
                from solweig.models.precomputed import SvfArrays
                fields = {k[4:]: z[k] for k in z.files if k.startswith("svf_") and k != "svf_from"}
                for name, arr in fields.items():
                    setattr(surface.svf, name, arr.astype(getattr(surface.svf, name).dtype))
                sm = surface.shadow_matrices
                sm._shmat_u8 = z["shmat_u8"]; sm._vegshmat_u8 = z["vegshmat_u8"]; sm._vbshmat_u8 = z["vbshmat_u8"]
            weather = p.weather() if a.hours is None else p.weather()[:a.hours]
            loc = solweig.Location(latitude=p.lat, longitude=p.lon, altitude=p.altitude, utc_offset=p.utc_offset)
            outs = ["tmrt", "shadow", "kdown", "kup", "ldown", "lup"]
            kwc = {}
            if a.iso:
                kwc["use_anisotropic_sky"] = False
            if a.tile_size:
                kwc["tile_size"] = a.tile_size
            solweig.calculate(surface, weather, loc, output_dir=tmp, outputs=outs, **kwc)
            t_calc = time.time() - t0 - t_prep
            res = {k: [] for k in outs}
            for w in weather:
                stamp = w.datetime.strftime("%Y%m%d_%H%M")
                for k in outs:
                    with rasterio.open(tmp / k / f"{k}_{stamp}.tif") as s:
                        res[k].append(s.read(1))
        sv = surface.svf
        svf = {f"svf_{n}": np.asarray(getattr(sv, n)) for n in sv.__dataclass_fields__
               if isinstance(getattr(sv, n), np.ndarray)}
        sm = surface.shadow_matrices
        np.savez_compressed(out / f"{a.tag}.npz", **{k: np.stack(v).astype(np.float32) for k, v in res.items()},
                            **svf, shmat_u8=np.asarray(sm._shmat_u8), vegshmat_u8=np.asarray(sm._vegshmat_u8),
                            vbshmat_u8=np.asarray(sm._vbshmat_u8),
                            wall_height=np.asarray(surface.wall_height), wall_aspect=np.asarray(surface.wall_aspect),
                            dsm_used=np.asarray(surface.dsm), dem_used=np.asarray(surface.dem),
                            hours=np.array([w.datetime.hour for w in weather]),
                            sun_alt=np.array([w.sun_altitude for w in weather]),
                            sun_azi=np.array([w.sun_azimuth for w in weather]))
        info = {"site": a.site, "tag": a.tag, "args": vars(a), "no_gpu_env": os.environ.get("SOLWEIG_NO_GPU"),
                "gpu_state": state, "gpu_dispatch": solweig.gpu_dispatch_count(),
                "gpu_fallback": solweig.gpu_fallback_count(), "gpu_limits": solweig.get_gpu_limits(),
                "t_prepare": t_prep, "t_calc": t_calc, "pid": os.getpid(),
                "tmrt_mean_areaA_window": float(np.stack(res["tmrt"])[p.r_range].astype(np.float64).mean(0)[p.area_A].mean())}
        (out / f"{a.tag}.json").write_text(json.dumps(info, indent=1, default=str))
        print(json.dumps(info, default=str), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
