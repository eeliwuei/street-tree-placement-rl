# -*- coding: utf-8 -*-
"""Multi-site generalisation of treeplanter/tp_problem.TPProblem (GPL-3.0, like the module it builds on).

A site = DSM, DEM, CDSM (1 m grid) + one day of weather + location + optional water / land cover.
`SiteProblem` subclasses TPProblem and only replaces the site-specific parts (rasters, weather,
planting mask, SOLWEIG call, evaluation areas); the TreePlanter objective, the candidate rules
(building / canopy setback by erosion, 5 % edge buffer, spacing) and the greedy are reused unchanged.
The existing module, its cache and its results are not modified (Järntorget reads the same cache file).

    from site_problem import SiteProblem, SITES
    p = SiteProblem("athens", tree="small", hours=(9, 16))
    p.objective(positions)            # cheap TreePlanter objective
    p.check(positions)                # full SOLWEIG rerun -> cool_A, cool_B (K, positive = cooler)

Evaluation areas (fixed, declared before any experiment was run):
  A "all ground"     = every non-building cell of the raster, (DSM - DEM) < 2 m.
  B "plantable zone" = candidate cells (p.candidate_mask) dilated by a disc of the canopy radius
                       (Euclidean distance <= dia / 2), intersected with A.
                       Järntorget: ground cells inside the published planting_area.shp (as before).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "treeplanter"))

from tree_rl_paths import data_path, resolve  # noqa: E402

from tp_problem import TPProblem, TREE_SIZES, DATA_DIR as JARN_DIR, CACHE_DIR as JARN_CACHE, read_raster  # noqa: E402
from tp_baselines import greedy  # noqa: E402,F401  (re-exported)

DEMO = data_path("solweig_demos", "data")
SITE_DIR = data_path("multisite", "sites")       # prepared 1 m rasters per site (written once)
# Physics mode. solweig 0.1.0b103's GPU shadow kernel ignores existing vegetation whose trunk height is < 1 m
# (canopy 1-4 m tall): no shadow, no sky blocking (see ../backend_debug/REPORT.md). MS_SOLWEIG_MODE=fix runs the
# shadow/SVF kernel on the CPU and keeps the other kernels on the GPU, which is bit-identical to full CPU mode
# (SOLWEIG_NO_GPU=1). Results and base caches of the corrected mode go to separate folders so the two never mix.
MODE_FIX = os.environ.get("MS_SOLWEIG_MODE") == "fix" or bool(os.environ.get("SOLWEIG_NO_GPU"))
# Leaf season (found by checking the simulator's shadow output, nodes_shadow_diag.py):
# solweig decides leaf-on/leaf-off from the day of year with northern-hemisphere dates (leaf-on only between day 97
# and day 300). The southern-hemisphere sites are simulated on a January day (their summer, "met_month": 1), so the
# simulator treated ALL their trees as leafless: 50 % of the direct sun passed through every canopy (shadow value 0.5
# instead of 0.03). MS_LEAF_ON=1 (with the corrected shadow mode) passes conifer=True (= always leaf-on) for those
# sites. July sites are unchanged. Results/caches of this mode go to *_fix2 so they never mix with the old ones;
# for July sites the *_fix2 entries are symlinks to *_fix.
LEAF_ON = MODE_FIX and os.environ.get("MS_LEAF_ON") == "1"
TAG = "_fix2" if LEAF_ON else ("_fix" if MODE_FIX else "")
CACHE = data_path("multisite", "cache" + TAG)   # base SOLWEIG runs of the new sites
RUNS = data_path("multisite", "runs" + TAG)   # experiment results

# Bilbao windows. Rule (applied to the 100 non-overlapping 300 m tiles of the demo bbox
# [499600, 4794000, 502600, 4797000], statistics on the native 2.5 m / 5 m rasters): building fraction
# (BDSM >= 2 m) between 0.25 and 0.50, DEM minimum >= 3 m (keeps the river out; there is no land cover),
# DEM relief <= 15 m. Exactly two tiles pass. (xmin, ymin, xmax, ymax) in EPSG:25830:
BILBAO_WINDOWS = {"bilbao_w1": (499600, 4795500, 499900, 4795800),
                  "bilbao_w2": (501100, 4796400, 501400, 4796700)}

SITES = {
    "jarntorget": dict(kind="jarntorget", label="Järntorget, Gothenburg (TreePlanter test data)",
                       met="umep", day="1983-06-22", utc_offset=1, altitude=5.0),
    "kronhuset": dict(kind="kronhuset", label="Kronhuset, Gothenburg (solweig demo)",
                      met="umep", met_file=DEMO / "Goteborg_SWEREF99_1200" / "gbg19970606_2015a.txt",
                      day="1997-06-06", utc_offset=1, altitude=5.0),
    "athens": dict(kind="athens", label="Athens, Kypseli (solweig demo)",
                   met="epw", met_file=DEMO / "athens" / "athens_2023.epw"),
    "bilbao_w1": dict(kind="bilbao", label="Bilbao window 1 (solweig demo, resampled to 1 m)",
                      met="epw", met_file=DEMO / "bilbao" / "bilbao_2021.epw"),
    "bilbao_w2": dict(kind="bilbao", label="Bilbao window 2 (solweig demo, resampled to 1 m)",
                      met="epw", met_file=DEMO / "bilbao" / "bilbao_2021.epw"),
}

# Generated sites (written by gen_bilbao_tiles.py / the city generators): generated_sites.json maps
# name -> {"kind": "bilbao", "window": [xmin, ymin, xmax, ymax], "met_file": <path relative to the data root>}
#      or {"kind": "prepared", "met_file": ...}  (DSM/DEM/CDSM.tif + site.json already in sites/<name>/)
# generated_sites_global.json (globalgen/, 46 cities from global open data) uses the same schema plus "met_month":
# the summer month of the city's hemisphere (7 north, 1 south). Sites without it keep the July rule.
for _GEN in (HERE / "generated_sites.json", HERE / "generated_sites_global.json",
             HERE / "generated_sites_global_v3.json"):   # v3 (g3_*): corrected canopy + noplant.tif
    if not _GEN.exists():
        continue
    for _n, _d in json.loads(_GEN.read_text(encoding="utf-8")).items():
        if _n in SITES:
            continue
        SITES[_n] = dict(kind=_d["kind"], label=_d.get("label", _n), met="epw", met_file=resolve(_d["met_file"]),
                         month=int(_d.get("met_month", 7)))
        if _d["kind"] == "bilbao":
            BILBAO_WINDOWS[_n] = tuple(_d["window"])


# --------------------------------------------------------------------------------------
# weather helpers
# --------------------------------------------------------------------------------------
def epw_header(path):
    """(lat, lon, utc_offset, elevation) from the LOCATION line of an EPW file."""
    with open(path, encoding="utf-8", errors="replace") as f:
        h = f.readline().strip().split(",")
    return float(h[6]), float(h[7]), float(h[8]), float(h[9])


def epw_pick_day(path, month=7):
    """Rule: the day of `month` with the largest daily sum of global horizontal radiation (EPW field 14).
    Returns (year, month, day, GHI sum in Wh/m2, daily maximum air temperature)."""
    days = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for r in csv.reader(f):
            if len(r) > 20 and r[0].strip().isdigit() and int(r[1]) == month:
                days.setdefault((int(r[0]), int(r[1]), int(r[2])), []).append((float(r[13]), float(r[6])))
    best = max(days.items(), key=lambda kv: (sum(v[0] for v in kv[1]), -kv[0][2]))
    (y, m, d), v = best
    return y, m, d, float(sum(x[0] for x in v)), float(max(x[1] for x in v))


# --------------------------------------------------------------------------------------
# site preparation (writes DSM.tif / DEM.tif / CDSM.tif on a 1 m grid into sites/<name>/)
# --------------------------------------------------------------------------------------
def _write(path, arr, transform, crs):
    import rasterio
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform) as dst:
        dst.write(arr.astype(np.float32), 1)


def _read_gpkg_polygons(path):
    """Polygons + 'height' attribute of the single feature table of a GeoPackage (sqlite3 + shapely)."""
    from shapely import wkb
    con = sqlite3.connect(str(path))
    table, = con.execute("select table_name from gpkg_contents where data_type='features'").fetchone()
    geomcol, = con.execute("select column_name from gpkg_geometry_columns where table_name=?", (table,)).fetchone()
    out = []
    for blob, height in con.execute(f'select "{geomcol}", height from "{table}"'):
        flags = blob[3]
        env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
        out.append((wkb.loads(bytes(blob[8 + env:])), height))
    con.close()
    return out


def prepare_site(name, force=False):
    """Create sites/<name>/ (idempotent) and return the folder. Järntorget uses the published folder."""
    spec = SITES[name]
    if spec["kind"] == "jarntorget":
        return JARN_DIR
    import rasterio
    from rasterio import features
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    out = SITE_DIR / name
    if (out / "site.json").exists() and not force:
        return out
    notes = {}
    if spec["kind"] == "prepared":
        raise FileNotFoundError(f"prepared site {name}: {out / 'site.json'} is missing")
    if spec["kind"] == "kronhuset":
        src = DEMO / "Goteborg_SWEREF99_1200"
        dsm, tr, crs = read_raster(src / "DSM_KRbig.tif")
        dem, _, _ = read_raster(src / "DEM_KRbig.tif")
        cdsm, _, _ = read_raster(src / "CDSM_KRbig.tif")
        lc, _, _ = read_raster(src / "landcover.tif")
        _write(out / "landcover.tif", lc, tr, crs)             # UMEP classes: 1 paved 2 building 5 grass 7 water
        _write(out / "water.tif", (lc == 7).astype(float), tr, crs)
        notes["water_cells"] = int((lc == 7).sum())
    elif spec["kind"] == "athens":
        src = DEMO / "athens"
        dsm, tr, crs = read_raster(src / "DSM.tif")
        dem, _, _ = read_raster(src / "DEM.tif")
        polys = _read_gpkg_polygons(src / "trees.gpkg")
        # canopy height = 'height' attribute of each polygon (all 6 polygons have it), crown = the polygon
        # itself (cell centre inside), overlaps -> the last polygon in ascending height order (= max).
        polys = sorted(polys, key=lambda t: t[1])
        cdsm = features.rasterize([(g, float(h)) for g, h in polys], out_shape=dsm.shape, transform=tr,
                                  fill=0.0, all_touched=False, dtype="float32").astype(np.float64)
        notes["tree_polygons"] = len(polys)
        notes["tree_heights"] = [float(h) for _, h in polys]
        notes["canopy_cells"] = int((cdsm > 0).sum())
        notes["canopy_cells_on_dsm_objects"] = int(((cdsm > 0) & ((dsm - dem) >= 2)).sum())
    elif spec["kind"] == "bilbao":
        src = DEMO / "bilbao"
        x0, y0, x1, y1 = BILBAO_WINDOWS[name]
        n_r, n_c = int(y1 - y0), int(x1 - x0)
        tr = from_origin(x0, y1, 1.0, 1.0)
        arrs = {}
        for key, fn, rs in (("bdsm", "BDSM.tif", Resampling.nearest), ("cdsm", "CDSM.tif", Resampling.nearest),
                            ("dem", "DEM.tif", Resampling.bilinear)):
            with rasterio.open(src / fn) as s:
                crs = s.crs
                dst = np.zeros((n_r, n_c), dtype=np.float32)
                reproject(source=rasterio.band(s, 1), destination=dst, src_transform=s.transform, src_crs=s.crs,
                          dst_transform=tr, dst_crs=s.crs, resampling=rs)
                arrs[key] = dst.astype(np.float64)
        dem = arrs["dem"]
        dsm = dem + np.maximum(arrs["bdsm"], 0.0)              # BDSM = building height above ground
        cdsm = np.maximum(arrs["cdsm"], 0.0)
        notes["window_epsg25830"] = [x0, y0, x1, y1]
        notes["resampling"] = "BDSM, CDSM nearest (2.5 m -> 1 m); DEM bilinear (5 m -> 1 m); DSM = DEM + BDSM"
    else:
        raise KeyError(name)
    cdsm[~np.isfinite(cdsm)] = 0.0
    _write(out / "DSM.tif", dsm, tr, crs)
    _write(out / "DEM.tif", dem, tr, crs)
    _write(out / "CDSM.tif", cdsm, tr, crs)
    notes.update(shape=list(dsm.shape), building_fraction=float(((dsm - dem) >= 2).mean()),
                 canopy_fraction=float((cdsm > 0).mean()))
    (out / "site.json").write_text(json.dumps(notes, indent=1), encoding="utf-8")
    return out


# --------------------------------------------------------------------------------------
# the problem
# --------------------------------------------------------------------------------------
class SiteProblem(TPProblem):
    def __init__(self, site="jarntorget", tree="small", hours=(9, 16), verbose=False):
        self.site = site
        self.spec = SITES[site]
        self._base_mem = None
        self._weather_mem = None
        self.is_jarntorget = self.spec["kind"] == "jarntorget"
        data_dir = prepare_site(site)
        self.site_notes = {}
        if not self.is_jarntorget:
            self.site_notes = json.loads((data_dir / "site.json").read_text(encoding="utf-8"))
        self.land_cover = None
        self.water_full = None
        if (data_dir / "landcover.tif").exists():
            self.land_cover = read_raster(data_dir / "landcover.tif")[0].astype(np.int32)
        if (data_dir / "water.tif").exists():
            self.water_full = read_raster(data_dir / "water.tif")[0] > 0
        # noplant.tif (g3_* sites): cells that may already hold canopy or a small structure the maps miss.
        # Only trunk positions are excluded (see _apply_noplant); shade is still counted over all ground.
        self.noplant_full = (read_raster(data_dir / "noplant.tif")[0] > 0
                             if (data_dir / "noplant.tif").exists() else None)
        if self.spec["met"] == "epw":
            _, _, tz, elev = epw_header(self.spec["met_file"])
            _month = self.spec.get("month", 7)
            y, m, d, ghi, tmax = epw_pick_day(self.spec["met_file"], month=_month)
            self.day = f"{y:04d}-{m:02d}-{d:02d}"
            self.day_rule = (f"{'July' if _month == 7 else 'Month %d' % _month} day with the largest daily global horizontal radiation in the EPW "
                             f"({ghi:.0f} Wh/m2, Tmax {tmax:.1f} C)")
            utc, alt = tz, elev
        else:
            self.day, self.day_rule = self.spec["day"], "the single day of the provided UMEP met file"
            utc, alt = self.spec["utc_offset"], self.spec["altitude"]
        kw = dict(tree=tree, hours=hours, data_dir=data_dir, cache_dir=JARN_CACHE if (self.is_jarntorget and not MODE_FIX) else CACHE,
                  utc_offset=utc, altitude=alt, verbose=verbose)
        if os.environ.get("MS_TREE_GROUND") is not None:
            # Shadow kernel K of the cheap objective: the TreePlanter wrapper builds it on a flat DSM of ones while the
            # tree heights are metres above 0, so the kernel's tree is 1 m too low and its shadow is ~1 cell off the
            # simulator's (nodes_shadow_diag.py). MS_TREE_GROUND=0 builds K with the intended geometry. Opt-in; the
            # TreePlanter greedy baseline keeps the original kernel.
            kw["tree_ground_offset"] = float(os.environ["MS_TREE_GROUND"])
        super().__init__(**kw)
        if np.isnan(self.tmrt_1d).any():
            # no existing-vegetation shade at some time step: fall back to building shade for those steps
            t1d = []
            for j in range(self.nt):
                m = self.ground_full & (self.shadow_full[j] > 0) & (self.shadow_full[j] < 1)
                if not m.any():
                    m = self.ground_full & (self.shadow_full[j] == 0)
                t1d.append(float(np.nanmean(self.tmrt_full[j][m])))
            super().__init__(tmrt_shade=t1d, **kw)
            self.tmrt_shade_source = "surrogate; building shade used at steps without vegetation shade"
        # ---- fixed evaluation areas -----------------------------------------------------
        self.area_A = self.ground_full.copy()
        if self.is_jarntorget:
            self.area_B = (self.polygon_mask == 1) & self.ground_full
        else:
            rad = self.dia / 2.0 / self.pix
            n = int(np.ceil(rad))
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            disc = (yy ** 2 + xx ** 2) <= rad ** 2
            self.area_B = ndimage.binary_dilation(self.candidate_mask, structure=disc) & self.ground_full
        rr = self.r_range
        self._tbase_mean = self._base_mem["tmrt"][rr].astype(np.float64).mean(axis=0)
        self.cand_list = np.argwhere(self.candidate_mask)
        if self.noplant_full is not None:
            self._apply_noplant()

    def _apply_noplant(self):
        """noplant.tif: remove cells from the candidate trunk positions ONLY. The objective (which ground counts
        as shaded, G / S / Tts) is untouched - putting the mask into the planting area would change the problem
        itself. Same logic as globalgen/canopy_fix/noplant_patch.restrict."""
        nm = self.noplant_full[self.clip_rows[0]:self.clip_rows[1], self.clip_cols[0]:self.clip_cols[1]]
        self.cand_greedy = self.cand_greedy & ~nm
        self.cand = self.cand & ~nm
        res_y, res_x = np.where(self.cand)
        self.pos = np.zeros((len(res_y), 6))
        self.pos[:, 0] = np.arange(1, len(res_y) + 1)
        self.pos[:, 1], self.pos[:, 2] = res_x, res_y
        self.pos[:, 3] = self.sum_tmrt_tsh[res_y, res_x]
        self.pos[:, 4] = self.sum_tmrt[res_y, res_x]
        self.pos[:, 5] = 1
        self.pos_m = np.zeros((self.rows, self.cols), dtype=int)
        self.pos_m[res_y, res_x] = np.arange(1, len(res_y) + 1)
        rad = self.dia / 2.0 / self.pix
        n = int(np.ceil(rad))
        yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
        disc = (yy ** 2 + xx ** 2) <= rad ** 2
        self.area_B = ndimage.binary_dilation(self.candidate_mask, structure=disc) & self.ground_full
        self.cand_list = np.argwhere(self.candidate_mask)

    # ------------------------------------------------------------------ site-specific parts
    def _rasterize_planting_area(self):
        if self.is_jarntorget:
            return super()._rasterize_planting_area()
        m = np.ones((self.rows_full, self.cols_full))
        if self.water_full is not None:
            m[self.water_full] = 0.0                      # no planting on water
        return m

    def weather(self):
        import solweig
        if self._weather_mem is None:
            if self.spec["met"] == "epw":
                w = solweig.Weather.from_epw(self.spec["met_file"], start=self.day, end=self.day)
            elif self.is_jarntorget:
                w = solweig.Weather.from_umep_met(self.data_dir / "metfile.txt")
            else:
                w = solweig.Weather.from_umep_met(self.spec["met_file"])
            self._weather_mem = list(w)
        return self._weather_mem

    def _run_solweig(self, cdsm, tdsm, n_steps=None):
        """Same call as TPProblem._run_solweig, with the site's weather and (if present) land cover.
        n_steps: only the first n_steps hours of the day are simulated (the model is causal, so the hours
        of the window are unchanged as long as they are included; verified by sanity_checks.py)."""
        import logging
        import warnings
        import rasterio
        import solweig
        logging.getLogger("solweig").setLevel(logging.INFO if self.verbose else logging.ERROR)
        if MODE_FIX:
            from solweig.rustalgos import shadowing
            if shadowing.is_gpu_enabled():
                shadowing.disable_gpu()                    # shadow + SVF on the CPU (correct for low vegetation)
        tmp = Path(tempfile.mkdtemp(prefix="ms_solweig_"))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = {}
                if self.land_cover is not None:
                    kw["land_cover"] = self.land_cover
                surface = solweig.SurfaceData.prepare(
                    dsm=self.dsm.astype(np.float32), cdsm=cdsm.astype(np.float32),
                    dem=self.dem.astype(np.float32), tdsm=tdsm.astype(np.float32), pixel_size=float(self.pix), **kw)
                weather = self.weather() if n_steps is None else self.weather()[:n_steps]
                loc = solweig.Location(latitude=self.lat, longitude=self.lon, altitude=self.altitude,
                                       utc_offset=self.utc_offset)
                ckw = {"conifer": True} if (LEAF_ON and int(self.spec.get("month", 7)) != 7) else {}
                solweig.calculate(surface, weather, loc, output_dir=tmp, outputs=["tmrt", "shadow"], **ckw)
                tm, sh = [], []
                for w in weather:
                    stamp = w.datetime.strftime("%Y%m%d_%H%M")
                    with rasterio.open(tmp / "tmrt" / f"tmrt_{stamp}.tif") as s:
                        tm.append(s.read(1))
                    with rasterio.open(tmp / "shadow" / f"shadow_{stamp}.tif") as s:
                        sh.append(s.read(1))
            alt = np.array([w.sun_altitude for w in weather])
            azi = np.array([w.sun_azimuth for w in weather])
            hours = np.array([w.datetime.hour for w in weather])
            return np.stack(tm), np.stack(sh), alt, azi, hours
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def base_run(self):
        if self._base_mem is not None:
            return self._base_mem
        if self.is_jarntorget:
            self._base_mem = super().base_run()            # same key -> the existing cache file is reused
            return self._base_mem
        import solweig
        lc = b"" if self.land_cover is None else self.land_cover.tobytes()
        key = hashlib.sha1(json.dumps([
            getattr(solweig, "__version__", "?"), self.site, self.day, self.lat, self.lon, self.altitude,
            self.utc_offset,
            hashlib.sha1(self.dsm.tobytes() + self.dem.tobytes() + self.cdsm.tobytes() + lc).hexdigest(),
            hashlib.sha1(Path(self.spec["met_file"]).read_bytes()).hexdigest()]).encode()).hexdigest()[:12]
        f = self.cache_dir / f"base_{self.site}_{key}.npz"
        if not f.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tm, sh, alt, azi, hours = self._run_solweig(self.cdsm, 0.25 * self.cdsm)
            tmpf = f.with_suffix(f".{np.random.default_rng().integers(1 << 30)}.tmp.npz")
            np.savez_compressed(tmpf, tmrt=tm, shadow=sh, sun_alt=alt, sun_azi=azi, hours=hours)
            tmpf.replace(f)                                # atomic: safe with parallel workers
        z = np.load(f)
        self._base_mem = {k: z[k] for k in z.files}
        return self._base_mem

    # ------------------------------------------------------------------ full-physics evaluation
    def check(self, positions, full_day=False):
        """Insert the trees, rerun SOLWEIG, return the cooling on BOTH fixed areas.

        cool_A / cool_B = (base - with trees) of the window-mean Tmrt, averaged over the area [K],
        positive = cooler. 'objective' is the cheap TreePlanter objective of the same design."""
        positions = [tuple(int(v) for v in p) for p in positions]
        cdsm_new, tdsm_new, canopy = self.planted_cdsm(positions)
        tm, _sh, *_ = self._run_solweig(cdsm_new, tdsm_new, None if full_day else self.r_range[-1] + 1)
        d = self._tbase_mean - tm[self.r_range].astype(np.float64).mean(axis=0)
        return {"cool_A": float(d[self.area_A].mean()), "cool_B": float(d[self.area_B].mean()),
                "objective": self.objective(positions), "canopy_cells": int(canopy.sum())}

    # ------------------------------------------------------------------ feasibility helpers
    def spacing_ok(self, positions, i=None):
        """Hill-climber spacing rule (pairwise Euclidean distance >= canopy diameter); if i is given only
        tree i is tested against the others."""
        p = np.asarray(positions, dtype=float).reshape(-1, 2)
        if i is not None:
            d = np.hypot(p[:, 0] - p[i, 0], p[:, 1] - p[i, 1])
            d[i] = np.inf
            return bool((d >= self.dia).all())
        d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        d[np.diag_indices(len(p))] = np.inf
        return bool((d >= self.dia).all())

    def random_design(self, n_trees, rng, max_tries=200):
        """Sequential random feasible design (hill-climber rule): candidates are drawn uniformly one at a
        time and kept if >= one canopy diameter from all trees already kept. None if it does not fit."""
        for _ in range(max_tries):
            pos = []
            for k in rng.permutation(len(self.cand_list)):
                c = self.cand_list[k]
                if all(np.hypot(c[0] - q[0], c[1] - q[1]) >= self.dia for q in pos):
                    pos.append((int(c[0]), int(c[1])))
                    if len(pos) == n_trees:
                        return pos
        return None

    def site_info(self):
        t = self._tbase_mean
        w = self.weather()
        info = self.info()
        info.update({
            "site": self.site, "label": self.spec["label"], "shape": [self.rows_full, self.cols_full],
            "pixel_m": self.pix, "day": self.day, "day_rule": self.day_rule, "utc_offset": self.utc_offset,
            "altitude": self.altitude,
            "ghi_daily_sum_Wh_m2": float(sum(x.global_rad for x in w)), "ta_max": float(max(x.ta for x in w)),
            "building_fraction": float((~self.ground_full).mean()),
            "existing_canopy_fraction": float((self.cdsm > 0).mean()),
            "water_cells": int(self.water_full.sum()) if self.water_full is not None else 0,
            "n_candidates": int(self.candidate_mask.sum()),
            "area_A_cells": int(self.area_A.sum()), "area_B_cells": int(self.area_B.sum()),
            "base_tmrt_window_mean_A": float(t[self.area_A].mean()),
            "base_tmrt_window_mean_B": float(t[self.area_B].mean()),
            "site_notes": self.site_notes,
        })
        return info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the set-up of one site as JSON")
    ap.add_argument("--site", default="jarntorget", choices=list(SITES))
    ap.add_argument("--tree", default="small", choices=list(TREE_SIZES))
    ap.add_argument("--hours", type=int, nargs=2, default=(9, 16))
    a = ap.parse_args()
    print(json.dumps(SiteProblem(a.site, a.tree, tuple(a.hours)).site_info(), indent=1, default=str))
