# -*- coding: utf-8 -*-
"""Shared by E1/E2/E3: run SOLWEIG under a given physics setting and return the 09-16 window-mean fields.

The call is identical to site_problem.SiteProblem._run_solweig, with these settings made variable:
  trans      canopy shortwave transmissivity (default 0.03, Tree_settings.Transmissivity of load_physics)
  aniso      anisotropic sky (solweig 0.1.0b103 default True, used in training)
  lc         pass a land cover grid (if the site has no landcover.tif: synthetic grid with buildings=2 /
             water=7 / everything else=0, the default paving)
  ground     UMEP 2026a ground temperature scheme + solid-angle outgoing longwave (used with lc; its control
             is LC, not V0; full-day weather)
  trunk_frac trunk height of new trees = trunk_frac x tree height (default small 2/5 m, large 3/12 m;
             existing trees keep 25 %)
Under every setting the no-new-tree baseline is recomputed with the same setting; cooling = baseline - planted.
Must run with SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 (same as training)."""
import json
import logging
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402,F401

sys.path.insert(0, str(ROOT / "multisite"))
from site_problem import SiteProblem, LEAF_ON, MODE_FIX  # noqa: E402

VARIANTS = {
    "V0": {},
    "T01": {"trans": 0.01},
    "T05": {"trans": 0.05},
    "T15": {"trans": 0.15},
    "ISO": {"aniso": False},
    "LC": {"lc": True},
    "GS": {"lc": True, "ground": True},
    "TRK50": {"trunk_frac": 0.5},
}
assert MODE_FIX and LEAF_ON, "requires SOLWEIG_NO_GPU=1 MS_LEAF_ON=1"


def load_problem(site, tree):
    return SiteProblem(site, tree, (9, 16))


def synth_land_cover(p):
    lc = np.zeros(p.dsm.shape, dtype=np.int32)          # 0 = Cobble_stone, the default ground without land cover
    lc[~p.ground_full] = 2
    if p.water_full is not None:
        lc[p.water_full] = 7
    return lc


def fields(p, positions, var, outputs=("tmrt",)):
    """positions=None -> no-new-tree baseline. Returns {output name: window-mean field}, plus 'shadow_steps'
    (shadow at every step of the window) and 'canopy' (new-tree canopy cells)."""
    import rasterio
    import solweig
    from solweig.rustalgos import shadowing
    if shadowing.is_gpu_enabled():
        shadowing.disable_gpu()
    logging.getLogger("solweig").setLevel(logging.ERROR)
    if positions is None:
        cdsm, tdsm, canopy = p.cdsm, 0.25 * p.cdsm, np.zeros(p.dsm.shape, bool)
    else:
        old = p.trunk
        if var.get("trunk_frac"):
            p.trunk = float(var["trunk_frac"]) * p.height
        try:
            cdsm, tdsm, canopy = p.planted_cdsm([tuple(int(v) for v in q) for q in positions])
        finally:
            p.trunk = old
    outs = sorted(set(outputs) | {"tmrt", "shadow"})
    n_steps = p.r_range[-1] + 1
    tmp = Path(tempfile.mkdtemp(prefix="e123_"))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kw = {}
            if var.get("lc"):
                kw["land_cover"] = p.land_cover if p.land_cover is not None else synth_land_cover(p)
            elif p.land_cover is not None:
                kw["land_cover"] = p.land_cover
            surface = solweig.SurfaceData.prepare(
                dsm=p.dsm.astype(np.float32), cdsm=cdsm.astype(np.float32), dem=p.dem.astype(np.float32),
                tdsm=tdsm.astype(np.float32), pixel_size=float(p.pix), **kw)
            # the ground scheme is spun up with full-day weather; window index r_range unchanged
            weather = p.weather() if var.get("ground") else p.weather()[:n_steps]
            loc = solweig.Location(latitude=p.lat, longitude=p.lon, altitude=p.altitude, utc_offset=p.utc_offset)
            ckw = {"conifer": True} if (LEAF_ON and int(p.spec.get("month", 7)) != 7) else {}
            if "trans" in var:
                ph = solweig.load_physics()
                ph.Tree_settings.Value.Transmissivity = float(var["trans"])
                ckw["physics"] = ph
            if "aniso" in var:
                ckw["use_anisotropic_sky"] = bool(var["aniso"])
            if var.get("ground"):
                ckw["use_ground_scheme"] = True
                ckw["use_outgoing_longwave"] = True
            solweig.calculate(surface, weather, loc, output_dir=tmp, outputs=outs, **ckw)
            res, sh = {}, []
            for o in outs:
                acc = []
                for j in p.r_range:
                    stamp = weather[j].datetime.strftime("%Y%m%d_%H%M")
                    with rasterio.open(tmp / o / f"{o}_{stamp}.tif") as s:
                        acc.append(s.read(1).astype(np.float64))
                if o == "shadow":
                    sh = np.stack(acc)
                res[o] = np.mean(acc, axis=0)
            res["shadow_steps"] = sh
            res["canopy"] = canopy
            return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cool_A(p, base, des):
    d = base["tmrt"] - des["tmrt"]
    return float(d[p.area_A].mean())


def decompose(p, base, des, comps=("kdown", "kup", "ldown", "lup")):
    """E2: split the area-mean cooling cool_A into non-overlapping regions whose contributions sum to cool_A.
    Regions: canopy = directly under new canopy; shade = shaded by new trees in at least one window step
    (shadow value drops by > 0.05) and not under canopy; the rest by distance to (canopy U new shade):
    near (<= 3 m) / mid (3-10 m) / far (> 10 m).
    Each region also gets the contribution of every radiation component (baseline - planted, W/m2,
    likewise normalised by the number of area_A cells)."""
    from scipy import ndimage
    A = p.area_A
    nA = A.sum()
    canopy = des["canopy"] & A
    newsh = ((base["shadow_steps"] - des["shadow_steps"]) > 0.05).any(axis=0) & A & ~canopy
    touched = canopy | newsh
    dist = ndimage.distance_transform_edt(~(des["canopy"] | newsh)) * float(p.pix)
    rest = A & ~touched
    regions = {"canopy": canopy, "shade": newsh, "near": rest & (dist <= 3), "mid": rest & (dist > 3) & (dist <= 10),
               "far": rest & (dist > 10)}
    d = base["tmrt"] - des["tmrt"]
    out = {"cool_A": float(d[A].mean())}
    for k, m in regions.items():
        r = {"n": int(m.sum()), "tmrt": float(d[m].sum() / nA)}
        for c in comps:
            if c in base:
                r[c] = float((base[c] - des[c])[m].sum() / nA)
        out[k] = r
    return out
