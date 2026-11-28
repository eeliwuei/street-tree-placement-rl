"""F7: is the "cooling outside the tree shadow" seen in the field? (Los Angeles schoolyards, Levinson et al.)

    SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 ${TREE_RL_PY_SOLWEIG:-python3} -I scripts/p3/p3_insitu_spill.py

Background (multisite/flux_decompose.py): in SOLWEIG, 26-45 % of the cooling of a planted tree falls on ground that the
tree does NOT shade, and that part is ground-mediated (less reflected shortwave and less longwave from the shaded
ground next to the receptor). This script asks whether sunlit measurement stops that are close to tree shade are cooler
than SOLWEIG-without-trees predicts, by the amount SOLWEIG-with-trees predicts.

Analysis fixed BEFORE running (2026-11-20):
  Sample: stops whose LiDAR shade class is "sun" AND the authors' class is "unshaded", sun elevation > 20 deg.
  P1 (primary): OLS  obs_Tmrt - sim_notrees_Tmrt = a_school + b * (sim_trees - sim_notrees)_Tmrt.
       b = 1: the simulated out-of-shadow tree effect is fully present in the observations; b = 0: absent.
       SE by cluster bootstrap over transects (school x transect number), 2000 resamples, seed 42.
  P2 (mechanism): the same regression for the upwelling fluxes seen by the down-facing sensors
       (reflected shortwave MB03, ground longwave MB04) against SOLWEIG kup / lup.
  P3 (model-free): observed apparent albedo (MB03 / MB01), MB04 and Tmrt regressed on the tree-shaded fraction of the
       ground in the down-facing sensor's footprint (view-factor weights, sensor height 1.1 m) and in the 2-10 m ring,
       with school and surface-type fixed effects and sun elevation.
  Negative control: downwelling shortwave on the up-facing sensor (MB01) against the same predictors.
Outputs: results/p3/insitu/stops_flux.csv (this script), results/p3/insitu/spill_fit.json (p3_insitu_spill_fit.py).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import CITIES, DOWNLOAD, P3R, P3W  # noqa: E402
from p3_insitu import OBS, SCHOOL, UTC_OFF, met  # noqa: E402
from p3_shade import PSI, TRUNK, shadows  # noqa: E402

OUTS = ["tmrt", "kup", "lup", "kdown", "ldown"]
H_SENSOR = 1.1
COLS = {"kdn_obs": "A_MB01_Pyra_Up_Irr [W/m²]_mean", "ldn_obs": "A_MB02_Pyrg_Up_Irr [W/m²]_mean",
        "kup_obs": "A_MB03_Pyra_Down_Irr [W/m²]_mean", "lup_obs": "A_MB04_Pyrg_Down_Irr [W/m²]_mean",
        "tground_obs": "A_Ground_Temperature [°C]_mean", "ta_obs": "A_Thermistor_Air_Temp [°C]_mean"}
SIDE_K = ["A_MB05_Pyra_Forward_Irr [W/m²]_mean", "A_MB07_Pyra_Back_Irr [W/m²]_mean",
          "A_MB09_Pyra_Left_Irr [W/m²]_mean", "A_MB11_Pyra_Right_Irr [W/m²]_mean"]
SIDE_L = ["A_MB06_Pyrg_Forward_Irr [W/m²]_mean", "A_MB08_Pyrg_Back_Irr [W/m²]_mean",
          "A_MB10_Pyrg_Left_Irr [W/m²]_mean", "A_MB12_Pyrg_Right_Irr [W/m²]_mean"]
RINGS = [(0, 2), (2, 5), (5, 10), (10, 20)]
WIN = 40


def main():
    import rasterio
    import solweig
    from pyproj import Transformer
    from solweig.rustalgos import shadowing
    if shadowing.is_gpu_enabled():
        shadowing.disable_gpu()
    logging.getLogger("solweig").setLevel(logging.ERROR)
    obs = pd.read_csv(DOWNLOAD / "insitu" / "lausd" / "transects.csv", encoding="utf-8-sig")
    obs["t"] = pd.to_datetime(obs.TIMESTAMP)
    out = []
    for sch, site in SCHOOL.items():
        o = obs[obs.School == sch].copy()
        day = str(o.t.dt.date.iloc[0])
        L = np.load(P3W / site / "layers.npz")
        meta = json.loads(str(L["meta"]))
        v = L["valid"].astype(bool)
        rr, cc = np.nonzero(v)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        sl = (slice(r0, r1), slice(c0, c1))
        dtm = L["dtm"][sl].astype(np.float32)
        bh = L["bh"][sl].astype(np.float32)
        chm = L["chm"][sl].astype(np.float32)
        bld = L["bld"][sl].astype(bool)
        lc = np.full(dtm.shape, 1, np.uint8)
        lc[L["lowveg"][sl].astype(bool) | L["canopy"][sl].astype(bool)] = 5
        lc[L["water"][sl].astype(bool)] = 7
        lc[bld] = 2
        M = met(site, day)
        steps = pd.date_range(f"{day} 05:00", f"{day} 19:30", freq="30min")
        Mi = M.reindex(M.index.union(steps)).interpolate("time").loc[steps]
        weather = [solweig.Weather(datetime=s.to_pydatetime(), ta=float(m.ta), rh=float(m.rh),
                                   global_rad=float(max(m.ghi, 0)), ws=float(m.ws), pressure=float(m.p),
                                   timestep_minutes=30.0, measured_diffuse_rad=float(max(m.dhi, 0)))
                   for s, m in Mi.iterrows()]
        loc = solweig.Location(latitude=CITIES[site]["lat"], longitude=CITIES[site]["lon"],
                               altitude=float(np.nanmedian(dtm)), utc_offset=UTC_OFF)
        X, Y = Transformer.from_crs(4326, 32611, always_xy=True).transform(o["C_Longitude [°]_mean"].values,
                                                                          o["C_Latitude [°]_mean"].values)
        pr = (meta["gy1"] - Y).astype(int) - r0
        pc = (X - meta["gx0"]).astype(int) - c0
        sims = {}
        for tag, cd in (("t", chm), ("n", np.zeros_like(chm))):
            tmp = Path(tempfile.mkdtemp(prefix="p3spl_", dir=os.environ.get("TMPDIR", "/tmp")))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    surf = solweig.SurfaceData.prepare(dsm=dtm + bh, dem=dtm.copy(), cdsm=cd.astype(np.float32),
                                                       land_cover=lc, pixel_size=1.0)
                    solweig.calculate(surf, weather, loc, output_dir=tmp, outputs=OUTS)
                for name in OUTS:
                    stack = []
                    for w in weather:
                        with rasterio.open(tmp / name / f"{name}_{w.datetime.strftime('%Y%m%d_%H%M')}.tif") as s:
                            a = s.read(1)
                        stack.append([np.nanmean(a[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]) for i, j in zip(pr, pc)])
                    sims[(tag, name)] = np.array(stack)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            print(sch, tag, "done", flush=True)
        tsec = np.array([(s - steps[0]).total_seconds() for s in steps])
        ts = (o.t - steps[0]).dt.total_seconds().values
        for k in range(len(o)):
            row = o.iloc[k]
            d = dict(school=sch, time=row.t, transect=row["Transect Number"], obs=row[OBS],
                     authors_shade=row.shade_class, surface=row.Classification,
                     sun_el=float(row.solar_elevation_deg), sun_az=float(row.solar_azimuth_deg),
                     gps_disp=row["GPS displacement [m]"])
            for kk, c in COLS.items():
                d[kk] = row[c]
            d["kside_obs"] = float(np.mean([row[c] for c in SIDE_K]))
            d["lside_obs"] = float(np.mean([row[c] for c in SIDE_L]))
            for (tag, name), a in sims.items():
                d[f"{name}_{tag}"] = float(np.interp(ts[k], tsec, a[:, k]))
            az, el = d["sun_az"], d["sun_el"]
            i, j = pr[k], pc[k]
            w = (slice(max(i - WIN, 0), i + WIN + 1), slice(max(j - WIN, 0), j + WIN + 1))
            d["src"] = "low_sun"
            if el > 2:
                b0, _ = shadows(az, el, (dtm + bh)[w])
                cdsm = np.where(chm[w] >= 1, dtm[w] + chm[w], np.nan).astype(np.float32)
                tdsm = np.where(TRUNK * chm[w] >= 1, dtm[w] + TRUNK * chm[w], np.nan).astype(np.float32)
                _, vs = shadows(az, el, (dtm + bh)[w].astype(np.float32), cdsm, tdsm)
                ci, cj = i - w[0].start, j - w[1].start
                bsh = (1 - b0) > 0.5
                tsh = ((1 - vs) * (1 - PSI)) > 0.5
                bshade, tshade = bool(bsh[ci, cj]), bool(tsh[ci, cj])
                d["src"] = "both" if (bshade and tshade) else "building" if bshade else "tree" if tshade else "sun"
                ground = ~bld[w]
                tonly = tsh & ~bsh & ground                       # ground shaded by trees only
                yy, xx = np.mgrid[0:b0.shape[0], 0:b0.shape[1]]
                r = np.hypot(yy - ci, xx - cj)
                for a_, b_ in RINGS:
                    m = (r >= a_) & (r < b_) & ground
                    d[f"tsh_{a_}_{b_}"] = float(tonly[m].mean()) if m.any() else np.nan
                    d[f"bsh_{a_}_{b_}"] = float((bsh & ground)[m].mean()) if m.any() else np.nan
                    d[f"can_{a_}_{b_}"] = float((chm[w] >= 2)[(r >= a_) & (r < b_)].mean())
                wt = H_SENSOR ** 2 / (np.pi * (r ** 2 + H_SENSOR ** 2) ** 2)      # view factor of a ground patch
                wt = wt * ground
                d["tsh_fp"] = float((wt * tonly).sum() / wt.sum())
                d["bsh_fp"] = float((wt * bsh).sum() / wt.sum())
                ii, jj = np.nonzero(tonly)
                d["dist_tsh"] = float(np.hypot(ii - ci, jj - cj).min()) if len(ii) else float(WIN)
            out.append(d)
    d = P3R / "insitu"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(d / "stops_flux.csv", index=False)
    print("wrote", len(out), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
