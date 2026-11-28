"""F6: observed vs SOLWEIG Tmrt in sun, building shade and tree shade at three Los Angeles schoolyards.

    SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 ${TREE_RL_PY_SOLWEIG:-python3} -I scripts/p3/p3_insitu.py

Observations: Levinson et al., "Influence of land cover and shade on the thermal environments of schoolyards in Los
Angeles", Zenodo 10.5281/zenodo.23433299 (CC BY 4.0): mobile cart with six-directional pyranometers and pyrgeometers,
1-minute stops with GPS, solar position and the authors' shade class; column "A_Solar_Adjusted_MRT [C]_mean".
Surface: 1 m layers from USGS 3DEP CA_LosAngeles_1_B23 (2023) + NAIP + OSM (p3_ept / p3_naip / p3_layers, sites
lausd_he / lausd_be / lausd_se). Weather: Open-Meteo historical archive (hourly, ERA5-based, CC BY 4.0) at the school,
interpolated to 30 min, 05:00-19:30 local (PDT, UTC-7), global and diffuse radiation as given.
Runs: SOLWEIG CPU mode with and without the trees (same as p3_solweig), Tmrt at every step; sampled at each stop as the
3 x 3 m mean around the GPS position and linearly interpolated in time.
Shade source at each stop (shadow routine at the stop's own sun position from the dataset): sun, building shade (terrain
+ buildings), tree shade (only trees), both.
Outputs: results/p3/insitu/stops.csv, results/p3/insitu/summary.csv.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import CITIES, DOWNLOAD, P3R, P3W, http_get, log_download  # noqa: E402
from p3_shade import PSI, TRUNK, shadows  # noqa: E402

SCHOOL = dict(HE="lausd_he", BE="lausd_be", SE="lausd_se")
OBS = "A_Solar_Adjusted_MRT [°C]_mean"
UTC_OFF = -7


def met(site, day):
    c = CITIES[site]
    f = DOWNLOAD / "insitu" / f"openmeteo_{site}_{day}.json"
    if not f.exists():
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%s&end_date=%s"
               "&hourly=temperature_2m,relative_humidity_2m,shortwave_radiation,diffuse_radiation,wind_speed_10m,"
               "surface_pressure&timezone=UTC&wind_speed_unit=ms" % (c["lat"], c["lon"], day, day))
        b = http_get(url, timeout=120)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
        log_download("insitu_" + site, f, url, "CC BY 4.0 (Open-Meteo historical weather API, ERA5-based)",
                     note="hourly weather for the measurement day")
    h = json.loads(f.read_text())["hourly"]
    t = pd.to_datetime(h["time"]) + pd.Timedelta(hours=UTC_OFF)       # local standard-of-the-day (PDT)
    return pd.DataFrame(dict(ta=h["temperature_2m"], rh=h["relative_humidity_2m"], ghi=h["shortwave_radiation"],
                             dhi=h["diffuse_radiation"], ws=h["wind_speed_10m"], p=h["surface_pressure"]), index=t)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--psi", type=float, default=None, help="canopy shortwave transmissivity (default SOLWEIG 0.03); "
                    "with --psi only the with-trees run is made and written to stops_psi<psi>.csv")
    args = ap.parse_args()
    import rasterio
    import solweig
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
        lc = np.full(dtm.shape, 1, np.uint8)
        lc[L["lowveg"][sl].astype(bool) | L["canopy"][sl].astype(bool)] = 5
        lc[L["water"][sl].astype(bool)] = 7
        lc[L["bld"][sl].astype(bool)] = 2
        M = met(site, day)
        steps = pd.date_range(f"{day} 05:00", f"{day} 19:30", freq="30min")
        Mi = M.reindex(M.index.union(steps)).interpolate("time").loc[steps]
        weather = [solweig.Weather(datetime=s.to_pydatetime(), ta=float(m.ta), rh=float(m.rh), global_rad=float(max(m.ghi, 0)),
                                   ws=float(m.ws), pressure=float(m.p), timestep_minutes=30.0,
                                   measured_diffuse_rad=float(max(m.dhi, 0)))
                   for s, m in Mi.iterrows()]
        loc = solweig.Location(latitude=CITIES[site]["lat"], longitude=CITIES[site]["lon"],
                               altitude=float(np.nanmedian(dtm)), utc_offset=UTC_OFF)
        # stop pixels
        from pyproj import Transformer
        X, Y = Transformer.from_crs(4326, 32611, always_xy=True).transform(o["C_Longitude [°]_mean"].values,
                                                                          o["C_Latitude [°]_mean"].values)
        pr = (meta["gy1"] - Y).astype(int) - r0
        pc = (X - meta["gx0"]).astype(int) - c0
        sims = {}
        phys = None
        if args.psi is not None:
            phys = solweig.load_physics()
            phys.Tree_settings.Value.Transmissivity = args.psi
        runs = (("t", chm),) if args.psi is not None else (("t", chm), ("n", np.zeros_like(chm)))
        for tag, cd in runs:
            tmp = Path(tempfile.mkdtemp(prefix="p3ins_", dir=os.environ.get("TMPDIR", "/tmp")))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    surf = solweig.SurfaceData.prepare(dsm=dtm + bh, dem=dtm.copy(), cdsm=cd.astype(np.float32),
                                                       land_cover=lc, pixel_size=1.0)
                    solweig.calculate(surf, weather, loc, output_dir=tmp, outputs=["tmrt"], physics=phys)
                stack = []
                for w in weather:
                    with rasterio.open(tmp / "tmrt" / f"tmrt_{w.datetime.strftime('%Y%m%d_%H%M')}.tif") as s:
                        a = s.read(1)
                    stack.append([np.nanmean(a[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2]) for i, j in zip(pr, pc)])
                sims[tag] = np.array(stack)                         # (steps, stops)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            print(sch, tag, "done", flush=True)
        tsec = np.array([(s - steps[0]).total_seconds() for s in steps])
        ts = (o.t - steps[0]).dt.total_seconds().values
        for k in range(len(o)):
            row = o.iloc[k]
            st = {tag: float(np.interp(ts[k], tsec, sims[tag][:, k])) for tag in sims}
            st.setdefault("n", np.nan)
            az, el = float(row.solar_azimuth_deg), float(row.solar_elevation_deg)
            i, j = pr[k], pc[k]
            w = (slice(max(i - 40, 0), i + 41), slice(max(j - 40, 0), j + 41))
            if el > 2:
                b0, _ = shadows(az, el, (dtm + bh)[w])
                cdsm = np.where(chm[w] >= 1, dtm[w] + chm[w], np.nan).astype(np.float32)
                tdsm = np.where(TRUNK * chm[w] >= 1, dtm[w] + TRUNK * chm[w], np.nan).astype(np.float32)
                _, vs = shadows(az, el, (dtm + bh)[w].astype(np.float32), cdsm, tdsm)
                ci, cj = i - w[0].start, j - w[1].start
                bshade = float(1 - b0[ci, cj]) > 0.5
                tshade = float((1 - vs[ci, cj]) * (1 - PSI)) > 0.5
                cls = "both" if (bshade and tshade) else "building" if bshade else "tree" if tshade else "sun"
            else:
                cls = "low_sun"
            out.append(dict(school=sch, time=row.t, obs=row[OBS], sim=st["t"], sim_notrees=st["n"], src=cls,
                            authors_shade=row.shade_class, surface=row.Classification, sun_el=el,
                            gps_disp=row["GPS displacement [m]"]))
    S = pd.DataFrame(out)
    d = P3R / "insitu"
    d.mkdir(parents=True, exist_ok=True)
    if args.psi is not None:
        S.to_csv(d / f"stops_psi{args.psi:g}.csv", index=False)
        os._exit(0)
    S.to_csv(d / "stops.csv", index=False)
    rows = []
    for (g, s_) in [("all", S)] + list(S.groupby("src")):
        e = s_.sim - s_.obs
        rows.append(dict(src=g, n=len(s_), obs_mean=s_.obs.mean(), sim_mean=s_.sim.mean(), bias=e.mean(),
                         rmse=float(np.sqrt((e ** 2).mean())), r=float(np.corrcoef(s_.obs, s_.sim)[0, 1]) if len(s_) > 2 else np.nan))
    pd.DataFrame(rows).to_csv(d / "summary.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
