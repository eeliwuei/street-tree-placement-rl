"""F6: shade-minus-sun Tmrt contrasts at the LAUSD schoolyard stops, observed vs SOLWEIG.

    python -I scripts/p3/p3_insitu_contrast.py

For every stop classified (LiDAR shadow test) as tree shade or building shade, the contrast to the mean of the sun stops
of the same school within +-30 min; observed (cart, six-directional) and simulated (SOLWEIG at the same stops, and, if
present, the transmissivity sensitivity runs stops_psi*.csv). "agree" = LiDAR class agrees with the authors' shade class.
Outputs results/p3/insitu/contrasts.csv, contrast_summary.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_cities import P3R  # noqa: E402


def contrasts(S, col):
    rows = []
    for s, q in S.groupby("school"):
        sun = q[q.src == "sun"]
        for _, r in q[q.src.isin(["tree", "building"])].iterrows():
            m = sun[(sun.time - r.time).abs() <= pd.Timedelta(minutes=30)]
            if len(m) >= 2:
                rows.append(dict(school=s, time=r.time, src=r.src, agree=bool(r.agree), d_obs=r.obs - m.obs.mean(),
                                 d_sim=r[col] - m[col].mean()))
    return pd.DataFrame(rows)


def main():
    d = P3R / "insitu"
    S = pd.read_csv(d / "stops.csv", parse_dates=["time"])
    S["agree"] = (S.src.isin(["tree", "building", "both"]) & (S.authors_shade == "shaded")) | \
                 ((S.src == "sun") & (S.authors_shade == "unshaded"))
    runs = {"psi0.03": S}
    for f in sorted(d.glob("stops_psi*.csv")):
        T = pd.read_csv(f, parse_dates=["time"])
        runs["psi" + f.stem.split("psi")[1]] = S.assign(sim=T.sim.values)
    out, allc = [], []
    for name, R in runs.items():
        C = contrasts(R, "sim")
        C["run"] = name
        allc.append(C)
        for (src, ag), q in C.groupby(["src", "agree"]):
            dd = q.d_sim - q.d_obs
            out.append(dict(run=name, src=src, subset="LiDAR = authors" if ag else "disagree", n=len(q),
                            obs=q.d_obs.mean(), obs_se=q.d_obs.std() / np.sqrt(len(q)), sim=q.d_sim.mean(),
                            sim_se=q.d_sim.std() / np.sqrt(len(q)), sim_minus_obs=dd.mean(),
                            sim_minus_obs_se=dd.std() / np.sqrt(len(q)), ratio_obs_sim=q.d_obs.mean() / q.d_sim.mean()))
        A = R[R.agree]
        for src, q in A.groupby("src"):
            e = q.sim - q.obs
            out.append(dict(run=name, src=src, subset="absolute Tmrt, LiDAR = authors", n=len(q), obs=q.obs.mean(),
                            sim=q.sim.mean(), sim_minus_obs=e.mean(), rmse=float(np.sqrt((e ** 2).mean()))))
    pd.concat(allc).to_csv(d / "contrasts.csv", index=False)
    O = pd.DataFrame(out)
    O.to_csv(d / "contrast_summary.csv", index=False)
    print(O.round(2).to_string())


if __name__ == "__main__":
    main()
