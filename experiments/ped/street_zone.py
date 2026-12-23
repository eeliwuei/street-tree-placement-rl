# -*- coding: utf-8 -*-
"""Street zone: a second counting zone drawn from mapped streets instead of distance to buildings.

Protocol, fixed 2026-12-23 before any street data were downloaded and before any result of this script was seen:
  Zone R    ground cells of area A without water within 10 m of the centerline of a road segment that people walk along
            or on: Overture Maps transportation segments, release 2026-11-18.0 (derived from OpenStreetMap; the
            release used for the buildings, 2026-10-21.0, is no longer served), subtype road, class trunk, primary, secondary, tertiary, unclassified, residential,
            living_street, pedestrian, footway, path or steps. Segments with an is_tunnel flag are left out, as are
            motorways, service ways and cycleways. Conditions whose R has fewer than 500 cells are left out and counted.
            (Changed before any data arrived: the first version read the same ways from the public Overpass service, which
            was overloaded and returned nothing.)
  Design S  street greedy: zone_greedy.greedy_over with R as the zone (corrected kernel, common spacing).
  Others    zone greedy Z, the reference greedy, the policy and every valid seed of the six tier-1 rules, unchanged. Their
            cooling of R comes from the fields kept by zone_robust.py (main settings).
  Main measure   S minus the best tier-1 rule for R (chosen per condition on the seed mean), in K, and the ratio of the
            mean coolings; 95 % city-cluster bootstrap, 10,000 draws, seed 0.
  Reading   interval above 0: aiming greedy at the counted ground beats the simple rules in a zone that does not depend on
            distance to buildings. Otherwise the paper says that the gain is specific to the building-side zone.
  Also reported whatever the outcome: Z, the reference greedy, the policy and each rule in R; overlap of R with P.

  python street_zone.py --fetch                    download the segments (needs pyarrow, pyproj, shapely)
  python street_zone.py --part k --parts N         design and score S (SOLWEIG environment, as zone_greedy.py)
Writes street_osm/<site>.json (projected lines) and street_zone_out/<site>__<tree>.json. Street data (c) OpenStreetMap
contributors and Overture Maps Foundation, ODbL.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
OSM, OUT, MAPS = HERE / "street_osm", HERE / "street_zone_out", HERE / "zone_robust_maps"
KINDS = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street", "pedestrian", "footway",
         "path", "steps"}
DIST_M, MIN_CELLS = 10.0, 500


def fetch(sites, geo):
    """one Overture query per city, cut to its blocks"""
    from pyproj import Transformer
    from shapely import wkb
    from tree_rl_paths import ROOT
    sys.path.insert(0, os.environ.get("GLOBALGEN", str(ROOT / "globalgen")))
    import gg_sources as g
    g.OVERTURE_RELEASE = "2026-11-18.0"
    g.OVERTURE_BUCKET = f"overturemaps-us-west-2/release/{g.OVERTURE_RELEASE}"
    paths = g._list_s3(g._s3_overture, f"{g.OVERTURE_BUCKET}/theme=transportation/type=segment")
    idx = g.parquet_index(f"overture_{g.OVERTURE_RELEASE}_segment", g._s3_overture, paths, "overture_segment", workers=16)
    info = {}
    for s in sites:
        epsg, (x0, y1), shape = geo[s]          # EPSG code, top-left corner, rows and columns of 1 m cells
        crs, x1, y0 = f"EPSG:{epsg}", x0 + shape[1], y1 - shape[0]
        xs, ys = Transformer.from_crs(crs, 4326, always_xy=True).transform(
            [x0 - 30, x1 + 30, x0 - 30, x1 + 30], [y0 - 30, y0 - 30, y1 + 30, y1 + 30])
        info[s] = (crs, (x0, y1), shape, (min(xs), min(ys), max(xs), max(ys)))
    bb = np.array([v[3] for v in info.values()])
    t, nb = g.parquet_query(idx, g._s3_overture, (*bb[:, :2].min(0), *bb[:, 2:].max(0)),
                            ["id", "geometry", "subtype", "class", "road_flags", "bbox"], "overture_segment")
    rows = t.select(["id", "geometry", "subtype", "class", "road_flags"]).to_pylist() if t is not None else []
    for s, (crs, (left, top), shape, box) in info.items():
        back, ways = Transformer.from_crs(4326, crs, always_xy=True), []
        for e in rows:
            q = wkb.loads(e["geometry"])
            w, so, ea, n = q.bounds
            if e["subtype"] != "road" or w > box[2] or ea < box[0] or so > box[3] or n < box[1]:
                continue
            x, y = back.transform(*q.xy)
            flags = sorted({v for f in (e["road_flags"] or []) for v in (f.get("values") or [])})
            ways.append({"id": e["id"], "class": e["class"], "flags": flags,
                         "rc": [[round(top - v, 2), round(u - left, 2)] for u, v in zip(x, y)]})
        (OSM / f"{s}.json").write_text(json.dumps({"site": s, "shape": list(shape), "ways": ways}))
    print(sites[0], len(sites), "blocks", len(rows), "segments", round(nb / 1e6, 1), "MB", flush=True)


def used(w):
    return w["class"] in KINDS and "is_tunnel" not in w["flags"]


def street_mask(site, p):
    d = json.loads((OSM / f"{site}.json").read_text())
    n, m = p.dsm.shape
    assert [n, m] == list(d["shape"]), (site, d["shape"], p.dsm.shape)
    yy, xx = np.mgrid[0:n, 0:m] + 0.5
    near = np.zeros((n, m), bool)
    for w in d["ways"]:
        if not used(w):
            continue
        q = np.array(w["rc"], float)
        for (y0, x0), (y1, x1) in zip(q[:-1], q[1:]):
            L = (y1 - y0) ** 2 + (x1 - x0) ** 2
            u = np.clip(((yy - y0) * (y1 - y0) + (xx - x0) * (x1 - x0)) / L, 0, 1) if L > 0 else 0.0
            near |= np.hypot(yy - y0 - u * (y1 - y0), xx - x0 - u * (x1 - x0)) * float(p.pix) <= DIST_M
    r = near & p.area_A & p.ground_full
    return r & ~p.water_full if p.water_full is not None else r


def job(c):
    import ped_eval as E
    from zone_greedy import greedy_over
    assert os.environ.get("MS_TREE_GROUND") == "0"
    t0, s, t = time.time(), c["site"], c["tree"]
    p = E.L.load_problem(s, t)
    R, P = street_mask(s, p), E.ped_mask(p)
    out = {"site": s, "tree": t, "n_R": int(R.sum()), "n_P": int(P.sum()), "n_A": int(p.area_A.sum()), "n_RP": int((R & P).sum())}
    if out["n_R"] < MIN_CELLS:
        return out
    z = np.load(MAPS / f"{s}__{t}.npz")
    rows = []
    for k in z.files:
        setting, rule, seed = k.split("__")
        if setting == "V0":
            d = z[k] / 1000.0
            rows.append({"design": rule, "seed": int(seed), "R": float(d[R].mean()), "P": float(d[P].mean())})
    pos, gains = greedy_over(p, R)
    d = E.L.fields(p, None, {})["tmrt"] - E.L.fields(p, pos, {})["tmrt"]
    out["S"] = {"R": float(d[R].mean()), "P": float(d[P].mean()), "A": float(d[p.area_A].mean()), "pos": [list(q) for q in pos], "n": len(pos),
                "min_gain": min(gains), "spacing_ok": bool(p.spacing_ok(pos)), "trunks_in_R": int(sum(R[r, q] for r, q in pos))}
    out["scores"], out["sec"] = rows, time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    if a.fetch:
        OSM.mkdir(exist_ok=True)
        geo = json.loads((HERE / "street_georef.json").read_text())
        by = {}
        for s in sorted({f.stem.split("__")[0] for f in (HERE / "zone_greedy_out").glob("*.json")}):
            by.setdefault(s.split("_t")[0], []).append(s)
        for v in list(by.values())[a.part::a.parts]:
            if not all((OSM / f"{s}.json").exists() for s in v):
                fetch(v, geo)
        sys.exit()
    import ped_eval as E
    OUT.mkdir(exist_ok=True)
    for k, c in enumerate(E.e12.configs()):
        f = OUT / f"{c['site']}__{c['tree']}.json"
        if k % a.parts != a.part or f.exists() or not (MAPS / f"{c['site']}__{c['tree']}.npz").exists():
            continue
        try:
            r = job(c)
        except Exception:
            r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
        f.write_text(json.dumps(r))
        print(c["site"], c["tree"], r.get("sec", "ERR"), flush=True)
