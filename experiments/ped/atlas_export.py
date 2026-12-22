# -*- coding: utf-8 -*-
"""Export the held-out blocks for the interactive atlas (atlas/): buildings, existing canopy and the pedestrian
zone as lon/lat polygons, and for both tree sizes five designs with their trunk positions, scores and the map of
the window-mean Tmrt reduction. Every design is rescored with SOLWEIG for its map, and the rescored block and zone
cooling must equal the values logged by ped_eval.py, ped_rules.py and zone_greedy.py.

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python atlas_export.py --part k --parts N
Writes atlas_out/<site>.json."""
import argparse, base64, io, json, sys, time, traceback
from pathlib import Path
import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import Affine
from rasterio.warp import transform as warp_xy, transform_geom
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402
import ped_rules as PR  # noqa: E402

OUT = HERE / "atlas_out"
VMAX = 12.0                                     # K, upper end of the shared colour scale (square-root steps)
LEVELS = 24
RAMP = np.array([[205, 226, 251], [109, 167, 236], [57, 135, 229], [28, 92, 171], [13, 54, 107]], float)


def polys(val, mask, tr, crs, prec=6):
    return [{"h": float(v), "g": transform_geom(crs, "EPSG:4326", g, precision=prec)["coordinates"]}
            for g, v in features.shapes(val.astype(np.float32), mask=mask, transform=tr, connectivity=4)]


def png(d, building):
    from PIL import Image
    t = np.sqrt(np.clip(d / VMAX, 0, 1))
    k = np.ceil(t * LEVELS).astype(np.uint8)
    k[(d < 0.05) | building] = 0
    im = Image.fromarray(k, "P")
    x = np.linspace(0, len(RAMP) - 1, LEVELS)
    pal = [0, 0, 0] + [int(round(np.interp(v, range(len(RAMP)), RAMP[:, c]))) for v in x for c in range(3)]
    im.putpalette(pal + [0] * (768 - len(pal)))
    alpha = bytes([0] + [int(90 + 150 * (i + 1) / LEVELS) for i in range(LEVELS)])
    b = io.BytesIO()
    im.save(b, "PNG", optimize=True, transparency=alpha)
    return base64.b64encode(b.getvalue()).decode()


def job(site, cs):
    t0 = time.time()
    out = {"site": site, "trees": {}, "max_dev": 0.0}
    for c in cs:
        t = c["tree"]
        p = E.L.load_problem(site, t)
        P = E.ped_mask(p)
        if "corners" not in out:
            src = Path(sys.modules[type(p).__module__].__file__).resolve().parent / "sites" / site / "DSM.tif"
            with rasterio.open(src) as r:
                tr, crs, shp = r.transform, r.crs.to_string(), r.shape
            assert shp == p.dsm.shape and abs(tr.a - p.pix) < 1e-6, (shp, p.dsm.shape, tr.a, p.pix)
            ys, xs = np.where(p.area_A)
            r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            ct = tr * Affine.translation(c0, r0)
            crop = lambda a: np.asarray(a)[r0:r1, c0:c1]
            H, W = r1 - r0, c1 - c0
            ll = lambda X, Y: [[round(a, 6), round(b, 6)] for a, b in zip(*warp_xy(crs, "EPSG:4326", X, Y))]
            cor = [ct * q for q in ((0, 0), (W, 0), (W, H), (0, H))]
            out["corners"] = ll([q[0] for q in cor], [q[1] for q in cor])
            out["size_m"] = [float(W * p.pix), float(H * p.pix)]
            bh, bld, can = crop(p.dsm - p.dem), crop(~p.ground_full), crop(p.cdsm)
            out["buildings"] = polys(np.maximum(3, np.round(bh / 3) * 3), bld, ct, crs)
            out["canopy"] = polys(np.maximum(4, np.round(can / 4) * 4), (can >= 2) & ~bld, ct, crs)
            out["zone"] = [q["g"] for q in polys(np.ones((H, W)), crop(P), ct, crs)]
            out["built"], out["canopy_share"] = float(bld.mean()), float(((can >= 2) & ~bld).mean())
            out["zone_share"] = float(P.sum() / p.area_A.sum())
        base = E.fields_steps(p, None, {})
        prev = json.loads((E.OUT / f"{site}__{t}.json").read_text())
        rules = json.loads((PR.OUT / f"{site}__{t}.json").read_text())["designs"]
        z = json.loads((HERE / "zone_greedy_out" / f"{site}__{t}.json").read_text())["Z"]
        val = PR.valid_designs(site, t)
        first = lambda r: min((d for d in val if d["rule"] == r), key=lambda d: d["seed"], default=None)
        score = lambda r, s: next(m for m in rules if m["rule"] == r and m["seed"] == s)
        D = {"greedy": (c["greedy"], prev["V0"]["greedy"], None), "policy": (c["policy"], prev["V0"]["policy"], None),
             "zone": (z["pos"], z, None)}
        for key, r in (("best_rule", prev["best_tier1_rule"]), ("building_side", "building_side")):
            d = first(r)
            if d is not None:
                D[key] = (d["pos"], score(r, d["seed"]), r)
        res = {"h": float(p.height), "dia": float(p.dia), "base_P": prev["V0"]["base"]["tmrt_P_mean"], "designs": {}}
        for key, (pos, logged, rule) in D.items():
            f = E.fields_steps(p, pos, {})
            d = base["tmrt"] - f["tmrt"]
            a, q = float(d[p.area_A].mean()), float(d[P].mean())
            out["max_dev"] = max(out["max_dev"], abs(a - logged["cool_A"]), abs(q - logged["ped_cool"]))
            pts = [tr * (x + 0.5, y + 0.5) for y, x in pos]
            res["designs"][key] = {"pos": ll([u[0] for u in pts], [u[1] for u in pts]), "block": round(a, 5),
                                   "zone": round(q, 5), "max": round(float(d[p.area_A].max()), 2),
                                   "png": png(crop(d), bld), **({"rule": rule} if rule else {})}
        out["trees"][t] = res
    out["sec"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--only")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    by = {}
    for c in E.e12.configs():
        by.setdefault(c["site"], []).append(c)
    for k, (s, cs) in enumerate(sorted(by.items())):
        if (a.only and s != a.only) or (not a.only and k % a.parts != a.part):
            continue
        f = OUT / f"{s}.json"
        if f.exists():
            continue
        try:
            f.write_text(json.dumps(job(s, cs), separators=(",", ":")))
            print(s, "ok", flush=True)
        except Exception:
            (OUT / f"{s}.err").write_text(traceback.format_exc())
            print(s, "ERR", flush=True)
