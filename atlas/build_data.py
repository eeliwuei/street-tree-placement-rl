# -*- coding: utf-8 -*-
"""Build atlas/data/ from the outputs of experiments/ped/atlas_export.py (atlas_out/) and the zone metrics.
Polygon rings follow the 1 m simulation grid and are stored as a start point, in metres from the block's top-left
corner, and alternating x and y steps; the page maps them back to lon/lat with the four corners. Averages in index.json use the seed means of the rules.

    python atlas/build_data.py [--natural-earth land110.topo.json]"""
import argparse, json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
PED = HERE.parent / "experiments" / "ped"
OUT = HERE / "data"
C = """accra|Accra|Ghana|Aw;ahmedabad|Ahmedabad|India|BSh;almaty|Almaty|Kazakhstan|Dfa;amsterdam|Amsterdam|Netherlands|Cfb;athens|Athens|Greece|Csa;
baghdad|Baghdad|Iraq|BWh;bangkok|Bangkok|Thailand|Aw;beijing|Beijing|China|BSk;bilbao|Bilbao|Spain|Cfb;bogota|Bogotá|Colombia|Cfb;buenosaires|Buenos Aires|Argentina|Cfa;
cairo|Cairo|Egypt|BWh;chicago|Chicago|United States|Dfa;daressalaam|Dar es Salaam|Tanzania|Aw;delhi|Delhi|India|BSh;dhaka|Dhaka|Bangladesh|Cwa;dubai|Dubai|United Arab Emirates|BWh;
hochiminh|Ho Chi Minh City|Vietnam|Aw;hongkong|Hong Kong|China|Cwa;istanbul|Istanbul|Türkiye|Csa;jakarta|Jakarta|Indonesia|Af;johannesburg|Johannesburg|South Africa|Cwb;
karachi|Karachi|Pakistan|BWh;khartoum|Khartoum|Sudan|BWh;kinshasa|Kinshasa|DR Congo|Aw;kolkata|Kolkata|India|Aw;kualalumpur|Kuala Lumpur|Malaysia|Af;lagos|Lagos|Nigeria|Aw;
lima|Lima|Peru|BWh;london|London|United Kingdom|Cfb;losangeles|Los Angeles|United States|Csa;madrid|Madrid|Spain|BSk;manila|Manila|Philippines|Am;marseille|Marseille|France|Csa;
mexicocity|Mexico City|Mexico|Cwb;miami|Miami|United States|Am;montreal|Montréal|Canada|Dfb;moscow|Moscow|Russia|Dfb;mumbai|Mumbai|India|Am;nairobi|Nairobi|Kenya|Aw;
phoenix|Phoenix|United States|BWh;riodejaneiro|Rio de Janeiro|Brazil|Am;riyadh|Riyadh|Saudi Arabia|BWh;santiago|Santiago|Chile|BSk;saopaulo|São Paulo|Brazil|Cfa;seoul|Seoul|South Korea|Dwa;
shanghai|Shanghai|China|Cfa;singapore|Singapore|Singapore|Af;sydney|Sydney|Australia|Cfa;tehran|Tehran|Iran|BSk;tokyo|Tokyo|Japan|Cfa"""
CITY = {a[0]: a[1:] for a in (r.strip().split("|") for r in C.split(";"))}
UNSEEN = {"athens", "baghdad", "buenosaires", "istanbul", "kinshasa", "lima", "manila", "montreal", "nairobi"}
city = lambda s: re.sub(r"_t\d{4}_\d{4}$", "", s).removeprefix("g3_")


def runs(p):
    """Closed rectilinear ring -> [x0, y0, step, step, ...]; steps alternate between x and y, starting with x."""
    d = np.diff(p, axis=0)
    if d[0, 0] == 0:                                    # start on a horizontal edge
        p = np.vstack([p[1:], p[1:2]]); d = np.diff(p, axis=0)
    assert (d[0::2, 1] == 0).all() and (d[1::2, 0] == 0).all() and (p[0] == p[-1]).all()
    return [int(v) for v in p[0]] + [int(v) for v in d.sum(1)]


def clip(r, x0, side):
    """Part of a closed ring on one side of the meridian x0 (side 1: x >= x0, -1: x <= x0)."""
    out = []
    for a, b in zip(r, r[1:]):
        ia, ib = side * (a[0] - x0) >= 0, side * (b[0] - x0) >= 0
        if ia:
            out.append(a)
        if ia != ib:
            out.append([x0, round(a[1] + (b[1] - a[1]) * (x0 - a[0]) / (b[0] - a[0]), 2)])
    return out + out[:1] if len(out) > 2 else None


def land(path):
    """Natural Earth 1:110m land (TopoJSON) as GeoJSON. Polygons that cross the antimeridian are cut there."""
    t = json.loads(Path(path).read_text())
    sc, tr = t["transform"]["scale"], t["transform"]["translate"]
    arcs = []
    for arc in t["arcs"]:
        x = y = 0
        pts = []
        for dx, dy in arc:
            x, y = x + dx, y + dy
            pts.append([round(x * sc[0] + tr[0], 2), round(y * sc[1] + tr[1], 2)])
        arcs.append(pts)

    def ring(ids):
        p = []
        for i in ids:
            a = arcs[i] if i >= 0 else arcs[~i][::-1]
            p += a[1:] if p else a
        q = [list(p[0])]                                    # unwrap longitudes so neighbours are less than 180 degrees apart
        for x, y in p[1:]:
            q.append([round(x + 360 * round((q[-1][0] - x) / 360), 2), y])
        if abs(q[-1][0] - q[0][0]) > 180:                   # Antarctica runs round the pole: close it along the bottom edge
            a, b = q[-1][0], q[0][0]
            q += [[a, -90.0], [b, -90.0], q[0]]
        return q

    out = []
    for g in t["objects"]["land"]["geometries"]:
        for poly in g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]:
            rings = [ring(r) for r in poly]
            for h in rings[1:]:                             # put each hole on the same turn as its outline
                lo, hi = min(x for x, _ in rings[0]), max(x for x, _ in rings[0])
                d = next(k for k in (0, -360, 360) if lo <= h[0][0] + k <= hi)
                h[:] = [[round(x + d, 2), y] for x, y in h]
            for turn in (-360, 0, 360):                     # copies shifted by one turn, each cut to -180..180
                part = []
                for r in rings:
                    c = [[round(x + turn, 2), y] for x, y in r]
                    c = clip(c, -180, 1)
                    c = c and clip(c, 180, -1)
                    if c and max(x for x, _ in c) - min(x for x, _ in c) > .01:
                        part.append(c)
                    elif not part:
                        break
                if part:
                    out.append(part)
    return {"type": "Feature", "properties": {}, "geometry": {"type": "MultiPolygon", "coordinates": out}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--natural-earth"); a = ap.parse_args()
    (OUT / "blocks").mkdir(parents=True, exist_ok=True)
    dump = lambda f, o: f.write_text(json.dumps(o, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    if a.natural_earth:
        dump(OUT / "land.json", land(a.natural_earth))
    sites, worst = [], 0.0
    for f in sorted((PED / "atlas_out").glob("*.json")):
        d = json.loads(f.read_text()); s = d["site"]; worst = max(worst, d["max_dev"])
        c = np.array(d["corners"]); W, H = d["size_m"]
        M = np.linalg.inv(np.column_stack([(c[1] - c[0]) / W, (c[3] - c[0]) / H]))
        grid = lambda g: [runs(np.rint((np.array(r) - c[0]) @ M.T).astype(int)) for r in g]
        b = {"corners": d["corners"], "size_m": d["size_m"], "built": round(d["built"], 4), "canopy_share": round(d["canopy_share"], 4),
             "buildings": [{"h": int(q["h"]), "g": grid(q["g"])} for q in d["buildings"]],
             "canopy": [{"h": int(q["h"]), "g": grid(q["g"])} for q in d["canopy"]], "zone": [grid(g) for g in d["zone"]], "trees": d["trees"]}
        v = {}
        for t, r in d["trees"].items():
            r["base_P"] = round(r["base_P"], 1)
            rules = json.loads((PED / "ped_rules_out" / f"{s}__{t}.json").read_text())["designs"]
            v[t] = {}
            for k, q in r["designs"].items():
                m = [x for x in rules if x["rule"] == q.get("rule")]
                v[t][k] = [round(float(np.mean([x[j] for x in m])), 5) for j in ("cool_A", "ped_cool")] if m else [q["block"], q["zone"]]
        sid = s.removeprefix("g3_").replace("_", "-")
        dump(OUT / "blocks" / f"{sid}.json", b)
        sites.append({"id": sid, "city": city(s), "lon": round(float(c[:, 0].mean()), 4), "lat": round(float(c[:, 1].mean()), 4), "v": v})
    cs = []
    for k in sorted({s["city"] for s in sites}, key=lambda k: CITY[k][0]):
        m = [s for s in sites if s["city"] == k]
        cs.append({"id": k, "name": CITY[k][0], "country": CITY[k][1], "koppen": CITY[k][2], "unseen": k in UNSEEN,
                   "lon": round(float(np.mean([s["lon"] for s in m])), 3), "lat": round(float(np.mean([s["lat"] for s in m])), 3)})
    for s in sites:
        del s["lon"], s["lat"]
    dump(OUT / "index.json", {"cities": cs, "sites": sites})
    print(len(sites), "blocks", len(cs), "cities; largest difference between rescored and logged cooling:", worst)
    for k in ("greedy", "zone", "policy", "best_rule", "building_side"):
        x = np.array([s["v"][t][k] for s in sites for t in s["v"] if k in s["v"][t]]); print(k, len(x), x.mean(0).round(4))


if __name__ == "__main__":
    main()
