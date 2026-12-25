# -*- coding: utf-8 -*-
"""Plantable-ground and off-sample checks. Protocol: plantable_PROTOCOL.md (fixed before any run).

    SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0 OMP_NUM_THREADS=2 python plantable.py --part k --parts N [--stage A|B]
    python plantable.py --check SITE TREE      reproduce stored rule designs and coolings before anything else
Stage A designs on plantable ground and scores them under the main settings (plantable_out/A__<site>__<tree>.json);
stage B rescores fixed designs in other physics, hours and days (plantable_out/B__...).
"""
import argparse, ast, csv, dataclasses, datetime as dt, json, math, os, sys, time, traceback, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_dilation, convolve, uniform_filter
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402
from zone_greedy import greedy_over  # noqa: E402
import street_zone as SZ  # noqa: E402

OUT = HERE / "plantable_out"
SEEDS, N = 5, 10
HALF_WIDTH = {"motorway": 6, "trunk": 6, "primary": 6, "secondary": 5, "tertiary": 4, "unclassified": 3, "residential": 3,
              "living_street": 2.5, "service": 2.5}
CLEAR = 0.5
SIX = ["sunny_row", "edge_row", "building_side", "max_canopy", "even_spread", "random"]
STREET = ["kerb_row", "kerb_sunny", "street_sunny_row", "street_sunniest", "street_random"]
FRONT = ["bside_2d", "front_sunniest", "front_random"]

# the rule functions of the paper, taken from gen_rules_v2.py without running that script
_t = ast.parse((E.ROOT / "experiments/rules/gen_rules_v2.py").read_text())
_t.body = [n for n in _t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
RG = {"np": np, "math": math, "N": N}
exec(compile(_t, "gen_rules_v2", "exec"), RG)


def carriageway(site, p, extra=0.0):
    d = json.loads((SZ.OSM / f"{site}.json").read_text())
    n, m = p.dsm.shape
    yy, xx = np.mgrid[0:n, 0:m] + 0.5
    out = np.zeros((n, m), bool)
    for w in d["ways"]:
        if w["class"] not in HALF_WIDTH or "is_tunnel" in w["flags"]:
            continue
        r = HALF_WIDTH[w["class"]] + CLEAR + extra
        q = np.array(w["rc"], float)
        for (y0, x0), (y1, x1) in zip(q[:-1], q[1:]):
            L = (y1 - y0) ** 2 + (x1 - x0) ** 2
            u = np.clip(((yy - y0) * (y1 - y0) + (xx - x0) * (x1 - x0)) / L, 0, 1) if L > 0 else 0.0
            out |= np.hypot(yy - y0 - u * (y1 - y0), xx - x0 - u * (x1 - x0)) * float(p.pix) <= r
    return out


class Rules:
    """rules on the clip grid of a site problem, with candidate cells cand"""
    def __init__(self, site, tree, p, cand, base, road=None):
        self.site, self.tree, self.p = site, tree, p
        self.c = lambda a: a[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
        self.G = RG["Grid"]({"cand": cand, "dia": p.dia})
        self.G2 = RG["Grid"]({"cand": cand, "dia": 2 * p.dia}); self.G2.inner = self.G.inner
        self.sun = uniform_filter(self.c(p.shadow_full.mean(0)).astype(np.float32).astype(float), 5)
        G = self.G
        self.allowed = G.inner
        self.sunny = self.top(self.allowed)
        ground = self.c(p.area_A)
        self.ground = ground
        e = G.cand & binary_dilation(ground & ~G.cand) & self.allowed
        self.edge = e
        bld = self.c(p.dsm - p.dem) > 0.5                 # as in the exported conditions
        w, q = np.zeros_like(bld), np.zeros_like(bld)
        for k in range(2, 7):
            w[:, :-k] |= bld[:, k:]
            if p.lat >= 0: q[k:, :] |= bld[:-k, :]
            else: q[:-k, :] |= bld[k:, :]
        self.bside = self.allowed & (w | q)
        self.front = self.allowed & self.c(E.ped_mask(p))
        r = G.dia / 2; rr = int(math.ceil(r)); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        disk = (yy ** 2 + xx ** 2) <= r * r + 1e-9
        self.gain = convolve((ground & (self.c(p.cdsm) <= 0.5) & ~bld).astype(float), disk.astype(float), mode="constant")
        self.street = self.allowed & self.c(SZ.street_mask(site, p))
        if road is not None and road.any():
            d = self.c(ndimage.distance_transform_edt(~road) * float(p.pix))
            self.kerb = self.allowed & (d > 0) & (d <= 3)
        else:
            self.kerb = np.zeros_like(self.allowed)

    def top(self, m, q=0.7):
        return m & (self.sun >= np.quantile(self.sun[m], q)) if m.any() else m

    def rng(self, tag, seed):
        return np.random.default_rng(zlib.crc32(f"r2|{self.site}|{self.tree}|{tag}|{seed}".encode()))

    def rand(self, m, g, G=None):
        G = G or self.G; free = G.free0 & m; out = []
        for _ in range(N):
            idx = np.flatnonzero(free)
            if len(idx) == 0: break
            a = int(g.choice(idx)); out.append(a); free = G.block(free, a)
        return out

    def make(self, rule, seed):
        G, sun, sp = self.G, self.sun, 2.0 * self.G.dia
        fb = self.sunny if self.sunny.any() else G.cand
        none = np.zeros_like(G.cand)
        chain, rank, r = RG["chain_row"], RG["pick_ranked"], self.rng
        if rule == "sunny_row": a = chain(G, self.sunny, sun, r("row", seed), sp, G.cand)
        elif rule == "edge_row": a = chain(G, self.edge if self.edge.any() else self.sunny, sun, r("edge", seed), sp, G.cand)
        elif rule == "building_side": a = rank(G, sun, self.bside, r("bside", seed), fallback=fb)
        elif rule == "max_canopy": a = rank(G, self.gain, self.allowed, r("canopy", seed), fallback=G.cand)
        elif rule == "even_spread": a = RG["kmeans_spread"](G, r("km", seed))
        elif rule == "random": a = self.rand(G.cand, r("rand", seed))
        elif rule == "bside_2d": a = rank(self.G2, sun, self.bside, r("bside2", seed), fallback=fb)
        elif rule == "front_sunniest": a = rank(self.G2, sun, self.front, r("front", seed), fallback=fb)
        elif rule == "front_random": a = self.rand(self.front, r("frontr", seed))
        elif rule == "kerb_row": a = chain(G, self.kerb, np.zeros_like(sun), r("kerb", seed), sp, self.street) if self.kerb.any() else []
        elif rule == "kerb_sunny": a = chain(G, self.top(self.kerb), sun, r("kerbs", seed), sp, self.street) if self.kerb.any() else []
        elif rule == "street_sunny_row": a = chain(G, self.top(self.street), sun, r("strow", seed), sp, self.street) if self.street.any() else []
        elif rule == "street_sunniest": a = rank(self.G2, sun, self.street, r("stsun", seed), fallback=none)
        elif rule == "street_random": a = self.rand(self.street, r("strand", seed))
        ys, xs = np.divmod(np.array(a, int), G.w) if len(a) else (np.array([], int), np.array([], int))
        return [tuple(int(v) for v in q) for q in self.p.to_full(ys, xs)] if len(a) else []


def zone_masks(site, p):
    P, R, A = E.ped_mask(p), SZ.street_mask(site, p), p.area_A
    ins = np.zeros_like(A); k = int(round(50 / float(p.pix))); ins[k:-k, k:-k] = True
    return {"A": A, "P": P, "R": R, "A_in": A & ins, "P_in": P & ins, "R_in": R & ins}


def score(p, Z, base, pos, var):
    f = E.fields_steps(p, pos, var)
    d = base["tmrt"] - f["tmrt"]
    out = {k: float(d[m].mean()) if m.any() else None for k, m in Z.items()}
    if not var:
        out["shade_ch"] = int((((base["shadow_steps"] - f["shadow_steps"]) > 0.05)[:, Z["A"]]).sum())
        for th in E.THRESH:
            out[f"ex{int(th)}"] = int((base["tmrt_steps"][:, Z["A"]] > th).sum() - (f["tmrt_steps"][:, Z["A"]] > th).sum())
    return out, d, f


def with_mask(p, cand, fn):
    old = p.cand_greedy
    p.cand_greedy = cand
    try: return fn()
    finally: p.cand_greedy = old


def ok(p, pos): return len(pos) == N and bool(p.spacing_ok(pos))


def stage_a(c):
    s, t = c["site"], c["tree"]
    p = E.L.load_problem(s, t); Z = zone_masks(s, p)
    base = E.fields_steps(p, None, {})
    cand0 = p.cand_greedy.astype(bool).copy()
    out = {"site": s, "tree": t, "lat": float(p.lat), "n": {k: int(m.sum()) for k, m in Z.items()}, "cand": int(cand0.sum()), "designs": []}

    def add(name, seed, pos, ground, road):
        r = {"d": name, "s": seed, "g": ground, "pos": [list(q) for q in pos], "ok": ok(p, pos)}
        r["on_road"] = int(sum(road[y, x] for y, x in pos))
        if r["ok"]: r.update(score(p, Z, base, pos, {})[0])
        out["designs"].append(r)
    for ground, extra in (("M", 0.0), ("W", 2.0)):
        road = carriageway(s, p, extra)
        cand = cand0 & ~road[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
        out[f"cand_{ground}"] = int(cand.sum())
        if cand.sum() < 50: out["skip_" + ground] = True; continue
        for nm, z in (("GM", None), ("ZM", Z["P"]), ("SM", Z["R"])):
            if ground == "W" and nm == "GM": continue
            if nm == "SM" and Z["R"].sum() < SZ.MIN_CELLS: continue
            add(nm, -1, with_mask(p, cand, lambda: greedy_over(p, z)[0]), ground, road)
        ru = Rules(s, t, p, cand, base, road)
        for rule in (SIX if ground == "M" else ["building_side"]) + STREET + FRONT:
            for seed in range(SEEDS if ground == "M" else 1):
                add(rule, seed, ru.make(rule, seed), ground, road)
    return out


def best_found(s, t, c):
    """best stored ten-tree design under the main settings: searches E3, E4, E6 and the published rule designs"""
    X, B = E.ROOT / "experiments", [(-1, None, "")]
    f = X / f"e123/e4_out/{s}__{t}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).get("V0", {}).items():
            if isinstance(v, dict) and "pos" in v: B.append((max(v["trace"]), v["pos"], "e4_" + k))
    f = X / f"e123/e3_out/{s}__{t}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if isinstance(v, dict) and "pos" in v and "A" in v: B.append((float(v["A"]), v["pos"], "e3_" + k))
    f = X / f"rules/e6_out/{s}__{t}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if isinstance(v, dict) and "pos" in v: B.append((max(v["trace"]), v["pos"], "e6_" + k))
    for d in valid(s, t): B.append((d["cool_A"], d["pos"], d["rule"]))
    return max((b for b in B if b[1] and len(b[1]) == N), key=lambda b: b[0])


def valid(s, t):
    R = json.loads((E.RULES / f"{s}__{t}.json").read_text())
    return [d for d in R["designs"] if d.get("rule") in SIX and d["n"] == N and d["spacing_ok"] and d["cand_ok"] and d["cool_A"] == d["cool_A"]]


def median_day(p):
    month = int(p.spec.get("month", 7)); days = {}
    with open(p.spec["met_file"], encoding="latin-1") as fh:
        for r in csv.reader(fh):
            if len(r) > 20 and r[0].strip().isdigit() and int(r[1]) == month:
                days.setdefault((int(r[0]), int(r[1]), int(r[2])), []).append(float(r[13]))
    v = sorted(days, key=lambda k: (sum(days[k]), k)); y, m, d = v[len(v) // 2]
    return f"{y:04d}-{m:02d}-{d:02d}", sum(days[v[len(v) // 2]]), max(sum(x) for x in days.values())


def half_weather(w):
    out, names = [], [f.name for f in dataclasses.fields(w[0]) if f.init]
    for a, b in zip(w, list(w[1:]) + [w[-1]]):
        kw = {}
        for n in names:
            x, y = getattr(a, n), getattr(b, n)
            kw[n] = a.datetime + dt.timedelta(minutes=30) if n == "datetime" else (None if n.startswith("precomputed") else
                    (x + y) / 2 if isinstance(x, (int, float)) and isinstance(y, (int, float)) and n != "timestep_minutes" else x)
        out.append(type(a)(**kw))
    return out


def stage_b(c):
    s, t = c["site"], c["tree"]
    A = json.loads((OUT / f"A__{s}__{t}.json").read_text())
    p = E.L.load_problem(s, t); Z = {k: v for k, v in zone_masks(s, p).items() if k in "APR"}
    rows = [d for d in A["designs"] if d["g"] == "M" and d["ok"]]
    D = [(d["d"], d["pos"]) for d in rows if d["d"] in ("GM", "ZM", "SM")]
    for rule in ["building_side", "sunny_row"] + STREET + FRONT:
        q = [d for d in rows if d["d"] == rule]
        if q: D.append((rule + "_M", q[0]["pos"]))
    D += [("greedy", c["greedy"]), ("policy", c["policy"])]
    seen = set()
    for d in valid(s, t):
        if d["rule"] not in seen: seen.add(d["rule"]); D.append((d["rule"], d["pos"]))
    bf = best_found(s, t, c); D.append(("BF", bf[1]))
    out = {"site": s, "tree": t, "bf_from": bf[2], "bf_stored": bf[0], "scores": {}}
    full, rr = list(p.weather()), p.r_range
    main_day = p.day
    out["hours"] = [str(full[j].datetime) for j in rr]
    day2, g2, g1 = median_day(p); out["day2"] = [day2, g2, g1]

    def run(name, var):
        base = E.fields_steps(p, None, var); R = {}
        for dn, pos in D:
            f = E.fields_steps(p, pos, var)
            if name == "LATE":
                d = base["tmrt_steps"] - f["tmrt_steps"]
                R[dn] = {"late": {k: float(d[7:].mean(0)[m].mean()) if m.any() else None for k, m in Z.items()},
                         "all": {k: float(d.mean(0)[m].mean()) if m.any() else None for k, m in Z.items()},
                         "main": float(d[:7].mean(0)[Z["A"]].mean())}
            else:
                d = base["tmrt"] - f["tmrt"]
                R[dn] = {k: float(d[m].mean()) if m.any() else None for k, m in Z.items()}
        out["scores"][name] = R
    run("V0", {}); run("T30", {"trans": 0.30}); run("ISO", {"aniso": False})
    p.r_range = range(rr[0], rr[0] + 10); run("LATE", {}); out["late_hours"] = [str(full[j].datetime) for j in p.r_range]; p.r_range = rr
    p._weather_mem = half_weather(full); run("HALF", {}); out["half_hours"] = [str(p._weather_mem[j].datetime) for j in rr]
    if day2 != main_day:
        p.day, p._weather_mem = day2, None; run("DAY2", {}); out["day2_hours"] = [str(p.weather()[j].datetime) for j in rr]
    return out


def check(s, t):
    c = [c for c in E.e12.configs() if (c["site"], c["tree"]) == (s, t)][0]
    p = E.L.load_problem(s, t); Z = zone_masks(s, p); base = E.fields_steps(p, None, {})
    ru = Rules(s, t, p, p.cand_greedy.astype(bool).copy(), base)
    R = json.loads((E.RULES / f"{s}__{t}.json").read_text())["designs"]
    for rule in SIX:
        for d in [d for d in R if d["rule"] == rule][:2]:
            pos = ru.make(rule, d["seed"]); same = sorted(map(tuple, d["pos"])) == sorted(pos)
            print(rule, d["seed"], "same design" if same else f"DIFFERENT ({len(set(map(tuple, d['pos'])) & set(pos))}/10 shared)", flush=True)
    d = [d for d in R if d["rule"] == "sunny_row"][0]
    m = score(p, Z, base, d["pos"], {})[0]
    print("cool_A", m["A"], "stored", d["cool_A"]); print("greedy", score(p, Z, base, c["greedy"], {})[0], c["greedy_A_ref"])
    road = carriageway(s, p); print("carriageway share of ground", float(road[p.area_A].mean()), "of candidates", float(road[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]][p.cand_greedy.astype(bool)].mean()))
    b = best_found(s, t, c); print("best found", b[0], b[2]); print("median day", median_day(p), "main", p.day, "window", [str(p.weather()[j].datetime) for j in p.r_range])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--stage", default="AB"); ap.add_argument("--only", nargs=2); ap.add_argument("--check", nargs=2)
    a = ap.parse_args()
    assert os.environ.get("MS_TREE_GROUND") == "0", "set MS_TREE_GROUND=0 (corrected kernel)"
    if a.check: check(*a.check); sys.exit()
    OUT.mkdir(exist_ok=True)
    cs = E.e12.configs(); assert len(cs) == 332, len(cs)
    if a.only: cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    for k, c in enumerate(cs):
        if not a.only and k % a.parts != a.part: continue
        for st, fn in (("A", stage_a), ("B", stage_b)):
            f = OUT / f"{st}__{c['site']}__{c['tree']}.json"
            if st not in a.stage or f.exists(): continue
            t0 = time.time()
            try: r = fn(c); r["sec"] = time.time() - t0
            except Exception: r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
            g = f if "error" not in r else f.with_suffix(".err")
            g.with_suffix(".tmp").write_text(json.dumps(r)); g.with_suffix(".tmp").replace(g)
            print(st, c["site"], c["tree"], round(r.get("sec", -1)), "ERR" if "error" in r else "", flush=True)
