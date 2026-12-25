# -*- coding: utf-8 -*-
"""Second plantable-ground run. Protocol: plantable2_PROTOCOL.md (fixed before any run). Environment as plantable.py.
    python plantable2.py --part k --parts N [--stage C|D] [--only SITE TREE] [--rev]"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy import ndimage
import plantable as PL
E, SZ, RG, N = PL.E, PL.SZ, PL.RG, PL.N
OUT1, OUT = PL.OUT, PL.HERE / "plantable2_out"
UNT = ["sunny_row", "edge_row", "max_canopy", "even_spread", "random"]
TAR = ["building_side"] + PL.STREET + PL.FRONT
STREET, FRONT = PL.STREET, ["building_side"] + PL.FRONT


class Rules2(PL.Rules):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.kerb = self.kerb & self.street

    def make2(self, rule, seed):
        G = self.G; full = self.p.clip_rows[0], self.p.clip_cols[0]
        zone = self.street if rule in STREET else self.front
        if rule in ("street_random", "front_random"):
            g = self.rng("strand" if rule == "street_random" else "frontr", seed); a = []
            for _ in range(20):
                b = self.rand(zone, g); a = b if len(b) > len(a) else a
                if len(a) == N: break
            pos = [(v // G.w, v % G.w) for v in a]
        else: pos = [(y - full[0], x - full[1]) for y, x in self.make(rule, seed)]
        done = len(pos)
        if done < N:
            free = G.free0.copy()
            for y, x in pos: free = G.block(free, y * G.w + x)
            d = ndimage.distance_transform_edt(~zone) if zone.any() else np.zeros(zone.shape)
            while len(pos) < N and free.any():
                k = int(np.argmin(np.where(free, d - 1e-6 * self.sun, np.inf))); pos.append(divmod(k, G.w)); free = G.block(free, k)
        ys, xs = np.array(pos, int).T if pos else (np.array([], int),) * 2
        return [tuple(int(v) for v in q) for q in self.p.to_full(ys, xs)] if len(pos) else [], N - done


def masks(s, p, road):
    Z = PL.zone_masks(s, p)
    Z["Rw"], Z["Pw"], Z["Aw"] = Z["R"] & ~road, Z["P"] & ~road, Z["A"] & ~road
    Z["OR"], Z["OP"] = Z["A"] & ~Z["R"], Z["A"] & ~Z["P"]
    return Z


def stage_c(c):
    s, t = c["site"], c["tree"]; p = E.L.load_problem(s, t); road = PL.carriageway(s, p); Z = masks(s, p, road)
    A1 = json.loads((OUT1 / f"A__{s}__{t}.json").read_text()); B1 = json.loads((OUT1 / f"B__{s}__{t}.json").read_text())
    base = E.fields_steps(p, None, {}); cand0 = p.cand_greedy.astype(bool).copy(); memo = {}
    clip = lambda a: a[p.clip_rows[0]:p.clip_rows[1], p.clip_cols[0]:p.clip_cols[1]]
    out = {"site": s, "tree": t, "lat": float(p.lat), "n": {k: int(m.sum()) for k, m in Z.items()}, "designs": []}

    def add(g, name, seed, pos, fill=0):
        key = tuple(sorted(map(tuple, pos))); r = {"g": g, "d": name, "s": seed, "pos": [list(q) for q in pos], "ok": PL.ok(p, pos), "fill": fill}
        if r["ok"]:
            if key not in memo: memo[key] = PL.score(p, Z, base, pos, {})[0]
            r.update(memo[key])
        out["designs"].append(r); return r
    old = {}
    for d in A1["designs"]:
        if d["g"] == "M": old[d["d"], d["s"]] = d
    M = cand0 & ~clip(road)
    for d in ("GM", "ZM", "SM"):
        if (d, -1) in old: add("M", d, -1, old[d, -1]["pos"])
    for nm, z in (("SWM", "Rw"), ("ZWM", "Pw")):
        if Z[z].sum() >= SZ.MIN_CELLS: add("M", nm, -1, PL.with_mask(p, M, lambda: PL.greedy_over(p, Z[z])[0]))
    ru = Rules2(s, t, p, M, base, road)
    for r in UNT:
        for sd in range(5): add("M", r, sd, old[r, sd]["pos"])
    for r in TAR:
        for sd in range(5): add("M", r, sd, *ru.make2(r, sd))
    ins = np.zeros_like(Z["A"]); k = int(round(50 / float(p.pix))); ins[k:-k, k:-k] = True
    I = M & clip(ins); out["cand_I"] = int(I.sum())
    if I.sum() >= 50:
        for nm, z in (("GM", "A_in"), ("ZM", "P_in"), ("SM", "R_in")):
            if Z[z].sum() >= SZ.MIN_CELLS: add("I", nm, -1, PL.with_mask(p, I, lambda: PL.greedy_over(p, Z[z])[0]))
        ri = Rules2(s, t, p, I, base, road)
        for sd in range(3):
            for r in UNT: add("I", r, sd, ri.make(r, sd))
            for r in TAR: add("I", r, sd, *ri.make2(r, sd))
    rr = [d for d in PL.valid(s, t)]; J = {}
    for d in rr: J.setdefault(d["rule"], []).append(d)
    b = max(J, key=lambda q: np.mean([d["cool_A"] for d in J[q]])); out["best_tier1"] = b
    for d in J[b]: add("O", "rule", d["seed"], d["pos"])
    add("O", "greedy", -1, c["greedy"]); add("O", "policy", -1, c["policy"]); add("O", "BF", -1, PL.best_found(s, t, c)[1])
    W = cand0 & ~clip(PL.carriageway(s, p, 2.0))
    if W.sum() >= 50:
        rw = Rules2(s, t, p, W, base, PL.carriageway(s, p, 2.0))
        for r in STREET + FRONT: add("W", r, 0, *rw.make2(r, 0))
    # C4: off-sample scores of the best targeted rule where its first-seed design is new
    X = []; T = {}
    for d in out["designs"]:
        if d["g"] == "M" and d["ok"]: T.setdefault(d["d"], []).append(d)
    for z, L in (("R", STREET), ("P", FRONT)):
        q = [r for r in L if r in T]
        if not q: continue
        r = max(q, key=lambda r: np.mean([d[z] for d in T[r]])); f = T[r][0]; o = [d for d in A1["designs"] if d["g"] == "M" and d["d"] == r and d["ok"]]
        same = bool(o) and sorted(o[0]["pos"]) == sorted(f["pos"]) and r + "_M" in B1["scores"]["V0"]
        out["best_" + z] = [r, same]; X += [] if same else [(z, r, f["pos"])]
    out["off"] = {}
    if X:
        full, rg, day = list(p.weather()), p.r_range, p.day; Zs = {k: Z[k] for k in "APR"}

        def run(name, var):
            bs = E.fields_steps(p, None, var); R = {}
            for z, r, pos in X:
                f = E.fields_steps(p, pos, var)
                if name == "LATE":
                    d = bs["tmrt_steps"] - f["tmrt_steps"]; R[r] = {"late": {k: float(d[7:].mean(0)[m].mean()) for k, m in Zs.items() if m.any()}, "all": {k: float(d.mean(0)[m].mean()) for k, m in Zs.items() if m.any()}}
                else: d = bs["tmrt"] - f["tmrt"]; R[r] = {k: float(d[m].mean()) for k, m in Zs.items() if m.any()}
            out["off"][name] = R
        run("T30", {"trans": 0.30}); run("ISO", {"aniso": False})
        p.r_range = range(rg[0], rg[0] + 10); run("LATE", {}); p.r_range = rg
        p._weather_mem = PL.half_weather(full); run("HALF", {})
        d2 = PL.median_day(p)[0]
        if d2 != day: p.day, p._weather_mem = d2, None; run("DAY2", {})
    return out


def stage_d(c):
    s, t = c["site"], c["tree"]; C = json.loads((OUT / f"C__{s}__{t}.json").read_text())
    st = [d for d in C["designs"] if d["g"] == "I" and d["d"] == "GM" and d["ok"]]
    if not st: return {"site": s, "tree": t, "skip": True}
    p = E.L.load_problem(s, t); road = PL.carriageway(s, p); Z = masks(s, p, road); base = E.fields_steps(p, None, {}); m = Z["A_in"]
    cm = p.candidate_mask & ~road; k = int(round(50 / float(p.pix))); ins = np.zeros_like(cm); ins[k:-k, k:-k] = True; cm &= ins
    cand = np.argwhere(cm); rng = np.random.default_rng(0); cur, cv = [list(q) for q in st[0]["pos"]], st[0]["A_in"]; tr, ev = [cv], 0

    def propose(lr):
        for _ in range(500):
            i = int(rng.integers(len(cur)))
            if rng.random() < 0.6: y, x = cur[i][0] + int(rng.integers(-lr, lr + 1)), cur[i][1] + int(rng.integers(-lr, lr + 1))
            else: y, x = (int(v) for v in cand[int(rng.integers(len(cand)))])
            if not (0 <= y < cm.shape[0] and 0 <= x < cm.shape[1]) or not cm[y, x] or [y, x] == cur[i]: continue
            new = [list(q) for q in cur]; new[i] = [y, x]
            if p.spacing_ok(new): return new
    for rd in range(6):
        P = [q for q in (propose(8 if rd < 3 else 3) for _ in range(16)) if q]
        v = [float((base["tmrt"] - E.fields_steps(p, [tuple(a) for a in q], {})["tmrt"])[m].mean()) for q in P]; ev += len(P)
        if v and max(v) > cv: j = int(np.argmax(v)); cur, cv = P[j], v[j]
        tr.append(cv)
    return {"site": s, "tree": t, "start": st[0]["A_in"], "trace": tr, "evals": ev, "pos": cur}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--stage", default="CD"); ap.add_argument("--only", nargs=2); ap.add_argument("--rev", action="store_true"); a = ap.parse_args()
    assert os.environ.get("MS_TREE_GROUND") == "0"
    OUT.mkdir(exist_ok=True); cs = E.e12.configs(); assert len(cs) == 332
    if a.only: cs = [c for c in cs if (c["site"], c["tree"]) == tuple(a.only)]
    if a.rev: cs = cs[::-1]
    for st, fn in (("C", stage_c), ("D", stage_d)):
        if st not in a.stage: continue
        for _ in range(1 if a.only else 3):
            for c in cs[a.part:] + cs[:a.part]:     # claim by lock file, so machines and processes share the list
                f = OUT / f"{st}__{c['site']}__{c['tree']}.json"
                if f.exists() or f.with_suffix(".err").exists() or (st == "D" and not (OUT / f"C__{c['site']}__{c['tree']}.json").exists()): continue
                try: os.close(os.open(f.with_suffix(".lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError: continue
                t0 = time.time()
                try: r = fn(c); r["sec"] = time.time() - t0
                except Exception: r = {"site": c["site"], "tree": c["tree"], "error": traceback.format_exc()[-1500:]}
                g = f if "error" not in r else f.with_suffix(".err")
                g.with_suffix(".tmp").write_text(json.dumps(r)); g.with_suffix(".tmp").replace(g)
                print(st, c["site"], c["tree"], round(r.get("sec", -1)), "ERR" if "error" in r else "", flush=True)
