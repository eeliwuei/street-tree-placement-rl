# -*- coding: utf-8 -*-
"""Practice planting-rule baselines v2. Generates 10-tree designs for all
1,076 conditions; generation only, no physics evaluation.
Common constraints (as in training): plant only on candidate cells cand; pairwise distance >= crown diameter dia;
1 m grid. Tier 1 rules use only geometry and sun exposure (what planners actually have); tier 2 uses shade/heat
map analysis:
  tier 1
    sunny_row     evenly spaced rows in sunny places (Lachapelle et al. 2023): on "sunny candidates" (smoothed
                  sunfrac in the top 30 % of candidate cells) start at a random cell of the sunniest 10 % and grow a
                  straight chain: next tree at distance ~ sp (+-25 %) from the previous one, direction within 30 deg of
                  the row direction, >= 0.9*sp from all other planted trees; when a row end is blocked, extend from the
                  other end, otherwise start a new row in the remaining sunny candidates. sp = 2 x crown diameter
                  (sensitivity 1.5x, 3x).
    edge_row      rows along paving edges: as above, but restricted to candidate cells adjacent to non-candidate
                  ground (sidewalk/paving vs green boundary).
    building_side west and equator-facing side of buildings: candidate cells 2-6 m from a building with the building
                  east or poleward of the tree (north in the northern hemisphere, south in the southern), chosen in
                  order of smoothed sun exposure (respecting spacing); falls back to sunny candidates.
    max_canopy    maximum new canopy cover: number of "ground cells without existing canopy or buildings" inside the
                  crown disc (radius dia/2) of each cell, chosen greedily (respecting spacing, non-overlapping crowns).
    even_spread   even distribution: k-means (k=10) over candidate cells (excluding cells < dia from the frame),
                  centroids snapped in turn to the nearest candidate cell that respects spacing.
    random        uniform random candidate cells (drawn one by one, respecting spacing).
  tier 2
    shade_area    maximum shaded area (unweighted): greedily pick the candidate cell that newly shades the most
                  "W>0 ground cells x time steps" (using the SOLWEIG shadow kernel K).
    hotspot       hotspots first: candidate cells in order of baseline Tmrt (tbase, smoothed), respecting spacing.
Randomness: sunny_row, edge_row, max_canopy, even_spread, random, building_side 5 seeds each (random tie-breaking);
shade_area and hotspot are deterministic (1 design).
Held-out conditions additionally get the sunny_row spacing sensitivity sp = 1.5x, 3x crown diameter (5 seeds each).
Tier 1 rules and hotspot do not use cells < dia from the clip frame edge (shade would fall outside the analysis
area); random and shade_area use all candidate cells.
If fewer than 10 trees fit, stop and record n<10 (excluded and counted in the analysis).
Outputs (written to .tmp, then renamed): rules_v2_designs.jsonl; rules_v2_manifest.json (designs per condition +
script hash)."""
import hashlib, json, re, sys, zlib, math
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter, binary_dilation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tree_rl_paths import ROOT, data_path  # noqa: E402
POL = ROOT / "policy"                 # policy code and site registry (in the repository)
POLD = data_path("policy")            # exported conditions (data)
sys.path.insert(0, str(POL))
import train_policy as TP   # unmodified original
HERE = Path(__file__).resolve().parent
N, SEEDS = 10, 5
VER = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]
dev = torch.device("cpu")
reg = json.loads((POL / "registry_all_v3.json").read_text())
held = {tuple(k) for k in json.loads((HERE.parent / "exit/split_v1.json").read_text())["held_out"]}
sites = ["jarntorget", "kronhuset", "bilbao_w1", "bilbao_w2", "athens"] + [k for k, v in reg.items() if v["role"] in ("train", "test")]
only = sys.argv[1:]
tag = "rules_v2" if not only else "rules_v2_test"


class Grid:
    def __init__(self, z):
        self.cand = z["cand"].astype(bool)
        self.h, self.w = self.cand.shape
        self.dia = float(z["dia"])
        self.Y, self.X = np.mgrid[0:self.h, 0:self.w]
        d = int(math.ceil(self.dia))
        inner = np.zeros_like(self.cand); inner[d:self.h - d, d:self.w - d] = True
        self.inner = self.cand & inner
        self.free0 = self.cand.copy()

    def dist(self, a):
        y, x = divmod(a, self.w)
        return np.sqrt((self.Y - y) ** 2 + (self.X - x) ** 2)

    def block(self, free, a):
        free &= self.dist(a) >= self.dia - 1e-9
        return free


def pick_ranked(G, score, allowed, rng, n=N, fallback=None):
    """Pick in descending order of score (tiny random tie-break), respecting spacing; fall back to fallback when allowed is exhausted."""
    free = G.free0.copy(); out = []
    noise = rng.random(score.shape) * 1e-6
    for _ in range(n):
        m = free & allowed
        if not m.any() and fallback is not None: m = free & fallback
        if not m.any(): break
        sc = np.where(m, score + noise, -np.inf)
        a = int(np.argmax(sc)); out.append(a); free = G.block(free, a)
    return out


def chain_row(G, allowed, sun, rng, sp, fallback):
    """Straight chained rows."""
    free = G.free0.copy(); chosen = []
    top = allowed & (sun >= np.quantile(sun[allowed], 0.9)) if allowed.any() else allowed
    def new_start():
        m = free & top
        if not m.any(): m = free & allowed
        if not m.any(): m = free & fallback
        if not m.any(): return None
        idx = np.flatnonzero(m); return int(rng.choice(idx))
    def far_ok(a_mask):
        ok = a_mask.copy()
        for c in chosen: ok &= G.dist(c) >= 0.9 * sp
        return ok
    row = []  # trees of the current row (in order)
    heading = None
    while len(chosen) < N:
        if not row:
            a = new_start()
            if a is None: break
            chosen.append(a); row = [a]; free = G.block(free, a); heading = None; continue
        placed = False
        for end, hd in ((row[-1], heading), (row[0], None if heading is None else heading + math.pi)):
            base = free & far_ok(allowed if (free & allowed).any() else fallback)
            d = G.dist(end)
            m = base & (np.abs(d - sp) <= 0.25 * sp)
            if hd is not None:
                ey, ex = divmod(end, G.w)
                ang = np.arctan2(G.Y - ey, G.X - ex)
                diff = np.abs((ang - hd + math.pi) % (2 * math.pi) - math.pi)
                m &= diff <= math.radians(30)
            if m.any():
                sc = np.where(m, -np.abs(d - sp) + 1e-3 * sun + rng.random(d.shape) * 1e-6, -np.inf)
                a = int(np.argmax(sc)); ay, ax = divmod(a, G.w); ey, ex = divmod(end, G.w)
                h = math.atan2(ay - ey, ax - ex)
                chosen.append(a); free = G.block(free, a)
                if end == row[-1]:
                    row.append(a); heading = h
                else:
                    row.insert(0, a)
                    if heading is None: heading = h + math.pi
                placed = True; break
        if not placed:
            row = []   # start a new row
    return chosen


def kmeans_spread(G, rng):
    pts = np.argwhere(G.inner if G.inner.any() else G.cand).astype(float)
    if len(pts) > 20000: pts = pts[rng.choice(len(pts), 20000, replace=False)]
    cen = pts[rng.choice(len(pts), N, replace=False)]
    for _ in range(40):
        lab = np.argmin(((pts[:, None, :] - cen[None]) ** 2).sum(-1), 1)
        new = np.array([pts[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(N)])
        if np.allclose(new, cen): break
        cen = new
    free = G.free0.copy(); out = []
    allowed = G.inner if G.inner.any() else G.cand
    for cy, cx in cen[rng.permutation(N)]:
        m = free & allowed
        if not m.any(): m = free
        if not m.any(): break
        d = (G.Y - cy) ** 2 + (G.X - cx) ** 2
        a = int(np.argmin(np.where(m, d, np.inf))); out.append(a); free = G.block(free, a)
    return out


lines, manifest = [], {}
for site in sites:
    for tree in ("small", "large"):
        key = f"{site}__{tree}"
        if only and key not in only: continue
        f = POLD / "exported_fix2" / f"{key}.npz"
        z = np.load(f)
        G = Grid(z)
        s = TP.Site(f, dev)
        assert s.h == G.h and s.w == G.w
        rec = []
        def emit(rule, tier, seed, acts, **kw):
            rec.append({"site": site, "tree": tree, "rule": rule, "tier": tier, "seed": seed, "pos": s.to_full(acts), "n": len(acts), "ver": VER, **kw})
        ground = z["area_A"].astype(bool)
        sun = uniform_filter(z["sunfrac"].astype(float), 5)
        allowed1 = G.inner
        sunny = allowed1 & (sun >= np.quantile(sun[allowed1], 0.7)) if allowed1.any() else allowed1
        edge = G.cand & binary_dilation(ground & ~G.cand) & allowed1
        lat = float(z["climate"][0])
        bld = z["bh"] > 0.5
        near_w = np.zeros_like(bld); near_p = np.zeros_like(bld)
        for k in range(2, 7):
            near_w[:, :-k] |= bld[:, k:]                 # building k cells east of the tree -> tree on the west side
            if lat >= 0: near_p[k:, :] |= bld[:-k, :]    # northern hemisphere: building north of the tree -> tree on the equator (south) side
            else: near_p[:-k, :] |= bld[k:, :]
        bside = allowed1 & (near_w | near_p)
        r = G.dia / 2
        rr = int(math.ceil(r)); yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; disk = (yy ** 2 + xx ** 2) <= r * r + 1e-9
        openg = ground & (z["cdsm"] <= 0.5) & (~bld)
        from scipy.ndimage import convolve
        canopy_gain = convolve(openg.astype(float), disk.astype(float), mode="constant")
        for seed in range(SEEDS):
            rng = lambda tag_: np.random.default_rng(zlib.crc32(f"r2|{site}|{tree}|{tag_}|{seed}".encode()))
            sp = 2.0 * G.dia
            emit("sunny_row", 1, seed, chain_row(G, sunny, sun, rng("row"), sp, G.cand), sp_factor=2.0)
            emit("edge_row", 1, seed, chain_row(G, edge if edge.any() else sunny, sun, rng("edge"), sp, G.cand), sp_factor=2.0, edge_cells=int(edge.sum()))
            emit("building_side", 1, seed, pick_ranked(G, sun, bside, rng("bside"), fallback=sunny if sunny.any() else G.cand), bside_cells=int(bside.sum()))
            emit("max_canopy", 1, seed, pick_ranked(G, canopy_gain, allowed1, rng("canopy"), fallback=G.cand))
            emit("even_spread", 1, seed, kmeans_spread(G, rng("km")))
            g = rng("rand"); free = G.free0.copy(); acts = []
            for _ in range(N):
                idx = np.flatnonzero(free)
                if len(idx) == 0: break
                a = int(g.choice(idx)); acts.append(a); free = G.block(free, a)
            emit("random", 1, seed, acts)
            if (site, tree) in held:
                for fac in (1.5, 3.0):
                    emit(f"sunny_row_sp{fac}", 1, seed, chain_row(G, sunny, sun, rng(f"row{fac}"), fac * G.dia, G.cand), sp_factor=fac)
        # tier 2
        emit("hotspot", 2, 0, pick_ranked(G, uniform_filter(z["tbase"].astype(float), 5), allowed1, np.random.default_rng(0), fallback=G.cand))
        s.W = ((s.W > 0).float() * s.ground[None])
        u = torch.zeros(1, s.nt, s.h, s.w); free = torch.as_tensor(G.free0.copy()); acts = []
        for _ in range(N):
            if not bool(free.any()): break
            M = s.marginal(u)[0].masked_fill(~free, -1.0)
            a = int(M.flatten().argmax()); acts.append(a)
            u = s.stamp(u, torch.tensor([a])); free = torch.as_tensor(G.block(free.numpy().copy(), a))
        emit("shade_area", 2, 0, acts)
        lines += rec; manifest[key] = len(rec)
        print(key, len(rec), min(d["n"] for d in rec), flush=True)
tmp = HERE / f"{tag}_designs.jsonl.tmp"
tmp.write_text("".join(json.dumps(d) + "\n" for d in lines))
tmp.replace(HERE / f"{tag}_designs.jsonl")
(HERE / f"{tag}_manifest.json").write_text(json.dumps({"ver": VER, "counts": manifest}))
print("done", len(lines), "designs", VER)
