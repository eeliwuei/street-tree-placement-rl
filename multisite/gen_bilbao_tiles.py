# -*- coding: utf-8 -*-
"""Cut the 3 km x 3 km Bilbao demo data into many 300 m sites and write them to generated_sites.json.

Rule (statistics on the native 2.5 m / 5 m rasters): building fraction 0.10-0.60, DEM minimum >= 3 m (keeps the
river out; the data have no water layer), DEM relief <= 40 m. Four grids (offsets 0 / 150 m), so neighbouring
sites may overlap by half.
Held-out sites: 3 tiles of the base grid drawn with a fixed seed; tiles that overlap them are left out of training.
    python multisite/gen_bilbao_tiles.py        (solweig environment, $TREE_RL_PY_SOLWEIG)
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tree_rl_paths import data_path  # noqa: E402

SRC = data_path("solweig_demos", "data", "bilbao")
X0, Y0, X1, Y1, T = 499600, 4794000, 502600, 4797000, 300
EXISTING = {(499600, 4795500), (501100, 4796400)}          # bilbao_w1, bilbao_w2

b, c, d = (rasterio.open(SRC / n) for n in ("BDSM.tif", "CDSM.tif", "DEM.tif"))
tiles = []
for ox in (0, 150):
    for oy in (0, 150):
        for x in range(X0 + ox, X1 - T + 1, T):
            for y in range(Y0 + oy, Y1 - T + 1, T):
                if (x, y) in EXISTING:
                    continue
                rd = lambda s: s.read(1, window=from_bounds(x, y, x + T, y + T, s.transform)).astype(float)
                B, D = rd(b), rd(d)
                bf = float((B >= 2).mean())
                if 0.10 <= bf <= 0.60 and np.nanmin(D) >= 3 and np.nanmax(D) - np.nanmin(D) <= 40:
                    tiles.append(dict(x=x, y=y, base=(ox == 0 and oy == 0), building=bf, canopy=float((rd(c) > 0).mean())))
rng = np.random.default_rng(42)
base = [t for t in tiles if t["base"]]
held = [base[i] for i in rng.choice(len(base), 3, replace=False)]
overlap = lambda p, q: abs(p["x"] - q["x"]) < T and abs(p["y"] - q["y"]) < T
out = {}
for t in tiles:
    role = "test" if t in held else ("drop" if any(overlap(t, h) for h in held) else "train")
    if role == "drop":
        continue
    name = f"bilbao_t{t['x'] - X0:04d}_{t['y'] - Y0:04d}"
    out[name] = dict(kind="bilbao", window=[t["x"], t["y"], t["x"] + T, t["y"] + T], role=role,
                     met_file="solweig_demos/data/bilbao/bilbao_2021.epw", building=round(t["building"], 3),
                     canopy=round(t["canopy"], 3), label=f"Bilbao tile {t['x'] - X0},{t['y'] - Y0} (resampled to 1 m)")
f = HERE / "generated_sites.json"
old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
old = {k: v for k, v in old.items() if v.get("kind") != "bilbao"}
old.update(out)
f.write_text(json.dumps(old, indent=1), encoding="utf-8")
print(len(tiles), "tiles pass;", sum(v["role"] == "train" for v in out.values()), "train,",
      sum(v["role"] == "test" for v in out.values()), "test")
