# -*- coding: utf-8 -*-
"""Export what the layout figure needs (no SOLWEIG): building, existing canopy, pedestrian zone, area A and the
trunk positions of greedy, the policy and every valid rule design, for the conditions given on the command line.
    python layout_export.py g3_nairobi_t0900_0900 small g3_sydney_t0600_0900 small
Writes layout_<site>__<tree>.npz (rasters cropped to area A's bounding box, positions shifted to the crop)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ped_eval as E  # noqa: E402
import ped_rules as PR  # noqa: E402

args = sys.argv[1:]
cfg = {(c["site"], c["tree"]): c for c in E.e12.configs()}
for s, t in zip(args[::2], args[1::2]):
    c = cfg[(s, t)]
    p = E.L.load_problem(s, t)
    P = E.ped_mask(p)
    ys, xs = np.where(p.area_A)
    r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = lambda a: np.asarray(a)[r0:r1, c0:c1]
    shift = lambda pos: (np.asarray(pos, int).reshape(-1, 2) - [r0, c0]).tolist()
    rules = {}
    for d in PR.valid_designs(s, t):
        rules.setdefault(d["rule"], []).append(shift(d["pos"]))
    np.savez_compressed(HERE / f"layout_{s}__{t}.npz", building=crop(~p.ground_full), canopy=crop(p.cdsm > 0),
                        P=crop(P), A=crop(p.area_A), pix=float(p.pix), dia=float(p.dia),
                        greedy=np.array(shift(c["greedy"])), policy=np.array(shift(c["policy"])),
                        rules=json.dumps(rules))
    print(s, t, r1 - r0, c1 - c0, flush=True)
