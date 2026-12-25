"""Rasters and trunk positions for the layout figure (no simulation): python layout_plantable.py SITE TREE"""
import json, sys
import numpy as np
import plantable as PL
E = PL.E; s, t = sys.argv[1:3]; p = E.L.load_problem(s, t); Z = PL.zone_masks(s, p)
A = json.loads((PL.OUT / f"A__{s}__{t}.json").read_text()); D = {}
for d in A["designs"]:
    if d["g"] == "M" and d["ok"] and d["d"] not in D: D[d["d"]] = d
np.savez_compressed(PL.HERE / f"layoutM_{s}__{t}.npz", building=~p.ground_full, canopy=p.cdsm > 0, A=Z["A"], P=Z["P"], R=Z["R"], road=PL.carriageway(s, p), dia=float(p.dia), designs=json.dumps(D))
