# -*- coding: utf-8 -*-
"""Step 2: store the input features and truth of each LiDAR city as training arrays.

    data/<city>_X.npy   float16 [C, H, W]   features (features.CHANNELS)
    data/<city>_Y.npz   can (1 canopy / 0 not canopy / 255 no data), h (truth canopy height, m),
                        struct (LiDAR structures, point-cloud cities only, else 255), ext (vegetation test reliable)
    data/index.json     per city: split, Koppen, shape, truth statistics
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import features as F  # noqa: E402


def main():
    C.DATA.mkdir(parents=True, exist_ok=True)
    idx_f = C.DATA / "index.json"
    idx = json.loads(idx_f.read_text(encoding="utf-8")) if idx_f.exists() else {}
    cities = sys.argv[1:] or list(C.CITIES)
    for city in cities:
        g = C.window_grid(city)
        d = C.WORK / C.wkey(city, g)
        if not (d / "truth.npz").exists() or not (d / "s2.npz").exists():
            print(city, "missing inputs/truth, skipped")
            continue
        inp, s2 = F.load_window(d)
        X = F.build(inp, s2)
        zt = np.load(d / "truth.npz", allow_pickle=False)
        T = {k: zt[k] for k in zt.files}
        tm = json.loads(str(T["meta"]))
        valid = T["valid"].astype(bool)
        veg = T["cdsm"] > 0
        thin = 0.0
        if C.CITIES[city]["provider"] == "ept":
            # point-cloud cities: remove 1-2 m wide linear "vegetation" (wires, overhead lines, wall tops; thin lines
            # along streets in the truth maps, see RESULTS.md). A 3x3 opening gives solid canopy cores, a 1-cell
            # dilation restores crown edges; what remains as thin lines only is removed.
            from scipy import ndimage
            core = ndimage.binary_opening(veg, structure=np.ones((3, 3), bool))
            clean = ndimage.binary_dilation(core, structure=np.ones((3, 3), bool)) & veg
            thin = float(1 - clean.sum() / max(veg.sum(), 1))
            veg = clean
        can = np.where(valid, veg.astype(np.uint8), 255).astype(np.uint8)
        h = np.where(valid & veg, T["cdsm"], 0).astype(np.float16)
        if C.CITIES[city]["provider"] == "ept":
            st = np.where(valid, T["struct"].astype(np.uint8), 255).astype(np.uint8)
        else:
            st = np.full(can.shape, 255, np.uint8)
        np.save(C.DATA / f"{city}_X.npy", X)
        np.savez_compressed(C.DATA / f"{city}_Y.npz", can=can, h=h, struct=st)
        split = C.CITIES[city]["split"]
        if thin > 0.5:
            # quality rule fixed in advance: more than half of the "vegetation" cells are thin lines -> the vegetation
            # test failed (leaf-off season + low point density); not used for training
            split = "excluded"
        idx[city] = dict(split=split, thin_line_share=round(thin, 4), koppen=C.CITIES[city]["koppen"], shape=list(can.shape),
                         provider=C.CITIES[city]["provider"], valid=float(valid.mean()),
                         canopy_frac=float((can == 1).sum() / max((can != 255).sum(), 1)),
                         low_frac=float(((can == 1) & (h < 4)).sum() / max((can != 255).sum(), 1)),
                         struct_frac=float((st == 1).sum() / max((st != 255).sum(), 1)) if (st != 255).any() else None,
                         truth_meta={k: v for k, v in tm.items() if k != "class_hist"})
        print(city, idx[city]["canopy_frac"], idx[city]["low_frac"], X.shape, flush=True)
    idx_f.write_text(json.dumps(idx, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
