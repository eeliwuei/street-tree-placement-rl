# -*- coding: utf-8 -*-
"""Input features: stack inputs.npz (the generator's global layers) + s2.npz (Sentinel-2 composite) into a 1 m
multi-channel array.

Training (LiDAR cities) and inference (46 global cities) use the same function, so the model always sees inputs with
the same definition. Only globally available data are used; no imagery that exists for single cities only.
"""
from __future__ import annotations

import numpy as np

WC_CLASSES = [10, 20, 30, 40, 50, 60, 80, 90]          # tree, shrub, grass, cropland, built-up, bare, water, wetland (95 mangrove merged into 90)
S2_NAMES = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
CHANNELS = (["chm_v2", "chm_v1", "chm_v2_valid", "bld", "bld_h", "bld_dist", "water"]
            + [f"wc{c}" for c in WC_CLASSES] + [f"s2_{b}" for b in S2_NAMES] + ["ndvi", "ndwi", "ndbi",
                                                                                "chm_v2_max5", "chm_v2_mean9"])


def upsample10(a, shape):
    """10 m -> 1 m bilinear (scipy zoom, order 1), cropped to the target size."""
    from scipy import ndimage
    fy, fx = shape[0] / a.shape[-2], shape[1] / a.shape[-1]
    out = ndimage.zoom(a, (fy, fx), order=1, mode="nearest", grid_mode=True)
    return out[: shape[0], : shape[1]]


def build(inp: dict, s2: dict) -> np.ndarray:
    """Return a float16 array [C, H, W] (not normalised; the training script normalises with training-city statistics)."""
    from scipy import ndimage
    v2 = inp["chm_v2"].astype(np.float32)
    v1 = inp["chm_v1"].astype(np.float32)
    v2ok = v2 >= 0
    v2 = np.where(v2ok, v2, 0.0)
    v1 = np.where(v1 >= 0, v1, 0.0)
    bld = inp["bld"].astype(np.float32)
    hgt = np.clip(inp["hgt"].astype(np.float32), 0, 100) / 10.0
    dist = ndimage.distance_transform_edt(~inp["bld"].astype(bool)) if inp["bld"].any() else np.full(v2.shape, 50.0)
    dist = np.clip(dist, 0, 30).astype(np.float32) / 10.0
    water = inp["water"].astype(np.float32)
    wc = inp["wc"].astype(np.int16)
    wc = np.where(wc == 95, 90, wc)
    chans = [v2 / 10.0, v1 / 10.0, v2ok.astype(np.float32), bld, hgt, dist, water]
    chans += [(wc == c).astype(np.float32) for c in WC_CLASSES]
    B = s2["bands"].astype(np.float32)
    up = np.stack([upsample10(B[i], v2.shape) for i in range(B.shape[0])])
    up = np.clip(up, 0, 1.5)
    chans += list(up * 5.0)                            # reflectance about 0-0.3 -> 0-1.5
    blue, green, red, nir, swir = up[0], up[1], up[2], up[3], up[8]
    eps = 1e-4
    chans.append((nir - red) / (nir + red + eps))
    chans.append((green - nir) / (green + nir + eps))
    chans.append((swir - nir) / (swir + nir + eps))
    chans.append(ndimage.maximum_filter(v2, size=5) / 10.0)
    chans.append(ndimage.uniform_filter(v2, size=9) / 10.0)
    X = np.stack(chans).astype(np.float16)
    assert X.shape[0] == len(CHANNELS), (X.shape, len(CHANNELS))
    return X


def load_window(d):
    """d = work/<window key> (or work/global/<key>). Returns (inputs dict, s2 dict)."""
    zi = np.load(d / "inputs.npz", allow_pickle=False)
    zs = np.load(d / "s2.npz", allow_pickle=False)
    return {k: zi[k] for k in zi.files}, {k: zs[k] for k in zs.files}
