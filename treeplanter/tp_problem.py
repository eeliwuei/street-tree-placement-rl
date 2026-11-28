# -*- coding: utf-8 -*-
"""Headless (no QGIS) reproduction of the TreePlanter v1.0 optimisation problem.

Ported from UMEP-processing (GPL-3.0, https://github.com/UMEP-dev/UMEP-processing):
  functions/TreeGenerator/makevegdems.py, util/SEBESOLWEIGCommonFiles/shadowingfunction_wallheight_23.py,
  functions/TreePlanter/TreePlanter/{TreePlanterClasses,TreePlanterPrepare,TreePlanterTreeshade}.py,
  postprocessor/treeplanter_algorithm.py.
This file is therefore GPL-3.0 as well. See SPEC.md for the description and the list of deviations.

Physics evaluator: the open `solweig` Python package (not UMEP's QGIS SOLWEIG).

Coordinates: every public function takes/returns tree positions as (row, col) in the FULL raster
(269 x 335 for the Järntorget test data). Internally the TreePlanter "clipped" window is used.

    from tp_problem import TPProblem
    p = TPProblem(tree=(5, 3, 2), hours=(9, 16))      # small tree, 09:00-16:00 (end exclusive)
    p.objective([(120, 200), (130, 210)])               # TreePlanter objective, K * pixel * timestep
    p.solweig_check([(120, 200), (130, 210)])           # rerun SOLWEIG with the trees in the CDSM
"""
from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tree_rl_paths import data_path  # noqa: E402

DATA_DIR = data_path("treeplanter", "download", "TreePlanterTestData")
CACHE_DIR = data_path("treeplanter", "cache")

# Tree sizes of Table 1 in Wallenberg et al. (2022): (height, canopy diameter, trunk zone height) in m
TREE_SIZES = {"small": (5.0, 3.0, 2.0), "medium": (8.0, 5.0, 2.0), "large": (12.0, 7.0, 3.0),
              "qgis_default": (10.0, 5.0, 3.0)}


# --------------------------------------------------------------------------------------
# small I/O helpers
# --------------------------------------------------------------------------------------
def read_raster(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float64), src.transform, src.crs


def read_shp_polygons(path):
    """Minimal ESRI shapefile reader (polygon types 5/15/25) -> list of shapely Polygons."""
    from shapely.geometry import Polygon
    b = Path(path).read_bytes()
    pos, polys = 100, []
    while pos + 8 <= len(b):
        _, clen = struct.unpack(">ii", b[pos:pos + 8])
        rec = b[pos + 8: pos + 8 + 2 * clen]
        pos += 8 + 2 * clen
        stype = struct.unpack("<i", rec[:4])[0]
        if stype not in (5, 15, 25):
            continue
        nparts, npts = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack("<%di" % nparts, rec[44:44 + 4 * nparts])) + [npts]
        off = 44 + 4 * nparts
        pts = np.frombuffer(rec[off: off + 16 * npts], dtype="<f8").reshape(-1, 2)
        rings = [pts[parts[i]:parts[i + 1]] for i in range(nparts)]

        def signed_area(r):
            return 0.5 * np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])

        outers = [r for r in rings if signed_area(r) < 0]      # shapefile: outer rings are clockwise
        holes = [r for r in rings if signed_area(r) >= 0]
        if not outers:
            outers, holes = rings, []
        for o in outers:
            shell = Polygon(o)
            mine = [h for h in holes if shell.contains(Polygon(h).representative_point())]
            polys.append(Polygon(o, [h for h in mine]))
    return polys


# --------------------------------------------------------------------------------------
# tree model: port of functions/TreeGenerator/makevegdems.py
# --------------------------------------------------------------------------------------
def imcircle(n):
    """Port of makevegdems.imcircle (kept quirk: n < 4 returns a 1-D vector of ones)."""
    n = round(n)
    if n < 4:
        y = np.ones(int(n))
    elif np.fmod(n, 2) == 0:  # even n
        DIAMETER = n
        diameter = n - 1
        RADIUS = DIAMETER / 2
        radius = diameter / 2
        height_45 = round(radius / np.sqrt(2))
        width = np.zeros([1, int(RADIUS)])
        semicircle = np.zeros([int(DIAMETER), int(RADIUS)])
        for i in range(0, int(height_45)):
            upward = i + 1 - 0.5
            sine = upward / radius
            cosine = np.sqrt(1 - sine ** 2)
            width[0, i] = np.ceil(cosine * radius)
        array = width[0, 0:int(height_45)] - height_45
        for j in range(int(np.max(array)), int(np.min(array)) - 1, -1):
            width[0, int(height_45 + j - 1)] = np.max(np.where(array == j)) + 1
        if np.min(width) == 0:
            ind = np.where(width == 0)
            index = ind[1]
            width[0, index] = np.round(np.mean([width[0, index - 1], width[0, index + 1]]))
        width = np.append(np.fliplr(width), width, axis=1)
        for k in range(0, int(DIAMETER)):
            semicircle[k, 0:int(width[0, k])] = 1
        y = np.append(np.fliplr(semicircle), semicircle, axis=1)
    else:  # odd n
        DIAMETER = n
        diameter = n - 1
        radius = diameter / 2
        semicircle = np.zeros([int(DIAMETER), int(radius)])
        height_45 = round(radius / np.sqrt(2) - 0.5)
        width = np.zeros([1, int(radius)])
        for i in range(0, int(height_45)):
            upward = i + 1
            sine = upward / radius
            cosine = np.sqrt(1 - sine ** 2)
            width[0, i] = np.ceil(cosine * radius - 0.5)
        array = width[0, 0:int(height_45)] - height_45
        for j in range(int(np.max(array)), int(np.min(array)) - 1, -1):
            width[0, int(height_45 + j - 1)] = np.max(np.where(array == j)) + 1
        if np.min(width) == 0:
            ind = np.where(width == 0)
            index = ind[1]
            width[0, index] = np.round(np.mean([width[0, index - 1], width[0, index + 1]]))
        width1 = np.append(np.fliplr(width), np.ones([1, 1]) * np.max(width), axis=1)
        width = np.append(width1, width, axis=1)
        for k in range(0, int(DIAMETER)):
            semicircle[k, 0:int(width[0, k])] = 1
        y = np.append(np.fliplr(semicircle), np.ones([int(DIAMETER), 1]), axis=1)
        y = np.append(y, semicircle, axis=1)
    return y


def conifertree(dia):
    """Port of makevegdems.conifertree: stacked concentric circles normalised to 0..1 (a cone)."""
    circle = imcircle(dia)
    dia = circle.shape[0]
    index = 1
    while dia - index * 2 >= 1:
        if dia - index * 2 >= 2:
            circle2 = imcircle(dia - index * 2)
            circle3 = np.zeros([circle.shape[0], circle.shape[0]])
            circle3[index:circle2.shape[0] + index, index:circle2.shape[0] + index] = circle2
            circle = circle + circle3
            index = index + 1
        if dia - index * 2 == 1:
            circle3 = np.zeros([circle.shape[0], circle.shape[0]])
            circle3[index, index] = 1
            circle = circle + circle3
            index = index + 1
    return circle / np.max(circle)


def tree_kernel(height, dia, trunk, scale=1.0):
    """Canopy-height and trunk-zone-height kernels (n x n, metres above ground) of ONE tree.

    This is the `else` (deciduous) branch of makevegdems.vegunitsgeneration. The TreePlanter wrapper
    passes `ttype` as a *string* ("0"/"1"), so `ttype == 1` is never true and this branch is the only
    one that the current code can reach (see SPEC.md).
    """
    d = dia * scale
    cone = conifertree(d)
    canopy = 1 - ((1 - cone) ** 2)
    trees = canopy * (height - trunk)
    circle = imcircle(d)
    trees = circle * (trees + trunk)
    trunkzone = circle * trunk * np.ones_like(trees)
    trees = np.atleast_2d(trees) * np.ones((trees.shape[-1], trees.shape[-1]))
    return trees, trunkzone, d


def place_tree(shape, row, col, height, dia, trunk, scale=1.0, mask=None):
    """Rasterise one tree at (row, col) on an empty grid -> (cdsm, tdsm), like vegunitsgeneration.

    Top-left corner of the kernel = (row - floor(d/2), col - floor(d/2)). Pixels where `mask` is 0
    are removed (the wrapper passes the "ground without existing vegetation" raster).
    Deviation: the original edge-cutting code is replaced by plain clipping at the raster border
    (never reached here because of the 5 % edge buffer of the planting area).
    """
    k_c, k_t, d = tree_kernel(height, dia, trunk, scale)
    n = k_c.shape[0]
    r0 = int(row - np.floor(d / 2))
    c0 = int(col - np.floor(d / 2))
    cdsm = np.zeros(shape)
    tdsm = np.zeros(shape)
    rs, re = max(r0, 0), min(r0 + n, shape[0])
    cs, ce = max(c0, 0), min(c0 + n, shape[1])
    cdsm[rs:re, cs:ce] = k_c[rs - r0:re - r0, cs - c0:ce - c0]
    tdsm[rs:re, cs:ce] = k_t[rs - r0:re - r0, cs - c0:ce - c0]
    tdsm[cdsm == 0] = 0
    if mask is not None:
        cdsm = cdsm * mask
        tdsm = tdsm * mask
    return cdsm, tdsm


# --------------------------------------------------------------------------------------
# tree shadow on flat ground: vegetation part of shadowingfunction_wallheight_23
# --------------------------------------------------------------------------------------
def veg_shadow_flat(vegdem, vegdem2, azimuth_deg, altitude_deg, scale, amaxvalue, ground=1.0):
    """Returns vegsh (1 = sunlit, 0 = shaded by vegetation) for a flat DSM `a = ground`.

    Port of the vegetation branch of shadowingfunction_wallheight_23 (bush = walls = 0). The wrapper
    calls it with dem_temp = ones, i.e. ground = 1.0 while the tree heights are metres above 0, so the
    tree is effectively 1 m lower than specified. That behaviour is kept (ground=1.0); pass
    ground=0.0 to get the "intended" geometry.
    """
    deg = np.pi / 180.0
    azimuth = azimuth_deg * deg
    altitude = altitude_deg * deg
    sizex, sizey = vegdem.shape
    a = np.full((sizex, sizey), float(ground))
    dx = dy = dz = 0.0
    vegsh = np.zeros((sizex, sizey))
    tempvegdem = np.zeros((sizex, sizey))
    tempvegdem2 = np.zeros((sizex, sizey))
    templastf = np.zeros((sizex, sizey))
    templastg = np.zeros((sizex, sizey))
    pibyfour = np.pi / 4
    sinazimuth, cosazimuth, tanazimuth = np.sin(azimuth), np.cos(azimuth), np.tan(azimuth)
    signsin, signcos = np.sign(sinazimuth), np.sign(cosazimuth)
    dssin, dscos = np.abs(1 / sinazimuth), np.abs(1 / cosazimuth)
    tanaltitudebyscale = np.tan(altitude) / scale
    index = 0
    dzprev = 0.0
    while (amaxvalue >= dz) and (np.abs(dx) < sizex) and (np.abs(dy) < sizey):
        if (pibyfour <= azimuth < 3 * pibyfour) or (5 * pibyfour <= azimuth < 7 * pibyfour):
            dy = signsin * index
            dx = -1 * signcos * np.abs(np.round(index / tanazimuth))
            ds = dssin
        else:
            dy = signsin * np.abs(np.round(index * tanazimuth))
            dx = -1 * signcos * index
            ds = dscos
        dz = (ds * index) * tanaltitudebyscale
        tempvegdem[:] = 0
        tempvegdem2[:] = 0
        templastf[:] = 0
        templastg[:] = 0
        absdx, absdy = np.abs(dx), np.abs(dy)
        xc1 = int((dx + absdx) / 2); xc2 = int(sizex + (dx - absdx) / 2)
        yc1 = int((dy + absdy) / 2); yc2 = int(sizey + (dy - absdy) / 2)
        xp1 = -int((dx - absdx) / 2); xp2 = int(sizex - (dx + absdx) / 2)
        yp1 = -int((dy - absdy) / 2); yp2 = int(sizey - (dy + absdy) / 2)
        tempvegdem[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dz
        tempvegdem2[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dz
        fabovea = (tempvegdem > a).astype(float)
        gabovea = (tempvegdem2 > a).astype(float)
        templastf[xp1:xp2, yp1:yp2] = vegdem[xc1:xc2, yc1:yc2] - dzprev
        templastg[xp1:xp2, yp1:yp2] = vegdem2[xc1:xc2, yc1:yc2] - dzprev
        dzprev = dz
        vegsh2 = fabovea + gabovea + (templastf > a) + (templastg > a)
        vegsh2[vegsh2 == 4] = 0.0
        vegsh2[vegsh2 > 0] = 1.0
        vegsh = np.fmax(vegsh, vegsh2)
        index += 1
    vegsh[vegsh > 0] = 1
    return 1 - vegsh


# --------------------------------------------------------------------------------------
# the problem
# --------------------------------------------------------------------------------------
class TPProblem:
    """TreePlanter problem for one tree shape and one hour window.

    Parameters
    ----------
    tree : (height, canopy diameter, trunk zone height) in metres, or a key of TREE_SIZES.
    hours : (start, end) hours of the met file; like the QGIS tool the END IS EXCLUSIVE:
            (9, 16) uses the 7 hourly rasters 09:00 ... 15:00 (paper: "09:00-16:00, seven time steps").
    include_outside : TreePlanter's "Allow areas outside of Planting area to be included" (default True).
    tmrt_shade : None -> surrogate from the base SOLWEIG run (see SPEC.md, deviation D1), or a
            sequence with one Tmrt value (degC) per time step of the window.
    tree_ground_offset : 1.0 reproduces the wrapper (flat DSM of ones); 0.0 = geometry as intended.
    """

    def __init__(self, tree="small", hours=(9, 16), include_outside=True, tmrt_shade=None,
                 data_dir=DATA_DIR, cache_dir=CACHE_DIR, utc_offset=1, altitude=5.0,
                 tree_ground_offset=1.0, verbose=False):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.verbose = verbose
        self.tree_name = tree if isinstance(tree, str) else "custom"
        self.height, self.dia, self.trunk = TREE_SIZES[tree] if isinstance(tree, str) else map(float, tree)
        self.h_start, self.h_end = int(hours[0]), int(hours[1])
        self.include_outside = bool(include_outside)
        self.utc_offset, self.altitude = utc_offset, altitude

        # ---- rasters -------------------------------------------------------------------
        self.dsm, self.transform, self.crs = read_raster(self.data_dir / "DSM.tif")
        self.dem, _, _ = read_raster(self.data_dir / "DEM.tif")
        cdsm, _, _ = read_raster(self.data_dir / "CDSM.tif")
        cdsm[~np.isfinite(cdsm)] = 0.0
        cdsm[cdsm < 0] = 0.0                                   # Inputdata: self.cdsm[self.cdsm < 0] = 0
        self.cdsm = cdsm
        self.rows_full, self.cols_full = self.dsm.shape
        self.pix = abs(self.transform.a)                       # gt[1]
        self.scale = 1.0 / self.pix
        # buildings.tif of UMEP SOLWEIG: 1 = ground, 0 = building, here (DSM - DEM) < 2 m (SPEC D3)
        self.ground_full = (self.dsm - self.dem) < 2.0
        # Inputdata: self.buildings = buildings & (cdsm == 0)
        self.G_full = self.ground_full & (self.cdsm == 0)
        self.lat, self.lon = self._latlon()

        # ---- base SOLWEIG run (cached) -------------------------------------------------
        base = self.base_run()
        self.sun_alt, self.sun_azi = base["sun_alt"], base["sun_azi"]
        self.met_hours = base["hours"]
        idx = np.where(self.met_hours == self.h_start)[0]
        idx2 = np.where(self.met_hours == self.h_end)[0]
        if len(idx) == 0 or len(idx2) == 0:
            raise ValueError("start/end hour not found in met file")
        self.r_range = list(range(int(idx[0]), int(idx2[0])))    # r_range = range(r1, r2): end exclusive
        if not self.r_range:
            raise ValueError("empty hour window")
        self.nt = len(self.r_range)
        self.tmrt_full = base["tmrt"][self.r_range].astype(np.float64)       # (nt, R, C) degC
        self.shadow_full = base["shadow"][self.r_range].astype(np.float64)   # 1 sunlit, 0 building shade, psi veg shade

        # ---- Tmrt of a tree-shaded point per time step ("tmrt_1d") ---------------------
        if tmrt_shade is None:
            t1d = []
            for j in range(self.nt):
                m = self.ground_full & (self.shadow_full[j] > 0) & (self.shadow_full[j] < 1)
                t1d.append(np.nanmean(self.tmrt_full[j][m]))
            self.tmrt_shade_source = "surrogate: mean base-run Tmrt over ground pixels in vegetation shade"
        else:
            t1d = list(tmrt_shade)
            assert len(t1d) == self.nt, "tmrt_shade needs one value per time step"
            self.tmrt_shade_source = "user supplied"
        self.tmrt_1d = np.around(np.asarray(t1d, dtype=float), decimals=1)   # wrapper rounds to 1 decimal

        # ---- Inputdata ---------------------------------------------------------------
        S = self.shadow_full.copy()
        Tts = np.around(self.tmrt_full, decimals=1) * S          # tmrt_ts = round(Tmrt, 1) * shadow
        G = self.G_full.copy()
        self.polygon_mask = self._rasterize_planting_area()      # planting_area.shp, pixel centres
        by, bx = int(self.rows_full * 0.05), int(self.cols_full * 0.05)
        buffer_zone = np.zeros((self.rows_full, self.cols_full))
        buffer_zone[by:-by, bx:-bx] = 1                          # 5 % edge buffer
        self.selected_full = self.polygon_mask * buffer_zone
        if not self.include_outside:
            G = G & (self.selected_full == 1)
            Tts = Tts * self.selected_full
            S = S * self.selected_full
        self.bld_orig_full = G.copy()

        # ---- one tree on an empty, flat raster: shadows per time step ------------------
        treey = int(np.ceil(self.rows_full / 2))
        treex = int(np.ceil(self.cols_full / 2))
        cdsm_, tdsm_ = place_tree((self.rows_full, self.cols_full), treey, treex,
                                  self.height, self.dia, self.trunk, self.scale)
        amaxvalue = self.dsm.max() - self.dsm.min()
        treesh_ts1 = np.zeros((self.nt, self.rows_full, self.cols_full))
        treesh_sum_tmrt = np.zeros((self.rows_full, self.cols_full))
        for j, i in enumerate(self.r_range):
            vegsh = veg_shadow_flat(cdsm_, tdsm_, self.sun_azi[i], self.sun_alt[i], self.scale,
                                    amaxvalue, ground=tree_ground_offset)
            treesh_ts1[j] = vegsh
            treesh_sum_tmrt += (1 - vegsh) * self.tmrt_1d[j]
        # ---- Treerasters: crop to the bounding box of (any shade | canopy) -------------
        shy, shx = np.where((treesh_sum_tmrt > 0) | (cdsm_ > 0))
        shy_min, shy_max, shx_min, shx_max = shy.min(), shy.max() + 1, shx.min(), shx.max() + 1
        self.K = (1 - treesh_ts1[:, shy_min:shy_max, shx_min:shx_max])     # treeshade_bool (nt, kh, kw)
        self.K_any = self.K.max(axis=0) > 0                                 # treeshade_rg > 0
        self.K_canopy = cdsm_[shy_min:shy_max, shx_min:shx_max]            # treerasters.cdsm
        self.kh, self.kw = self.K_any.shape
        self.tpy, self.tpx = int(abs(treey - shy_min)), int(abs(treex - shx_min))
        self.buffer_y = (self.tpy, self.kh - self.tpy)
        self.buffer_x = (self.tpx, self.kw - self.tpx)
        a = np.array((self.tpy, self.tpx), dtype=float)
        b = np.array([(0, 0), (0, self.kh - 1), (self.kw - 1, 0), (self.kh - 1, self.kw - 1)], dtype=float)
        eucl = np.array([np.linalg.norm(a - b[i]) for i in range(4)])
        self.euclidean = eucl.max()
        self.euclidean_d = max(eucl[0] + eucl[3], eucl[1] + eucl[2])

        # ---- ClippedInputdata ----------------------------------------------------------
        sa_r, sa_c = np.where(self.selected_full == 1)
        r0 = max(sa_r.min() - self.buffer_y[0], 0)
        r1 = min(sa_r.max() + self.buffer_y[1], self.rows_full)
        c0 = max(sa_c.min() - self.buffer_x[0], 0)
        c1 = min(sa_c.max() + self.buffer_x[1], self.cols_full)
        self.clip_rows, self.clip_cols = (int(r0), int(r1)), (int(c0), int(c1))
        sl = (slice(r0, r1), slice(c0, c1))
        self.G = G[sl].astype(float)                    # treeinput.buildings (clipped)
        self.selected = self.selected_full[sl]
        self.S = S[:, sl[0], sl[1]]                      # treeinput.shadow
        self.Tts = Tts[:, sl[0], sl[1]]                  # treeinput.tmrt_ts
        self.rows, self.cols = self.G.shape
        t1 = self.tmrt_1d[:, None, None]
        # weights of the objective (K per pixel and time step)
        self.A_sun = self.G * self.S * self.Tts          # "sunlit" term   (TreePlanterPrepare / Greedy / nudge)
        self.A_shade = self.G * self.S * t1              # "tree shade" term
        self.W = self.A_sun - self.A_shade
        self.W_bin = self.G * (self.S == 1) * (self.Tts - t1)   # variant used in HillClimberAlgorithm.topt

        # ---- candidate positions (TreePlanterPrepare.treeplanter / GreedyAlgorithm) ----
        self.bd_b = int(np.ceil((self.dia / 2) / self.pix))
        bld = self.G.copy()
        for _ in range(self.bd_b):
            bld = self.min4(bld, border=0.0)             # the wall loop reduces to "min of the 4 neighbours"
        self.cand_greedy = (bld * self.selected) == 1    # bld_copy == 1
        self.sum_tmrt = np.zeros((self.rows, self.cols))
        self.sum_tmrt_tsh = np.zeros((self.rows, self.cols))
        sun_map, shade_map = self.shade_sums(self.A_sun, self.A_shade)
        self.sum_tmrt[self.cand_greedy] = sun_map[self.cand_greedy]
        self.sum_tmrt_tsh[self.cand_greedy] = shade_map[self.cand_greedy]
        nz = self._corr(self.A_shade > 0) > 0            # robust form of "pos_ls[:, 3] != 0"
        self.cand = self.cand_greedy & nz
        self.tmrt_sun = np.around(self.sum_tmrt, decimals=1)
        self.tmrt_shade = np.around(self.sum_tmrt_tsh, decimals=1)
        self.d_tmrt = self.tmrt_sun - self.tmrt_shade     # the "delta Tmrt raster"
        res_y, res_x = np.where(self.cand)
        self.pos = np.zeros((len(res_y), 6))             # id, x, y, shade, sun, 1
        self.pos[:, 0] = np.arange(1, len(res_y) + 1)
        self.pos[:, 1], self.pos[:, 2] = res_x, res_y
        self.pos[:, 3] = self.sum_tmrt_tsh[res_y, res_x]
        self.pos[:, 4] = self.sum_tmrt[res_y, res_x]
        self.pos[:, 5] = 1
        self.pos_m = np.zeros((self.rows, self.cols), dtype=int)
        self.pos_m[res_y, res_x] = np.arange(1, len(res_y) + 1)
        self.possible_locations = int(np.sum(self.d_tmrt > 0))

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def min4(arr, border):
        """out[j, i] = min of the 4 edge neighbours of arr; first/last row and column = `border`."""
        out = np.full(arr.shape, float(border))
        out[1:-1, 1:-1] = np.minimum(np.minimum(arr[:-2, 1:-1], arr[2:, 1:-1]),
                                     np.minimum(arr[1:-1, :-2], arr[1:-1, 2:]))
        return out

    def _latlon(self):
        """Like spatialReferenceData(): lat/lon of the lower-left corner of the DSM."""
        try:
            from pyproj import Transformer
            minx = self.transform.c
            miny = self.transform.f + self.rows_full * self.transform.e
            lon, lat = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(minx, miny)
            return float(lat), float(lon)
        except Exception:
            return 57.70, 11.95

    def _rasterize_planting_area(self):
        from rasterio import features
        polys = read_shp_polygons(self.data_dir / "planting_area.shp")
        m = features.rasterize([(p, 1) for p in polys], out_shape=(self.rows_full, self.cols_full),
                               transform=self.transform, fill=0, all_touched=False, dtype="uint8")
        return m.astype(float)

    def tree_slice(self, y, x):
        """Port of TreePlanterTreeshade.tree_slice for a tree at clipped (y, x):
        returns (kernel row slice, kernel col slice, raster row slice, raster col slice)."""
        y1, y2 = int(y - self.buffer_y[0]), int(y + self.buffer_y[1])
        x1, x2 = int(x - self.buffer_x[0]), int(x + self.buffer_x[1])
        y1t = -y1 if y1 < 0 else 0
        y1 = max(y1, 0)
        y2t = self.kh - (y2 - self.rows) if y2 > self.rows else self.kh
        y2 = min(y2, self.rows)
        x1t = -x1 if x1 < 0 else 0
        x1 = max(x1, 0)
        x2t = self.kw - (x2 - self.cols) if x2 > self.cols else self.kw
        x2 = min(x2, self.cols)
        return slice(y1t, y2t), slice(x1t, x2t), slice(y1, y2), slice(x1, x2)

    def _corr(self, arr3):
        """sum_j sum_pixels K[j] * arr3[j] for a tree at every pixel (zero outside the raster)."""
        out = np.zeros((self.rows, self.cols))
        pad = ((self.buffer_y[0], self.buffer_y[1] - 1), (self.buffer_x[0], self.buffer_x[1] - 1))
        for j in range(self.nt):
            out += signal.correlate2d(np.pad(arr3[j].astype(float), pad), self.K[j], mode="valid")
        return out

    def shade_sums(self, a_sun, a_shade):
        """(sum_tmrt, sum_tmrt_tsh) maps of TreePlanterPrepare for the given per-timestep rasters."""
        return self._corr(a_sun), self._corr(a_shade)

    def shade_counts(self, ys, xs):
        """Per-timestep number of trees shading each pixel (nt, rows, cols) and footprint count."""
        cnt = np.zeros((self.nt, self.rows, self.cols))
        foot = np.zeros((self.rows, self.cols))
        for y, x in zip(ys, xs):
            ks_y, ks_x, rs_y, rs_x = self.tree_slice(y, x)
            cnt[:, rs_y, rs_x] += self.K[:, ks_y, ks_x]
            foot[rs_y, rs_x] += self.K_any[ks_y, ks_x]
        return cnt, foot

    # ------------------------------------------------------------------ coordinates
    def to_local(self, positions):
        p = np.asarray(positions, dtype=int).reshape(-1, 2)
        return p[:, 0] - self.clip_rows[0], p[:, 1] - self.clip_cols[0]

    def to_full(self, ys, xs):
        return [(int(y) + self.clip_rows[0], int(x) + self.clip_cols[0]) for y, x in zip(ys, xs)]

    @property
    def candidate_mask(self):
        """Full-raster boolean mask of the hill-climber's possible positions (positions.pos)."""
        m = np.zeros((self.rows_full, self.cols_full), dtype=bool)
        m[self.clip_rows[0]:self.clip_rows[1], self.clip_cols[0]:self.clip_cols[1]] = self.cand
        return m

    @property
    def greedy_candidate_mask(self):
        """Full-raster mask of the greedy algorithm's initial positions (no 'shade != 0' filter)."""
        m = np.zeros((self.rows_full, self.cols_full), dtype=bool)
        m[self.clip_rows[0]:self.clip_rows[1], self.clip_cols[0]:self.clip_cols[1]] = self.cand_greedy
        return m

    def is_feasible(self, positions, rule="hillclimber"):
        """Feasibility of a set of trees.
        rule='hillclimber': every tree on a candidate pixel and all pairwise Euclidean pixel distances
        >= canopy diameter (TreePlanterHillClimber / HillClimberAlgorithm).
        rule='greedy': every tree on a greedy candidate pixel and no tree inside another tree's canopy
        footprint dilated bd_b times with a 4-neighbourhood (GreedyAlgorithm)."""
        ys, xs = self.to_local(positions)
        inside = (ys >= 0) & (ys < self.rows) & (xs >= 0) & (xs < self.cols)
        if not inside.all():
            return False
        if rule == "hillclimber":
            if not self.cand[ys, xs].all():
                return False
            for i, j in itertools.combinations(range(len(ys)), 2):
                if np.hypot(ys[i] - ys[j], xs[i] - xs[j]) < self.dia:
                    return False
            return True
        if not self.cand_greedy[ys, xs].all():
            return False
        for i in range(len(ys)):
            free = self.greedy_free_mask(ys[i], xs[i])
            for j in range(len(ys)):
                if j != i and free[ys[j], xs[j]] == 0:
                    return False
        return True

    def greedy_free_mask(self, y, x):
        """1 where a later tree may still stand after a tree was put at clipped (y, x) (GreedyAlgorithm)."""
        ks_y, ks_x, rs_y, rs_x = self.tree_slice(y, x)
        added = np.zeros((self.rows, self.cols))
        added[rs_y, rs_x] = self.K_canopy[ks_y, ks_x]
        free = 1.0 - (added > 0)
        for _ in range(self.bd_b):
            free = free * self.min4(free, border=1.0)
        return free

    # ------------------------------------------------------------------ objective
    def objective(self, positions, binary_shadow=False, parts=False):
        """TreePlanter objective for trees at full-raster (row, col) positions.

            sum over time steps j, over pixels shaded at j by at least one new tree, of
                G * S_j * (round(Tmrt_j, 1) * S_j - Tmrt_shade_j)          [K * pixel * timestep]

        G = ground without building and without existing canopy, S_j = SOLWEIG shadow raster
        (1 sunlit, 0 building shade, 0.03 existing vegetation shade). Overlapping shadows of several new
        trees count once. No feasibility check is done here (see is_feasible). Unlike TreePlanter the
        value is not rounded to 0.1 per tree. binary_shadow=True uses the `S_j == 1` variant of
        HillClimberAlgorithm.topt instead of the multiplication by S_j.
        """
        ys, xs = self.to_local(positions)
        cnt, _ = self.shade_counts(ys, xs)
        u = cnt > 0
        if parts:
            return float((u * self.A_sun).sum()), float((u * self.A_shade).sum())
        return float((u * (self.W_bin if binary_shadow else self.W)).sum())

    # ------------------------------------------------------------------ SOLWEIG
    def _run_solweig(self, cdsm, tdsm):
        """Run the solweig package for the whole met day -> (tmrt[24], shadow[24], sun_alt, sun_azi, hours)."""
        import logging
        import warnings
        import rasterio
        import solweig
        logging.getLogger("solweig").setLevel(logging.INFO if self.verbose else logging.ERROR)
        tmp = Path(tempfile.mkdtemp(prefix="tp_solweig_"))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                surface = solweig.SurfaceData.prepare(
                    dsm=self.dsm.astype(np.float32), cdsm=cdsm.astype(np.float32),
                    dem=self.dem.astype(np.float32), tdsm=tdsm.astype(np.float32), pixel_size=float(self.pix))
                weather = solweig.Weather.from_umep_met(self.data_dir / "metfile.txt")
                loc = solweig.Location(latitude=self.lat, longitude=self.lon, altitude=self.altitude,
                                       utc_offset=self.utc_offset)
                solweig.calculate(surface, weather, loc, output_dir=tmp, outputs=["tmrt", "shadow"])
                tm, sh = [], []
                for w in weather:
                    stamp = w.datetime.strftime("%Y%m%d_%H%M")
                    with rasterio.open(tmp / "tmrt" / f"tmrt_{stamp}.tif") as s:
                        tm.append(s.read(1))
                    with rasterio.open(tmp / "shadow" / f"shadow_{stamp}.tif") as s:
                        sh.append(s.read(1))
            alt = np.array([w.sun_altitude for w in weather])
            azi = np.array([w.sun_azimuth for w in weather])
            hours = np.array([w.datetime.hour for w in weather])
            return np.stack(tm), np.stack(sh), alt, azi, hours
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def base_run(self):
        """SOLWEIG on the unmodified site; hourly Tmrt and shadow grids are cached in cache_dir."""
        import solweig
        key = hashlib.sha1(json.dumps([
            getattr(solweig, "__version__", "?"), self.lat, self.lon, self.altitude, self.utc_offset,
            hashlib.sha1(self.dsm.tobytes() + self.dem.tobytes() + self.cdsm.tobytes()).hexdigest(),
            hashlib.sha1((self.data_dir / "metfile.txt").read_bytes()).hexdigest()]).encode()).hexdigest()[:12]
        f = self.cache_dir / f"base_{key}.npz"
        if f.exists():
            z = np.load(f)
            return {k: z[k] for k in z.files}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tm, sh, alt, azi, hours = self._run_solweig(self.cdsm, 0.25 * self.cdsm)
        np.savez_compressed(f, tmrt=tm, shadow=sh, sun_alt=alt, sun_azi=azi, hours=hours)
        z = np.load(f)
        return {k: z[k] for k in z.files}

    def planted_cdsm(self, positions):
        """CDSM / TDSM with the new trees inserted the way the QGIS wrapper builds treePlanterCDSM.tif:
        each tree is rasterised on an empty grid, masked with 'ground without existing vegetation',
        the trees are ADDED up and then added to the existing CDSM. The wrapper does not save a TDSM;
        here the trunk-zone kernel of makevegdems is used for the new trees and 25 % of the canopy
        height (UMEP/solweig default trunk ratio) for the existing vegetation."""
        new_c = np.zeros((self.rows_full, self.cols_full))
        new_t = np.zeros((self.rows_full, self.cols_full))
        for r, c in np.asarray(positions, dtype=int).reshape(-1, 2):
            c_, t_ = place_tree(new_c.shape, r, c, self.height, self.dia, self.trunk, self.scale,
                                mask=self.bld_orig_full)
            new_c += c_
            new_t += t_
        return new_c + self.cdsm, new_t + 0.25 * self.cdsm, new_c > 0

    def solweig_check(self, positions):
        """Insert the trees into the CDSM, rerun SOLWEIG (SVF recomputed) and compare with the base run.

        All 'd_' numbers are (with trees) - (without trees) for Tmrt averaged over the time steps of the
        hour window; negative = cooler.
          d_tmrt_planting_area_mean : mean over ground pixels inside planting_area.shp           [K]
          d_tmrt_ground_mean        : mean over all non-building pixels of the raster             [K]
          raster_sum                : sum over ALL pixels (Table 3 'Raster delta degC')           [K*m2]
          shadow_sum / shadow_area  : sum / number of ground pixels whose shadow value dropped in at
                                      least one time step (Table 3 'delta degC in shadow', 'Shadow area')
          realised_objective        : sum over pixel-timesteps that changed from sunlit (1) to shaded of
                                      (Tmrt_base - Tmrt_new) on G pixels -> directly comparable with objective()
        """
        positions = [tuple(int(v) for v in p) for p in positions]
        cdsm_new, tdsm_new, canopy = self.planted_cdsm(positions)
        tm, sh, *_ = self._run_solweig(cdsm_new, tdsm_new)
        base = self.base_run()
        rr = self.r_range
        t_new, t_base = tm[rr].astype(np.float64), base["tmrt"][rr].astype(np.float64)
        s_new, s_base = sh[rr].astype(np.float64), base["shadow"][rr].astype(np.float64)
        d = t_new.mean(axis=0) - t_base.mean(axis=0)
        ground = self.ground_full
        plant = (self.polygon_mask == 1) & ground
        newly = (s_new < s_base - 1e-6)
        shaded_any = newly.any(axis=0) & ground
        sun2shade = newly & (s_base == 1) & self.G_full[None]
        px = self.pix ** 2
        return {
            "n_trees": len(positions),
            "hours": [int(self.met_hours[i]) for i in rr],
            "objective": self.objective(positions),
            "d_tmrt_planting_area_mean": float(d[plant].mean()),
            "d_tmrt_ground_mean": float(d[ground].mean()),
            "base_tmrt_planting_area_mean": float(t_base.mean(axis=0)[plant].mean()),
            "base_tmrt_ground_mean": float(t_base.mean(axis=0)[ground].mean()),
            "planting_area_m2": float(plant.sum() * px),
            "ground_area_m2": float(ground.sum() * px),
            "raster_sum": float(d.sum() * px),
            "shadow_sum": float(d[shaded_any].sum() * px),
            "shadow_area_m2": float(shaded_any.sum() * px),
            "canopy_area_m2": float(canopy.sum() * px),
            "realised_objective": float((t_base - t_new)[sun2shade].sum()),
            "realised_shaded_pixel_steps": int(sun2shade.sum()),
            "mean_tmrt_in_new_shade": float(t_new[sun2shade].mean()) if sun2shade.any() else float("nan"),
        }

    def info(self):
        return {
            "tree": {"name": self.tree_name, "height": self.height, "dia": self.dia, "trunk": self.trunk},
            "hours_used": [int(self.met_hours[i]) for i in self.r_range],
            "lat": self.lat, "lon": self.lon,
            "sun_altitude": [round(float(self.sun_alt[i]), 2) for i in self.r_range],
            "sun_azimuth": [round(float(self.sun_azi[i]), 2) for i in self.r_range],
            "tmrt_shade": [float(v) for v in self.tmrt_1d], "tmrt_shade_source": self.tmrt_shade_source,
            "kernel_shape": [self.kh, self.kw], "tree_pixel_in_kernel": [self.tpy, self.tpx],
            "canopy_pixels": int((self.K_canopy > 0).sum()),
            "bd_b": self.bd_b, "euclidean_d": float(self.euclidean_d),
            "clip_rows": list(self.clip_rows), "clip_cols": list(self.clip_cols),
            "planting_area_pixels": int(self.polygon_mask.sum()),
            "n_candidates_greedy": int(self.cand_greedy.sum()),
            "n_candidates_hillclimber": int(self.cand.sum()),
            "possible_locations_d_tmrt_gt_0": self.possible_locations,
            "d_tmrt_max": float(self.d_tmrt.max()),
        }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the TreePlanter problem set-up as JSON")
    ap.add_argument("--tree", default="small", choices=list(TREE_SIZES))
    ap.add_argument("--hours", type=int, nargs=2, default=(9, 16), metavar=("START", "END"))
    a = ap.parse_args()
    print(json.dumps(TPProblem(tree=a.tree, hours=a.hours).info(), indent=1))
