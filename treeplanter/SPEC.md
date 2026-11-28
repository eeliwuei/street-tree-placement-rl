# TreePlanter v1.0 — specification taken from the source code

Sources read (GPL-3, `UMEP-dev/UMEP-processing`, branch `main`, fetched 2026-11-15 into `umep_src/`, never executed):

| short name | file |
|---|---|
| WRAP | `postprocessor/treeplanter_algorithm.py` (`ProcessingTreePlanterAlgorithm`) |
| CLS | `functions/TreePlanter/TreePlanter/TreePlanterClasses.py` |
| PREP | `functions/TreePlanter/TreePlanter/TreePlanterPrepare.py` |
| SHADE | `functions/TreePlanter/TreePlanter/TreePlanterTreeshade.py` |
| GREEDY | `functions/TreePlanter/TreePlanter/GreedyAlgorithm.py` |
| HC | `functions/TreePlanter/TreePlanter/TreePlanterHillClimber.py` |
| TOPT | `functions/TreePlanter/TreePlanter/HillClimberAlgorithm.py` |
| START | `functions/TreePlanter/TreePlanter/StartingPositions.py` |
| ADJ | `functions/TreePlanter/TreePlanter/adjustments.py` |
| VEG | `functions/TreeGenerator/makevegdems.py` |
| SHFUN | `util/SEBESOLWEIGCommonFiles/shadowingfunction_wallheight_23.py` (fetched in addition) |
| S1D | `functions/TreePlanter/SOLWEIG1D/SOLWEIG1D_2023a.py`, `Solweig1D_2023a_calc.py` (fetched in addition, read only) |

Also in `umep_src/`: `processor/solweig_algorithm.py` and `util/SEBESOLWEIGCommonFiles/Solweig_v2015_metdata_noload.py`,
fetched to look up how `buildings.tif` and the sun positions are produced (the first only delegates to code
outside the repository, see D3).

Paper: Wallenberg, Lindberg, Rayner (2022), GMD 15, 1107–1128 ("the paper"). Its Tables 1–3 were read from the
published XLSX files.

Notation: `G` = "ground" raster, `S_j` = SOLWEIG shadow raster of time step `j`, `T_j` = SOLWEIG Tmrt raster,
`T1d_j` = Tmrt of a tree-shaded point, `K_j` = shadow template of one new tree for step `j`.

---------------------------------------------------------------------------------------------------

## 1. Parameters and defaults (WRAP `initAlgorithm`)

| parameter | default | note |
|---|---|---|
| From (hour) / Thru (hour) | 13 / 15 | used as `range(r1, r2)`: **end exclusive** (default = 13:00 and 14:00 only) |
| Tree type | Deciduous | has no effect in the current code, see Q2 |
| Tree height | 10 m | |
| Canopy diameter | 5 m | |
| Trunk zone height | 3 m | |
| Transmissivity | 3 % | only used for `T1d` (S1D); the shadow template is binary |
| Number of trees | 3 | |
| Number of restart iterations | 2000 | hill climbing only |
| Allow areas outside planting area | True | if False: `G`, `S`, `T` are multiplied by the planting-area raster |
| Random starting positions | False | i.e. default = **genetic** starting positions (`sa = 1`) |
| Greedy algorithm | False | i.e. default = hill climbing |

Paper Table 1 (tree sizes used in the paper's evaluation): small 5 / 3 / 2 m, medium 8 / 5 / 2 m, large 12 / 7 / 3 m
(height / canopy diameter / trunk zone), τ = 0.03. Paper runs used the genetic start and 20 000 iterations.

## 2. Inputs (CLS `Inputdata.__init__`)

* `buildings.tif` from the SOLWEIG output folder, `== 1` means ground. `Shadow_*.tif` and `Tmrt_*.tif` for
  the time steps `r_range`; `DSM.tif`, optional `CDSM.tif`.
* `G = (buildings == 1) & (CDSM == 0)` (CDSM < 0 set to 0 first): ground that is neither building nor under
  existing vegetation.
* `shadow[:, :, j] = S_j` as written by SOLWEIG: 1 sunlit, 0 building shade, τ (0.03) vegetation shade.
* `tmrt_ts[:, :, j] = round(T_j, 1) * S_j`.
* Planting area: the polygon is rasterised with `gdal.Rasterize` (burn 1, grid of the DSM, pixel-centre rule),
  then multiplied by a 5 % edge buffer (`buffer_zone[int(rows*0.05):-.., int(cols*0.05):-..] = 1`) → `selected_area`.
* Time steps: WRAP builds `h_start + "00"`, `h_end + "00"`, finds the first file name containing each string
  and uses `r_range = range(r1, r2)`. So 9 → 16 means the seven rasters 09:00 … 15:00, which is what the
  paper calls "09:00–16:00 LST, seven hourly time steps"; 13 → 16 is three steps.

## 3. Tree model (VEG `vegunitsgeneration`, `conifertree`, `imcircle`)

* One tree = a square kernel of `round(dia * scale)` pixels (`scale = 1 / pixel size`), top-left corner at
  `(row - floor(d/2), col - floor(d/2))`, so the tree pixel is the kernel centre for odd diameters.
* `imcircle(n)`: binary disc; for `n < 4` it returns a 1-D vector of ones, which broadcasts to a full
  `n × n` **square** (3 m tree = 3 × 3 = 9 pixels).
* `conifertree(d)`: concentric discs stacked and normalised to 0…1 (a cone, 1 at the centre).
* Deciduous shape (the `else` branch): `canopy = 1 - (1 - cone)^2`, canopy height
  `= circle * (canopy * (height - trunk) + trunk)`; trunk-zone raster `= circle * trunk`.
  Small tree: centre 5.00 m, the 8 other pixels 4.25 m, trunk zone 2 m under all 9 pixels.
  Medium: 21 pixels, large: 37 pixels. 5 trees → 45 / 105 / 185 m², equal to the "canopy area" column of the
  paper's Table 3.
* Insertion into rasters: `vegdem = fmax(vegdem, kernel)`, `vegdem2 = fmax(vegdem2, trunk kernel)`, then both
  are multiplied by the `buildings` argument.
* Output CDSM of the tool (WRAP, end of `processAlgorithm`): each selected tree is generated on an *empty*
  raster with `buildings = G` (so canopy pixels over buildings / existing vegetation are dropped), the trees
  are **summed** (`cdsm_new += cdsm_temp`) and added to the existing CDSM. The trunk-zone raster of the new
  trees is computed but not saved.

## 4. Tree shadows per hour (WRAP, SHFUN, CLS `Treerasters`)

* One tree is placed at `(ceil(rows/2), ceil(cols/2))` of an empty raster of the full SOLWEIG size.
* For every step `i` in `r_range`: `vegsh = shadowingfunction_wallheight_23(dem_temp, cdsm_, tdsm_,
  azimuth[i], altitude[i], scale, amaxvalue, bush=0, walls=0, aspect=0)` with `dem_temp = ones`,
  `amaxvalue = DSM.max() - DSM.min()` of the site, sun position from `Solweig_2015a_metdata_noload`
  (position at half a time step before the time stamp). Step shadow `= 1 - vegsh` (1 = shaded), binary.
* In SHFUN a pixel is vegetation-shaded when, along the sun ray, the canopy surface is above the ground but
  the trunk-zone surface is not (the "== 4 → 0" rule lets light pass under the canopy).
* `Treerasters` crops all step shadows to the bounding box of (shaded in any step | canopy);
  `buffer_y = (rows above the tree pixel, rows from the tree pixel downwards)`, same for x.
  `treeshade_bool[:, :, j]` is the cropped template `K_j`; `treeshade_rg > 0` is the union over the steps.
  `euclidean_d` (largest sum of two "corner distances" of the crop) is the distance below which two trees
  are tested for overlapping shadows.
* `Regional_groups` (CLS) labels groups of pixels by the set of steps that shade them. Only
  `treeshade_rg > 0` is used by the code paths that are reachable today, so it is not ported.
* Pasting a template at a position: `tree_slice` (SHADE) clips it at the raster border (no wrap-around).

## 5. Tmrt in tree shade (WRAP → S1D `tmrt_1d_fun`)

`T1d_j` comes from a 1-D SOLWEIG run for one point with: not shaded by buildings (`sh = 1`), shaded by
vegetation (`vegsh = 0`) with transmissivity τ, anisotropic sky forced on with 153 patches, patches with
altitude ≤ 18° treated as buildings, ≥ 42° as vegetation, the rest as sky, cylinder body model, posture,
albedos, emissivities and absorption coefficients read from `treeplantersettings.txt` of the SOLWEIG run,
meteorology of the SOLWEIG run. Rounded to one decimal. One value per time step, the same for every pixel.

## 6. Objective (PREP `treeplanter`, GREEDY, TOPT, ADJ)

For one tree at position `p` (PREP): with `K_j^p` the template pasted at `p`,

    sum_tmrt(p)     = Σ_j Σ_pixels K_j^p · G · S_j · tmrt_ts_j          ("sunlit")
    sum_tmrt_tsh(p) = Σ_j Σ_pixels K_j^p · G · S_j · T1d_j              ("tree shade")
    d_tmrt(p)       = round(sum_tmrt, 1) − round(sum_tmrt_tsh, 1)       (CLS `Treerasters.tmrt`)

i.e. `d_tmrt(p) = Σ_j Σ_{pixels shaded by the new tree} G · S_j · (round(T_j,1) · S_j − T1d_j)`.

* Rasters used: the hourly Tmrt and shadow rasters of the SOLWEIG run **without** the new trees, all steps
  of the window, summed (not averaged). Units: K · pixel · time step (K · m² · h for 1 m pixels and hourly data).
* Existing shade: pixels in building shade have `S_j = 0` and contribute nothing. Pixels under existing
  canopy are excluded through `G`. Ground pixels in the shade of existing vegetation but outside its canopy
  have `S_j = 0.03` and contribute `0.03 · (0.03 · T_j − T1d_j)`, a small negative number.
* Buildings: excluded through `G`; the shadow template is not cut by buildings (a tree south of a wall
  "shades" the roof pixels, which are simply not counted).
* SVF and reflected / long-wave changes caused by the new trees are ignored (paper Sect. 5.1).
* Several trees: a pixel-timestep shaded by more than one new tree counts once.
  - GREEDY: after a tree is chosen, `shadows_copy` and `tmrt_copy` are multiplied by `(1 − K_j)` at its
    position, so later trees gain nothing there; `tmrt_max` is the sum of the rounded marginal gains.
  - TOPT: if no shadows can overlap, the value of a configuration is the sum of the pre-computed rounded
    `d_tmrt` of its trees. If they can, the union of the step shadows is formed and
    `Σ_j Σ union_j · (S_j == 1) · (G == 1) · (tmrt_ts_j − T1d_j)` is evaluated. Note `S_j == 1` here
    instead of the multiplication by `S_j` (difference only on the 0.03 pixels).
  - ADJ `treenudge`: union, multiplication by `S_j` (as in PREP).
* `tp_problem.objective(positions)` implements the union form with multiplication by `S_j` and without the
  0.1 rounding; `binary_shadow=True` gives the `S_j == 1` variant. On the test site the internal
  value of each of the 38 hill-climbing runs and of each greedy run equals `objective()` of its final design
  to within 0.01 (RESULTS_baselines.md).

## 7. Candidate positions

Everything below is done on rasters clipped to the bounding box of `selected_area` extended by the shadow
template extents (CLS `ClippedInputdata`; `clip_rows = [min − buffer_y[0], max + buffer_y[1])`).

1. Distance to buildings and existing vegetation (PREP, GREEDY, identical code):
   `bd_b = ceil((dia / 2) / pixel size)` passes; in each pass a pixel keeps the value **min of its 4 edge
   neighbours** (the algebra `1 − ((1 − b) + (b − walls))` reduces to that), first/last row and column of the
   *clipped* raster become 0. This is a `bd_b`-fold 4-neighbour erosion of `G`, with two side effects:
   a single non-ground pixel whose 4 neighbours are ground is filled in, and `bd_b` rows/columns at the border
   of the clip window are lost (this removes a few planting-area pixels on the sides where the shadow template
   is short, and makes the candidate set depend slightly on the hour window).
2. Multiplied by `selected_area` (planting polygon × 5 % buffer).
3. Hill climbing only (PREP): positions whose `sum_tmrt_tsh` is exactly 0 are dropped (their shadow never falls
   on sunlit ground). The remaining positions get ids 1…N (`Position.pos`, `pos_m`).
   WRAP prints `sum(d_tmrt > 0)` as "possible locations".
4. Distance between new trees:
   * hill climbing (HC start check, TOPT `e_bool`, START `genetic_start`): Euclidean distance between tree
     pixels `>= dia`. The distance is in **pixels**, `dia` in metres (same thing at 1 m resolution only).
     `treenudge` moves groups without this check.
   * greedy (GREEDY): after a tree is placed, every pixel of its canopy footprint, dilated `bd_b` times with a
     4-neighbourhood, is removed from the candidates. For the small tree this forbids 37 pixels (a diamond-like
     region reaching 3 pixels along the axes) — a different rule from the hill climber's (>= 3 pixels Euclidean).

Test site, small tree: planting polygon 2046 pixels (1888 of them ground); candidates 1710 for 09–16 and
1707 (greedy) / 1682 (hill climbing) for 13–16. The paper reports 1709 / 1603 / 1481 possible locations for
small / medium / large trees; this reproduction gives 1710 / 1603 / 1481 for 09–16.

## 8. Greedy algorithm (GREEDY `greedyplanter`)

```
candidates = eroded G * selected_area
repeat n_trees times:
    for every candidate that has to be (re)computed: sum_tmrt, sum_tmrt_tsh with shadows_copy / tmrt_copy
    d_tmrt = round(sum_tmrt,1) − round(sum_tmrt_tsh,1)          (0 at non-candidates)
    place the tree at the FIRST pixel (row-major) with d_tmrt == max(d_tmrt);  tmrt_max += max(d_tmrt)
    shadows_copy, tmrt_copy *= (1 − K_j) at that position
    zero the sums in the window  tree ± (buffer_y[0]+buffer_y[1]) rows, ± (buffer_x[0]+buffer_x[1]) columns
    remove canopy footprint + bd_b dilations from the candidates
    recompute only candidates inside that window in the next round
    if no candidate is left inside the window and trees remain: stop ("Not enough space for all trees!")
```

No parameters besides the number of trees; deterministic. The stop test only looks at the recalculation
window, not at the whole planting area.

## 9. Hill-climbing algorithm (HC `treeoptinit`, TOPT `topt`, ADJ `treenudge`, START)

Defaults: 2000 restart iterations, genetic starting positions. One tree: WRAP takes the argmax of `d_tmrt`
directly. Otherwise, for each of `r_iters` iterations:

1. Starting positions.
   * random (`sa = 0`, START `random_start`): `np.random.choice(ids, trees)` (with replacement); redrawn if the
     sorted id set equals an earlier one (up to 100 times, then the whole run stops), and redrawn until all
     pairwise distances are `>= dia`.
   * genetic (`sa = 1`, START `genetic_start`): iteration 0 is random. Afterwards each tree takes the y of a
     random tree and the x of a random tree of the previous iteration's end positions, if that pixel is a
     candidate ("parents"). A tree whose counter `tree_pos_c > 3`, or after more than 50 failed spacing attempts,
     keeps its x (or y) and draws the other coordinate at random among the candidates of that column (row)
     ("mutation"). Repeated until all pairwise distances are `>= dia`. `tree_pos_c[i]` counts consecutive
     iterations whose end position of tree `i` has a single-tree `d_tmrt` not larger than at the best iteration.
2. Local search. Trees are visited round-robin. `topt` evaluates the up to 8 neighbouring candidate pixels of
   the current tree (not closer than `dia` to another tree) with the configuration value of Sect. 6 and
   compares them with the value carried over from the previous call (`p_tmrt`, 0 at the start of an iteration):
   unique maximum → move there (or stay if the maximum is the carried value); ties → stay if the current
   position is among them, else a random one. The iteration ends when every tree's latest visit was "no move".
3. Nudging (`treenudge`), called for a tree that did not move and has not been nudged since its last move: if
   at least two trees are standing still and their step shadows overlap, the group of trees sharing one
   connected shadow footprint is shifted together by one pixel in each of **4** directions (S, N, E, W); the
   best shift is accepted if its value (rounded to 0.1) beats the best value of the iteration so far.
4. The best value seen in the iteration and the positions at that moment are stored (`i_tmrt`, `i_y`, `i_x`).

Result: positions of the first iteration with the highest `i_tmrt`.

## 10. Paper versus code

| topic | paper | code (main, 2026-11) |
|---|---|---|
| hour window | "09:00–16:00, seven time steps" | end hour exclusive; GUI label says "Thru (hour)" |
| distance to buildings / trees | "not within one radian [radius] of the canopy diameter from buildings or other trees"; greedy summary says "within one canopy diameter" | buildings and existing vegetation: `ceil(radius)` 4-neighbour erosions; hill climbing tree–tree: >= one diameter between trunks; greedy tree–tree: canopy footprint + `ceil(radius)` dilations |
| nudging | tries all eight adjacent directions | four directions |
| genetic mutation | after no improvement for three consecutive iterations | counter must exceed 3 |
| already shaded positions | excluded | excluded for hill climbing only |
| 5 % edge buffer | removed from the SOLWEIG input rasters | applied to the planting area only |
| tree type | deciduous or conifer | conifer shape unreachable (Q2) |
| SVF | not recalculated | same |
| iterations | 20 000 in the evaluation | default 2000 |

## 11. Quirks of the code that the port keeps

* **Q1 — tree lowered by 1 m.** WRAP calls SHFUN with a DSM of **ones** but canopy / trunk heights in metres
  above zero, so the shadow template is that of a tree whose canopy top and trunk zone are 1 m lower (small
  tree: 4 m top, 1 m trunk zone). `TPProblem(tree_ground_offset=1.0)` (default) reproduces this;
  `tree_ground_offset=0.0` gives the intended geometry. With offset 0 the ported shadow function reproduces the
  `solweig` package's new shadow of an inserted isolated small tree pixel for pixel in all seven steps; with
  offset 1 it does not (e.g. 17 instead of 12 shaded pixels at 12:00, 18 instead of 20 at 09:00).
* **Q2 — tree type.** WRAP reads the tree type with `parameterAsString` ("0"/"1") and VEG tests `ttype == 1`
  and `ttype == 0` against integers, so the deciduous shape is always used.
* **Q3 — first move from zero.** `t1` is reset to zeros at the start of each iteration, so the first tree
  always moves to its best neighbour even if staying was better.
* **Q4 — mixed evaluation.** Sums of rounded single-tree values, exact unions with `S == 1`, and exact unions
  with `× S` are compared with each other inside one iteration.
* **Q5 — `e_bool_sh` index.** In TOPT the "may overlap" flags are not filtered together with the candidate list.
* **Q6 — `treenudge` labels.** The shadow-group label is looked up for the first `k` trees (`k` = number of
  standing trees) instead of for the standing trees.
* **Q7 — duplicate-start test.** `np.any(np.where(...))` is false when the only matching earlier row is row 0.
* **Q8 — genetic `tries`.** Only the counter of the tree visited last is increased.
* Unreachable / unused: ADJ `tree_adjust`, SHADE `tsh_gen`, CLS `Regional_groups` beyond `> 0`.
  WRAP's occurrence map adds `clip_rows[0]` to the x coordinates (not ported, no occurrence map here).

## 12. Deviations / unverified

* **D1 — Tmrt in tree shade is a surrogate (largest deviation).** S1D was not ported (two files of 356 and 471
  lines plus the UMEP modules they import — daylen, clearnessindex, diffusefraction, cylindric_wedge,
  Lside_veg, Perez_v3, anisotropic_sky, create_patches — and a settings file written by UMEP's SOLWEIG, with no
  reference output to test a port against). `T1d_j` is instead the mean Tmrt of the base `solweig` run over all ground pixels that are in
  vegetation shade (0 < S_j < 1) at step `j`, rounded to 0.1: 19.7, 21.6, 22.3, 23.0, 23.3, 21.0, 21.3 °C for
  09:00 … 15:00. This is a guess at what UMEP's 1-D model would return. The SOLWEIG reruns show a mean Tmrt of
  25–29 °C in the shade of the new small trees (25–26 °C for 09–16, 27–29 °C for 13–16), so the surrogate is
  roughly 4–6 K too low and the objective overstates the cooling per shaded pixel. `TPProblem(tmrt_shade=[...])` accepts other values.
* **D2 — different SOLWEIG.** Tmrt and shadow rasters come from the `solweig` package 0.1.0b103 with its
  defaults (anisotropic sky, default human and material parameters, automatic trunk zone = 25 % of canopy
  height for existing vegetation, DSM cleaning with `min_object_height = 1 m`), not from UMEP's QGIS SOLWEIG
  with the settings the authors used (unknown). Absolute Tmrt values therefore differ from the paper.
* **D3 — `buildings.tif`.** Not part of the test data; assumed to be `(DSM − DEM) < 2 m` = ground, which is
  UMEP SOLWEIG's rule when no land-cover grid is used. Written from memory of UMEP, not checked in the
  fetched files. The candidate counts of Sect. 7 (1710 / 1603 / 1481 vs 1709 / 1603 / 1481) support it.
* **D4 — location and time zone.** Latitude / longitude are taken from the lower-left DSM corner as in CLS
  `spatialReferenceData` (57.6989° N, 11.9500° E); UTC offset +1 and altitude 5 m are assumptions.
  Sun positions are the `solweig` package's (centre of the preceding hour), not UMEP's own routine.
* **D5 — not bit-identical.** Pixel sums are accumulated in a different order than in the original loops, so
  values can differ in the last digits; this can change a 0.1 rounding or a tie in rare cases. The random
  number stream is `numpy.random.RandomState(seed)` (the original is unseeded), consumed by the same calls in
  the same order.
* **D6 — safety cap.** The hill climber stops an iteration after 200 000 move attempts (the original has no
  limit). The cap was never reached in the reported runs.
* **D7 — tree rasterisation at the raster border.** VEG's edge-cutting branch is replaced by plain clipping;
  not reachable on this site because of the 5 % buffer.
* **D8 — trunk zone in the check run.** `solweig_check` passes a trunk-zone raster (makevegdems kernel for
  new trees, 25 % of canopy height for existing vegetation). The QGIS tool only writes the CDSM, so a user
  rerunning UMEP SOLWEIG would get the default trunk ratio for the new trees too.
* **D9 — code version.** The port follows the current `main` branch (tool title "TreePlanter v1.0.1"), not the
  Zenodo archive of the paper (10.5281/zenodo.4616761), which was not fetched. Differences between the two
  are unknown.
* The original code was only read, never run (no QGIS / GDAL environment), so there is no output-level
  comparison with TreePlanter itself; the checks made are listed in RESULTS_baselines.md.
