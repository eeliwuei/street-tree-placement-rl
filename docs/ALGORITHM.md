# Algorithms as implemented

This document describes every method of the paper as the code implements it, with the function and option names
that carry each setting. Section numbers refer to the paper (Sec. 3 Data and methods). Where the code and the
manuscript wording differ in detail, a note says so.

Grid cells are 1 m, so distances given "in cells" are also metres. A condition is one block (site) with one tree
size; there are 538 blocks and 1,076 conditions, ten new trees per condition.

## 1. Simulation and cooling outcome (Sec. 3.2)

### 1.1 SOLWEIG wrapper

`multisite/site_problem.py`, class `SiteProblem(TPProblem)`, wraps the open-source `solweig` Python package,
version 0.1.0b103.

- Sites. `SITES` holds five hard-coded blocks (`jarntorget`, `kronhuset`, `athens`, `bilbao_w1`, `bilbao_w2`) and
  every entry of `multisite/generated_sites.json` (Bilbao tiles, Amsterdam, Marseille, Phoenix),
  `generated_sites_global.json` (raw-Meta `g_` blocks) and `generated_sites_global_v3.json` (the 460 final `g3_`
  blocks). Kind `prepared` means `DSM.tif`, `DEM.tif`, `CDSM.tif` (and optionally `water.tif`, `landcover.tif`,
  `noplant.tif`) already exist in `multisite/sites/<name>/`. `prepare_site()` builds the demo blocks: Kronhuset from
  the Gothenburg demo rasters (water = land cover class 7), Athens with the CDSM rasterised from `trees.gpkg`
  polygon heights (maximum over overlaps), and Bilbao windows reprojected to 1 m (building and canopy rasters by
  nearest neighbour, DEM bilinear, DSM = DEM + building height).
- Day rule. `epw_pick_day(path, month)` returns the day of `month` with the largest daily sum of global horizontal
  radiation (EPW field 14), ties to the earliest day. `month` is the registry field `met_month`: 7 for northern and
  1 for the 11 southern-hemisphere cities (110 blocks). Järntorget (1983-06-22) and Kronhuset (1997-06-06) keep the
  single day of their UMEP met files. Time zone and elevation come from the EPW header; latitude and longitude from
  the lower-left corner of the DSM (`TPProblem._latlon`, which falls back to Gothenburg coordinates if the CRS
  cannot be read).
- Window. `hours=(9, 16)` is end-exclusive: seven hourly steps 09:00-15:00 (`r_range`). `check()` simulates only up
  to the last step of the window; `multisite/sanity_checks.py` confirms that this truncated run equals the full-day
  run inside the window.
- SOLWEIG call (`_run_solweig`). `solweig.SurfaceData.prepare(dsm, cdsm, dem, tdsm, pixel_size, [land_cover])`,
  then `solweig.calculate(surface, weather, location, outputs=['tmrt', 'shadow'], [conifer=True])`. All other
  settings are package defaults: anisotropic sky (153 patches), canopy shortwave transmissivity 0.03, default paved
  ground where no land cover raster exists.
- No-tree base run. Existing canopy `CDSM`, trunk zone `TDSM = 0.25 * CDSM`. Cached as `.npz` under
  `multisite/cache_fix2/`, keyed by a hash of the solweig version, site, day, location and raster and met file
  hashes.
- Design run (`check(positions)`). `planted_cdsm()` inserts each new tree with `tp_problem.place_tree`
  (TreePlanter's deciduous `makevegdems` kernel: crown disc, canopy height
  `(1 - (1 - cone)^2) * (h - trunk) + trunk`, trunk zone `trunk`), masked to ground without buildings and without
  existing canopy, summed and added to the existing CDSM. The trunk raster is the new trunk zone plus
  `0.25 * CDSM` of existing trees. Tree sizes (`TREE_SIZES`): small height 5 m, crown diameter 3 m, trunk zone 2 m;
  large 12 m, 7 m, 3 m.

### 1.2 Outcome

```
d(i)       = mean over the 7 window steps of [ Tmrt_no_trees(i, t) - Tmrt_design(i, t) ]     (K)
cool_A(D)  = mean of d(i) over area A
ratio(D)   = cool_A(D) / cool_A(TreePlanter greedy design)        (same condition, same physics)
```

Area A (`ground_full`) is every cell with `DSM - DEM < 2 m`, i.e. all non-building cells. Area B (`cool_B`,
logged only) is the candidate cells dilated by a disc of radius `dia / 2`, intersected with A; for Järntorget the
ground inside the published `planting_area.shp`. The no-tree run is recomputed under every physics setting.

### 1.3 The three corrections

| Switch | Code | Effect |
|---|---|---|
| `SOLWEIG_NO_GPU=1` (or `MS_SOLWEIG_MODE=fix`) | `MODE_FIX`; `_run_solweig` calls `solweig.rustalgos.shadowing.disable_gpu()` | Shadows and sky view factors on the CPU. `SurfaceData` sets the trunk raster to NaN where the trunk zone is below `max(0.1, min_object_height = 1.0)` m; with `TDSM = 0.25 * CDSM` every crown below 4 m gets a NaN trunk. The GPU kernel then gives such cells no shadow and no sky blocking; the CPU kernel treats them as bushes. `backend_debug/run_case.py` and `summary_tags.py` give +3.629 K window-mean ground Tmrt (GPU minus CPU) at `bilbao_w2`; `synthetic.py` shows a 3 m bush with a 0.75 m trunk casting no GPU shadow. |
| `MS_LEAF_ON=1` | `LEAF_ON` (set only together with `MODE_FIX`); `conifer=True` for sites with `month != 7` | The package sets leaf-on only for days of year 97-300; January runs had shadow value 0.5 instead of 0.03 under all canopy. |
| `MS_TREE_GROUND=0` | `tree_ground_offset = 0.0` in `TPProblem` | The single-tree shadow kernel `K` was computed on a flat DSM of ones with tree heights counted from zero, so the tree sat 1 m too low and its shadow was about one cell off (`multisite/nodes_shadow_diag.py`). The corrected kernel is used by the policy, the rules and every search shortlist. The reference greedy keeps the original offset 1.0. |

Note: `summary_tags.py` averages hours 9-16 inclusive (8 steps); over the seven steps of the paper window the
`bilbao_w2` difference is +3.644 K.

## 2. Candidate cells and constraints (Sec. 3.3)

From `treeplanter/tp_problem.py` (`TPProblem`) and `SiteProblem`:

- Planting area (`polygon_mask`): 1 everywhere except water (`water.tif`); Järntorget uses `planting_area.shp`.
- Edge buffer: `int(0.05 * rows)` and `int(0.05 * cols)` cells along the edge are removed.
- Setback: ground without existing canopy `G = ground & CDSM == 0` is eroded `bd_b = ceil((dia / 2) / pixel)` times
  with a 4-neighbour minimum filter, which sets trunks back one crown radius from buildings and existing canopy
  (`cand_greedy`).
- `cand = cand_greedy & (kernel-correlated A_shade > 0)` (`A_shade` of Sec. 3.1): only cells whose tree would shade
  some ground cell that is not in building shade.
- Occupancy mask (open-data `g3_` blocks): `SiteProblem._apply_noplant` removes `noplant.tif` cells from
  `cand_greedy`, `cand`, `pos`, `pos_m` and `cand_list` and recomputes area B. Area A, `G`, the shadows and the
  SOLWEIG rasters are unchanged, so the mask limits only trunk positions (same logic as
  `globalgen/canopy_fix/noplant_patch.restrict`).
- Spacing. Policy, rules, physics greedy, hill climbing, GA and ILS: all pairwise Euclidean distances at least the
  crown diameter `dia` (`SiteProblem.spacing_ok`; in the policy `free &= dy^2 + dx^2 >= dia^2`). The reference
  greedy instead uses `greedy_free_mask`: after each tree it removes the new crown footprint and then `bd_b` more
  4-neighbour erosions.

## 3. Cheap objective and TreePlanter greedy (Sec. 3.4)

### 3.1 Cheap objective

`TPProblem` (port of TreePlanter v1.0, UMEP-processing, GPL-3.0; deviations in `treeplanter/SPEC.md`):

```
S(i, t)      = base SOLWEIG shadow (1 sunlit, 0 building shade, 0.03 vegetation shade)
Tts(i, t)    = round(Tmrt(i, t), 1) * S(i, t)
tmrt_1d(t)   = round(mean base Tmrt over ground in vegetation shade (0 < S < 1), 1)
               (SiteProblem falls back to building shade for a step where this is undefined)
A_sun        = G * S * Tts,   A_shade = G * S * tmrt_1d,   W = A_sun - A_shade      shape (nt, h, w)
objective(D) = sum of W over the (t, i) pairs shaded by at least one new tree of D
```

The kernel `K` (shape `nt, kh, kw`) is the shadow of one tree for each window step, computed by `veg_shadow_flat`
on a flat raster. Shade outside the planting area counts (`include_outside=True`). The objective needs only the
no-tree run and `K`.

### 3.2 Greedy

`treeplanter/tp_baselines.greedy(p, n_trees)` ports `GreedyAlgorithm.greedyplanter`. At each step:

1. `shade_sums` correlates every candidate's kernel with the remaining sunlit weights `G * S' * Tts'` and
   `G * S' * tmrt_1d`; the sums are accumulated over the recalculation set.
2. `d_tmrt = round(sum_tmrt, 1) - round(sum_tmrt_tsh, 1)`; the first argmax is planted.
3. `S'` and `Tts'` are multiplied by `(1 - K)` under the new tree's shadow, so those cell-hours no longer count.
4. The sums are zeroed and recomputed only in a window of plus or minus `buffer_y0 + buffer_y1` rows and
   `buffer_x0 + buffer_x1` columns around the tree; candidates are multiplied by `greedy_free_mask`.
5. If the recalculation window has no candidate left, the original stops ("Not enough space").

`globalgen/canopy_fix/noplant_patch.greedy_full` is the same algorithm but, when the window has no candidate left,
resets the sums and rescans all remaining candidates instead of stopping (it then also masks `d_tmrt` to the
remaining candidates and stops only when none is left).

Reference design and denominator (`policy/export_site.py`). With `MS_TREE_GROUND=0` set, the stored `W`, `K` and
`greedy_pos` use the corrected kernel; the denominator `greedy_A` (and `greedy_B`) is `cool_A` of the
original-kernel greedy (`greedy_tp_pos`, problem rebuilt with the variable removed) under the corrected physics.
Where the original greedy stops early, `greedy_full` places the remaining trees; one condition still has fewer
than ten. `greedy_k0_A` stores the cooling of the corrected-kernel greedy (0.871-1.058 times `greedy_A`, mean
1.003). Every experiment re-scores the greedy design; the deviation from `greedy_A` is 0.0.

### 3.3 Submodular bound on the cheap objective

`policy/submod_bound.py`. `f0+(S) = sum W+ * max over trees s of K_s` with `W+ = max(W, 0)` is monotone submodular
and at least `f0`. For any feasible set S, the optimum of ten trees is at most `f0+(S)` plus the sum of the ten
largest positive marginal gains. Under the spacing rule at most one tree fits in a square block of side
`b = ceil(dia / sqrt(2))`, so the sum is bounded by the ten largest block maxima (`max_pool2d` with stride `b`) of
the marginal gains over candidates. The bound is computed for S = greedy design and S = empty, the smaller one is
kept and divided by `f0(greedy)`. Means over all 1,076 conditions: 1.0081 (small), 1.0197 (large)
(`policy/runs/submod_bound/bound_0.json`). The bound concerns the cheap objective only, not SOLWEIG cooling.

## 4. Practice rules (Sec. 3.4)

`experiments/rules/gen_rules_v2.py` generates ten-tree designs for all 1,076 conditions from the exported `.npz`
and `policy/train_policy.Site` (no SOLWEIG). Constraints: candidate cells `cand`, pairwise distance at least `dia`.
`Grid.inner` excludes cells within `ceil(dia)` of the crop border (used by the tier-1 rules and hotspot; random and
shade_area use all candidates). Sun exposure `sun` = 5 x 5 uniform filter of `sunfrac`; "sunny" candidates have
`sun` at or above the 70th percentile.

Tier 1 (geometry and sun only; five seeds each, RNG `crc32('r2|site|tree|tag|seed')`):

| Rule | Implementation |
|---|---|
| `sunny_row` | `chain_row()` on sunny inner candidates: start at a random cell in the top 10 % of sun, grow a straight chain whose next tree is at distance `sp` plus or minus 25 % from the row end and within 30 degrees of the row heading, and at least `0.9 * sp` from all other trees; extend from the other end when blocked, else start a new row; fall back to all candidates. `sp = 2 * dia` (held-out conditions also 1.5 and 3 times) |
| `edge_row` | `chain_row()` on candidates adjacent to non-candidate ground |
| `building_side` | `pick_ranked` by sun among inner candidates 2-6 cells from a building that lies east of the tree or on its pole side (north for latitude >= 0, south otherwise); fall back to sunny |
| `max_canopy` | `pick_ranked` by the number of open-ground cells (no canopy above 0.5 m, no building) inside the crown disc (convolution) |
| `even_spread` | k-means with k = 10 (40 iterations, at most 20,000 points) on inner candidates; centroids snapped in random order to the nearest feasible cell |
| `random` | uniform sequential feasible draws |

Tier 2 (deterministic, one design):

| Rule | Implementation |
|---|---|
| `shade_area` | greedy on `Site.marginal` with `W` replaced by `(W > 0) * ground`: newly shaded sunlit cell-hours, unweighted, corrected kernel, stamping each tree |
| `hotspot` | `pick_ranked` by 5 x 5-smoothed no-tree Tmrt (`tbase`) |

`eval_rules.py` scores each design with `p.check` (training physics), records `spacing_ok` and candidate checks,
tries each simulation up to three times and writes NaN if all three fail. `analyze_rules.py` excludes designs with fewer than ten trees, a
broken constraint or NaN (39 designs in all).

## 5. Search baselines (Sec. 3.5)

All searches score designs with full SOLWEIG under the training physics V0 unless stated otherwise
(`e123_lib.load_problem`; importing `e123_lib` asserts `MODE_FIX` and `LEAF_ON`). Starting values (greedy, policy)
are not counted as evaluations.

### 5.1 Physics greedy

`experiments/e123/e3.py`, `cheap_pool(p, placed, M=24)` and `main`. For k = 1..10: recompute the cheap marginal gain
(sun minus 1-D shade sums with `S` and `Tts` reduced under the kernels of placed trees, within
`greedy_free_mask`), mask cells that are not candidates or lie closer than `dia` to a placed tree, take M = 24 cells
by repeated argmax, each time suppressing the 5 x 5 window around the pick (radius 2 cells), simulate each together
with the placed trees and keep the best. 240 evaluations.

### 5.2 Hill climbing

`experiments/e123/e4.py`, `climb()` (same rule in `e3.py`). Each round proposes B = 16 designs that each move one
random tree: with probability 0.6 to a uniform offset in `[-r, r]^2` with `r = 8` for rounds `< ROUNDS // 2` and
`r = 3` afterwards, otherwise to any candidate cell. A proposal must be a candidate cell, differ from the old
position and pass `spacing_ok` (at most 500 tries). Proposals are evaluated in parallel; the best is accepted only
if strictly better. Traces store the best value after each round and the cumulative evaluations.

| Experiment | Rounds x B | Starts | Physics | Conditions | RNG |
|---|---|---|---|---|---|
| E3 (`e3.py`) | 25 x 16 = 400 | greedy, policy, physics greedy | V0 | 30 (`pick_e3.py`: one crc32-chosen block per unseen city plus six held-out blocks of distinct training cities, two sizes) | `crc32(site|tree)` |
| E4 (`e4.py`) | 6 x 16 = 96 (`E4_ROUNDS`, `E4_B`) | greedy, policy | V0 and isotropic sky (`E4_MODES`) | 332 held-out (`e4_configs.txt`) | `crc32('e4|site|tree')`, shared by both starts |

The best search design of the first search set is the maximum over all methods (1,440 search evaluations).

### 5.3 Genetic algorithm and iterated local search

`experiments/rules/e6.py`, 162 unseen-city conditions (`e6_fwd.txt`), V0, six rounds of 16 evaluations, RNG
`crc32('e6|method|site|tree')`. Moves (class `Moves`): `move_one` (the hill-climbing rule), `kick` (three random
trees to random candidate cells), `random_design` (sequential rejection sampling), `crossover` (random-order union
of both parents' positions, accepted greedily when at least `dia` apart, topped up with random candidates),
`mutate` (each tree moves with probability 0.2 by `move_one`).

- `run_ga` (`GA_rand`, `GA_greedy`). Initial population of 16: random feasible designs, or the greedy design plus
  15 copies with three trees kicked. The population takes the first 16 evaluations. Then five generations of 16
  unique feasible children by binary tournament, crossover and mutation (local radius 8 for generations
  `g < (ROUNDS - 1) // 2`, i.e. the first two, then 3); (mu + lambda) truncation to the best 16, so the best design
  is always kept.
- `run_ils` (`ILS_greedy`, `ILS_policy`). After an improving (or the first) round: 16 single-tree moves (radius 8 in
  the first three rounds, 3 after) and accept the best if strictly better. After a non-improving round: 16 kicks,
  and the current design becomes the best kick even if worse. The best-so-far value is tracked.

`e6_analyze.py` merges these traces with the E4 V0 hill-climbing traces from the greedy and policy starts.

## 6. Learned placement policy (Sec. 3.6)

### 6.1 Exported condition files

`policy/export_site.py` (SOLWEIG environment) writes `exported_fix2/<site>__<tree>.npz` for each of the 1,076
conditions with `SiteProblem(site, tree, hours=(9, 16))`: `W`, `K`, `cand`, clip and pad offsets, `area_A`, `dia`,
`height`, static maps `bh`, `cdsm`, `tbase` (no-tree Tmrt minus its area-A mean), `sunfrac`, a climate vector
`[latitude, daily GHI sum, maximum air temperature, maximum solar altitude]`, and `greedy_pos`, `greedy_obj`,
`greedy_A`, `greedy_B`, `greedy_k0_A`, `greedy_tp_pos`. `run_p10.sh export` runs it with
`SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0` on the 538 sites of `export_fix2_logs/sites.txt`.

### 6.2 Cheap objective on the GPU

`policy/train_policy.Site`. The state `u` (B x nt x h x w) is the per-step shade of the placed new trees, the
maximum of their stamped kernels (`stamp()`, a `conv_transpose2d`). `marginal(u)` is the cheap gain of planting at
each cell, `sum over t of conv2d(pad(W * (1 - u)), K_t)`. `m0` is the maximum of `marginal(0)` over candidates and
normalises the prior.

### 6.3 Prior with spill term (`--spill2-all`)

Computed in `Site.__init__` and `marginal_spill()` from the export alone:

```
G(r)      = exp(-r / ell) for r <= R, 0 beyond; normalised to sum 1      ell = 6 cells, R = 40 cells
Wp        = max(W, 0)
fa_all(u) = sum over cells and steps of ground * (1 - u) * (G * (u * Wp))     (* = 2-D convolution, via rfft2)
c_all     = rho * f0(greedy_pos) / fa_all(greedy_pos)                          rho = 0.5
S(u)      = sum_t conv2d(pad((1 - u) * c_all * (Wp * (G * (ground * (1 - u))) - ground * (G * (u * Wp)))), K_t)
```

`fa_all` is cooling that spreads from shaded cells to all unshaded ground with an exponential distance weight;
`c_all` scales it to half of the greedy design's cheap objective; `S(u)` is its linearised marginal gain at every
cell. The prior score of a cell is `beta * (M + gamma * S) / m0`, where `M = marginal(u)`.

### 6.4 Network

`Net(C=32, dil=(1, 2, 4, 8, 16, 1), beta=50, sky='spill', gamma0=1.0)`, options `--arch dil --channels 32`,
0.10 million parameters.

- Input: 17 maps. Ten static (`--rich-obs`): building height / 20 (clipped 0-3), CDSM / 20 (0-2), `tbase` / 10,
  `sunfrac`, candidate mask, `sum_t W` / its maximum, ground mask (area A), and `W` summed over the early, middle
  and late thirds of the window divided by the same maximum. Six dynamic (`_build_obs`): `M / m0`, free cells, mean
  of `u` over steps, placed-tree map, mean `u` over the first third and over the last third of the steps. One
  prior channel: `S / m0`.
- Context vector (7): latitude / 60, daily GHI / 8000, maximum air temperature / 35, maximum solar altitude / 90,
  tree height / 12, crown diameter / 7, step t / 10. Embedded by `Linear(7, 64), ReLU, Linear(64, 64), ReLU`.
- Body: 3 x 3 stem convolution (17 to 32 channels), ReLU; six residual units
  `h = h + ReLU(GroupNorm(8)(conv3x3_dilated(h)) * (1 + g) + b)`, dilations 1, 2, 4, 8, 16, 1, where `(g, b)` come
  from `Linear(64, 64)` of the context embedding (feature-wise linear modulation); 1 x 1 head initialised to zero.
- Logits: `exp(log_beta) * M/m0 + gamma * exp(log_beta) * S/m0 + head(h)`, with learnable `log_beta`
  (initial ln 50) and `gamma` (initial 1.0). Cells that are not free (not candidate, or closer than `dia` to a
  placed tree) are set to minus infinity. With the head at zero the untrained policy is the softmax of the prior,
  and its argmax is the greedy design of the prior. A value head exists but is unused with `--algo grpo`.

### 6.5 Rollout

`rollout()`: ten sequential steps; sampling from the categorical distribution of the logits during training,
argmax in `evaluate()`. After each placement the free mask, placed-tree map and `u` are updated. If a sampled design
runs out of feasible cells, spacing is relaxed to `dia^2 / 4`, then to "not on a placed cell" (counted in
`DEAD_ENDS`).

## 7. Training (Sec. 3.6)

### 7.1 Group-relative policy gradient (`--algo grpo`)

`train_policy.main()`:

- Each iteration draws `--configs-per-iter 8` training conditions without replacement and samples
  `--episodes 32` designs for each.
- Each design is scored once with SOLWEIG through `PhysPool`: `policy/phys_worker.py` subprocesses in the SOLWEIG
  environment (JSON lines on stdin and stdout), sites assigned round-robin to `--groups 6` groups of
  `--workers-per-group 4` workers, `--phys-threads 2` threads each (the pool sets the thread variables of every
  worker), a cache of at most 12 `SiteProblem` objects per worker (`PHYS_MAX_PROBLEMS`), up to four attempts per
  design (a dead worker is restarted).
- Return `R = cool_A(design) / greedy_A`.
- Advantage `A = clip((R - mean_group R) / (std_group R + 1e-6), -3, 3)` (`--adv-clip 3`), 0 when the group
  standard deviation is below 1e-7; the same advantage for all ten steps; no further normalisation.
- Update: 3 epochs (`--epochs`) over the conditions in random order, minibatches of 16 designs (`--minibatch`)
  replayed step by step. Per step:

  ```
  loss = -min(ratio * A, clip(ratio, 0.8, 1.2) * A) - ent * entropy + kl_coef * KL
  KL   = mean(exp(log_r) - log_r - 1),  log_r = clip(logp_ref - logp, -10, 10)
  ```

  with `--clip 0.2`, `--ent 0.0`, `--kl-coef 0.02`, and `logp_ref` the log-probability of the action under the fixed
  prior (`beta = 50`, `gamma = 1`), computed at sampling time. The loss is divided by the number of trees; gradient
  norm clipped at 0.5; Adam.
- Learning rate: cosine from `--lr 1e-4` to `--lr-final 1e-5`,
  `lr_t = lr_final + 0.5 * (lr - lr_final) * (1 + cos(pi * it / iters))`. `--init` restores weights only, so the
  schedule restarts at 1e-4 in stage 2.
- Seed 42 for torch and numpy.

### 7.2 Surrogate (stage 2, `--surr-configs 96`)

Class `Surrogate`, one per training condition: kernel ridge regression on sets of tree positions,

```
k(A, B) = sum over a in A, b in B of exp(-|a - b|^2 / (4 sigma^2))     (inner product of Gaussian-blurred occupancy maps)
alpha   = (K / sc + lam * I)^-1 (y - mean y),   sc = mean of the diagonal of K,   y = cool_A / greedy_A
```

with `--surr-sigma 2.5` cells and `--surr-lam 0.3`, fitted on the most recent `--surr-max 1500` designs and refitted
after 32 new results; a condition is used once it has `--surr-min 100` SOLWEIG results. It is preloaded with the
physics-evaluated designs of training conditions from `--surr-runs` (`p10g_grpo_fix2_dil_s42`, `..._s43`,
`p11_grpo_fix2_dil_s42`, `p13ratio_grpo_fix2_dil_s42`) and extended with every new result. Each iteration, besides
the eight physics conditions, up to 96 further ready training conditions get 32 designs each, scored only by the
surrogate prediction, and enter the same update with group-normalised advantages.

### 7.3 Evaluation and model selection

`evaluate(it)` runs at iteration 0, every `--eval-every 20` iterations and at the end: deterministic argmax designs
for all 1,076 conditions, scored with SOLWEIG and written to `designs.jsonl` (`tag = eval`). `last.pt` is saved at
every evaluation and `best.pt` when the mean training ratio improves; held-out scores are never used for selection.
The final evaluation is written only to `done.json` (`final_eval`) and to `designs.jsonl`; each `log.csv` row is
written after the update of its iteration and carries the most recent evaluation, so no row holds the final one.

Split (`--registry registry_all_v3.json` plus the defaults of `--train-sites` and `--test-sites`): training =
`jarntorget`, `kronhuset`, `bilbao_w1`, `bilbao_w2` and the 368 registry blocks with `role = train` (372 blocks,
744 conditions); held-out = `athens` and the 165 blocks with `role = test` (166 blocks, 332 conditions). Whole
held-out cities carry `heldout_city = true`.

### 7.4 Runs of the paper

| Run | Script | Settings | Outcome |
|---|---|---|---|
| `p11_grpo_fix2_dil_s42` (stage 1) | `run_p11_grpo.sh 42` | 300 iterations from the prior, physics only | 94,016 SOLWEIG evaluations, 36.1 h; held-out 1.0439 at iteration 0 (prior alone) and 1.0527 at 300 |
| `p16surr_from_p11` (stage 2, paper policy) | `run_p16.sh surr 0 40` | `--init` p11 `last.pt`, 40 iterations, surrogate 96 | 13,468 evaluations, 9.9 h; `best.pt` = `last.pt` = iteration 40; training 1.0587, held-out 1.0531 |
| `p16ctl_from_p11` (control) | `run_p16.sh ctl 0 40` | same without surrogate | `last.pt` training 1.0545, held-out 1.0524; its `best.pt` is iteration 0 (the p11 weights) |
| `p10g_grpo_fix2_dil_s42/s43` | `run_p10g.sh` | GRPO with the sunlit-ground spill prior (`--spill2-prior`, needs `exported_fix2/spill2`), constant lr 3e-4, entropy 0.003, no KL term | surrogate warm-start data |
| `p13ratio_grpo_fix2_dil_s42` | `run_p13.sh 42 0 ratio` | learned prior `runs/out_model/out_model.pt` (`fit_out_model.py`, mode `ratio`) | surrogate warm-start data |
| `p12d_grpo_fix2_dil_s42`, `p15ctl_from_p11`, `p15surr_from_p11` | `run_p12d.sh`, `run_p15.sh` | difference-reward groups (`--diff-groups 4`); stage-2 predecessor with lr 3e-5 and 24 surrogate conditions | designs used by the best found design and the imitation demonstrations |

`fit_out_model.py` trains `OutNet`, a fully convolutional map of in-shadow and out-of-shadow cooling per planted
tree, on per-tree SOLWEIG labels (`multisite/gen_out_labels.py`, not included) at positions from
`export_top_positions.py`; it needs `exported_fix2/spill2`.

### 7.5 Imitation round (Supplementary S3)

`policy/train_policy_exitdev_v1.py --exit-only`, launched by `run_exit.sh`: teacher-forced replay of the best
physics-evaluated ten-tree design per `imit` condition (`experiments/exit/build_demos.py`, over the nine
corrected-physics training logs), loss `lse` or `max` over the remaining demonstration trees per step,
`--exit-batch 32`, Adam `--lr-exit 1e-4` (or 2e-5), KL to the frozen initial policy 0.05, 30 epochs, model
selection on the five validation cities of `split_v1.json` (`--select-on val`), final `best.pt` scored on all
1,076 conditions. The control C1 imitates the policy's own argmax designs. `analyze_r0.py` tests the
pre-registered criteria of `PREREG.txt` (city-cluster bootstrap, 90 % interval, held-out blocks outside the
validation cities, 312 conditions).

## 8. Evaluation and statistics (Sec. 3.7)

### 8.1 Measures

- Ratio: per-condition `cool_A(design) / greedy_A`, averaged over conditions unless stated otherwise.
- Pooled ratio: sum of design cooling over sum of greedy cooling.
- Win rate: share of conditions with ratio above 1.
- Practice rules (`analyze_rules.py`): per rule the mean over its five seeds; `best_tier1` = the tier-1 rule with
  the highest seed mean; `best_tier1_anyseed` = best single tier-1 design; `best_tier2 = max(shade_area, hotspot)`.
  The best found design is the maximum `cool_A` over ten-tree designs of the nine corrected-physics training logs,
  E3 (final designs and traces), E4 V0 traces, the rule designs and, with `WITH_E6=1`, the E6 traces.
  Dividend `D = J_best - J_rule` (K and percent of `J_rule`), equivalent trees `10 * D / J_rule`, policy versus rule
  `(J_pol - J_rule) / J_rule`, recovery `sum(J_pol - J_rule) / sum(J_best - J_rule)` over a group.
- First search set (`experiments/paper_dl/e3sum.py`, `experiments/rules/cluster_ci.py`): share of the best search
  design's gain obtained by the policy, `(policy - 1) / (best - 1)` per condition; `e3sum.py` prints median and mean,
  `cluster_ci.py` stores the median over the conditions where the best design beats greedy.

### 8.2 Intervals

All intervals are bootstrap percentile intervals; clusters are cities, with Järntorget and Kronhuset grouped as
Gothenburg and all Bilbao blocks as Bilbao (city key = site name without the `_tHHHH_WWWW` suffix).

| Script | Resampling unit | Resamples | Seed |
|---|---|---|---|
| `experiments/rules/cluster_ci.py` (E1 variants all / unseen / small / large, ISO minus V0, E3 methods) | city | 10,000 | 0 |
| `experiments/rules/extra_stats.py` (seen-city held-out blocks, Köppen groups) | city | 10,000 | 0 |
| `experiments/rules/e6_analyze.py` (GA, ILS, hill climbing on unseen cities) | city | 10,000 | 0 |
| `experiments/rules/analyze_rules.py` (practice rules) | city | 4,000 | 0 |
| `experiments/e123/e4_report.py` (hill climbing on all held-out conditions) | block (small and large of a block together) | 1,500 per budget point | 0 |
| `experiments/rules/budget_curves.py` (Fig. 4a curves) | block | 4,000 | 0 |
| `experiments/e123/e123_report.py` (E2 split by location; E1 point values) | condition | 4,000 | 0 |

Köppen groups use the first letter of the registry class; the six LiDAR and demonstration cities are assigned
Gothenburg, Bilbao, Amsterdam Cfb, Athens and Marseille Csa, Phoenix BWh.

### 8.3 Sensitivity settings (E1) and split by location (E2)

`experiments/e123/e123_lib.fields(p, positions, var)` repeats the SOLWEIG call with one setting changed and
recomputes the no-tree run under the same setting. `VARIANTS`:

| Name | Change |
|---|---|
| `V0` | training physics |
| `T01`, `T05`, `T15` | `Tree_settings.Transmissivity` 0.01, 0.05, 0.15 (default 0.03) |
| `ISO` | `use_anisotropic_sky=False` |
| `LC` | land cover passed (`landcover.tif`, or `synth_land_cover`: 0 paving, 2 buildings, 7 water) |
| `GS` | `LC` plus the UMEP 2026a ground scheme (`use_ground_scheme`, `use_outgoing_longwave`) with full-day weather |
| `TRK50` | trunk zone of new trees = 50 % of tree height (no-tree run reused from V0) |

`e12.py` rescores the greedy (`greedy_tp_pos`) and policy designs on the 332 held-out conditions under every
setting; V0 and ISO also run `decompose()`: cells under new crowns within A; newly shaded cells (shadow value drops
by more than 0.05 in at least one step) not under crowns; the remaining A cells split by Euclidean distance to
crowns and new shade into up to 3 m, 3-10 m and beyond 10 m. Each region contributes the sum of its Tmrt change
divided by `|A|`, so the parts add up to `cool_A`.

### 8.4 Where transfer fails

`f3.py` (held-out) and `f3_train.py` (training) compute block descriptors from `SiteProblem` arrays without
SOLWEIG: area A, candidate count, components and largest-component share, building fraction within 30 m of A,
packing `10 * (sqrt(3) / 2) * dia^2 / n_cand` (`f3.py` uses the number of greedy trees in place of 10), existing
canopy fraction of A, mean building height, median distance of candidates and of A to buildings, no-tree Tmrt over
A, and greedy-policy matching (`linear_sum_assignment`). `extra_stats.py` computes Spearman correlations of the V0
ratio with eight descriptors per tree size with Benjamini-Hochberg q values, and an OLS of `(ratio - 1) * 100` on
no-tree Tmrt, candidate count, mean building height and canopy fraction, each divided by its training-set standard
deviation. The out-of-distribution count of the paper (mean distance to the five nearest training conditions over
eight descriptors above the 95th percentile among training conditions) has no script in this repository.

### 8.5 Open-data versus LiDAR test

`globalgen/validate_physics.run`, called by `canopy_fix/phys_transfer.py` and `phys_masked.py`, on 12 LiDAR blocks
(four each in Amsterdam, Marseille and Phoenix). For each block: greedy with ten small trees on the open-data
version, greedy on the LiDAR version, greedy on the LiDAR version restricted to the occupancy mask, and 20 random
feasible designs drawn on the open-data version (seed 42); all scored on both versions, CPU mode, original kernel
offset (the test predates the kernel correction). `keep` = LiDAR cooling of the open-data greedy over LiDAR cooling
of the LiDAR greedy; mask cost = restricted over unrestricted LiDAR greedy. Variant `mask8f` (corrected canopy,
mask 8, `GREEDY_FULL=1`) is the chain of the final blocks.

### 8.6 Transmissivity check (Discussion)

`multisite/reeval_psi.py` patches `solweig.calculate` with `physics.Tree_settings.Value.Transmissivity = psi` for
psi in 0.03, 0.2 and 0.3, recomputes the no-tree run, and rescores the greedy design, earlier search designs of
`runs_fix` and 30 random designs (seed 42), under CPU shadows without the leaf-on and kernel corrections. It reports
the Spearman correlation of the ranking with the default (`spearman_all`, `spearman_optimised_only`) and the greedy
cooling ratio to the default. Over the ten conditions in `runs_fix`, `spearman_optimised_only` is at least 0.986.

### 8.7 Field check

`satellite/scripts/p3/`. Three Los Angeles schoolyards (`lausd_he`, `lausd_be`, `lausd_se`, 1 km boxes in
EPSG:32611).

- Surfaces: `p3_ept.py` grids the USGS 3DEP point cloud `CA_LosAngeles_1_B23` (box plus 150 m) into DSM (maximum of
  non-noise returns), DTM (mean of ground returns, gaps filled with `rasterio.fill.fillnodata`) and class counts.
  `p3_naip.py` mosaics NAIP 4-band images from the newest year (filling gaps from older years) into NDVI.
  `p3_layers.py` builds buildings from OpenStreetMap footprints plus a 3 x 3 ring where nDSM >= 2 m (these point
  clouds carry no building or vegetation classes), canopy = NDVI >= 0.10 and a non-building return of at least
  2.5 m within a 5 x 5 window, closed and opened 3 x 3, patches of at least 5 m2, and CHM.
- SOLWEIG (`p3_insitu.py`, CPU): land cover 1 by default, 5 vegetation, 7 water, 2 buildings;
  `SurfaceData.prepare(dsm = dtm + bh, dem = dtm, cdsm = chm or zeros, ...)`; Open-Meteo hourly weather shifted to
  PDT and interpolated to 30-minute steps from 05:00 to 19:30. Tmrt at a stop is the 3 x 3 m mean around its GPS
  cell, linearly interpolated in time. `--psi` sets the canopy transmissivity (with-tree run only).
- Shade source per stop (`p3_shade.shadows`, solweig's `calculate_shadows_wall_ht_25` at the stop's own sun
  position): building shade if `1 - bldg_sh > 0.5`; tree shade if `(1 - veg_sh) * (1 - 0.03) > 0.5`.
- Contrasts (`p3_insitu_contrast.py`): each tree- or building-shade stop minus the mean of at least two sun stops at
  the same school within 30 minutes, observed and simulated; the paper uses stops whose LiDAR class agrees with the
  authors' shade class (n = 13 tree-shade stops).
- Beyond-shadow fit (`p3_insitu_spill.py`, `p3_insitu_spill_fit.py`): sunlit stops (LiDAR sun, authors unshaded,
  sun elevation above 20 degrees), OLS of observed minus no-tree Tmrt on the simulated tree effect with school fixed
  effects, cluster bootstrap over school and transect (2,000 resamples, seed 42). The clean subset
  (`d_kdown > -20` W/m2, n = 117) was defined after the first fit.
