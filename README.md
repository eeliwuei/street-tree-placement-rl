# Learned street tree placement for radiant cooling across cities

This repository holds the code, configuration and small result files behind the paper *How much does optimized tree placement
add over practice rules? Radiant cooling in 538 urban blocks of 52 cities* (Zhiying Jin, Wei Liu and Seojin Jang, DeepFarm Inc.; manuscript prepared for
Sustainable Cities and Society). The study places ten new trees (small: 5 m tall, 3 m crown; large: 12 m tall, 7 m
crown) in 538 urban blocks of 52 cities, giving 1,076 conditions, and scores every design with the open-source SOLWEIG
model as the area-mean reduction of mean radiant temperature (Tmrt) between 09:00 and 16:00 (seven hourly steps) on a
clear summer day. It contains a headless port of the TreePlanter greedy optimiser (the reference design), eight
practice planting rules, search baselines (physics greedy, hill climbing, a genetic algorithm and iterated local
search), a fully convolutional placement policy trained with a group-relative policy gradient against SOLWEIG, the
open-data block generator with a LiDAR-trained canopy correction, the statistics of the paper, and a field check
against cart measurements at three Los Angeles schoolyards. The trained policy is evaluated on 332 held-out
conditions, 162 of them in nine cities it never saw. Without any additional SOLWEIG evaluation it reaches on average
1.053 times the cooling of the greedy design.

A precise description of every algorithm, with function names and hyperparameters, is in
[docs/ALGORITHM.md](docs/ALGORITHM.md). Data sources and licences are in [docs/DATA.md](docs/DATA.md).

## What this repository reproduces

"Needs external data" means that the step cannot run from a fresh clone alone: it needs site rasters, downloads,
exported condition files or training logs that are not in the repository (see [Data](#data)). Steps marked "no" run
from the files shipped here.

| Paper part | Directories and scripts | Needs external data |
|---|---|---|
| Sec. 3.1 Sites and data (Table 2, Fig. 1, Supplementary Table S1) | `globalgen/` (open-data blocks), `globalgen/canopy_fix/` (canopy correction, occupancy mask), `citygen/make_city_sites.py` (Amsterdam, Marseille, Phoenix LiDAR blocks), `multisite/gen_bilbao_tiles.py` (Bilbao demo tiles), registries `multisite/generated_sites*.json`, `policy/registry_all_v3.json` | yes (public downloads, 26.6 GB for the canopy correction; a GPU for the U-Net) |
| Sec. 3.2 Simulation, outcome and the three fixes | `multisite/site_problem.py` (SOLWEIG wrapper, day rule, `cool_A`), `backend_debug/` (GPU shadow issue, 3.63 K at `bilbao_w2`), `multisite/nodes_shadow_diag.py` (shadow-kernel offset), `multisite/sanity_checks.py` | yes (site rasters; the `backend_debug` GPU runs need a GPU that the wgpu backend of solweig can use, e.g. Vulkan on Linux) |
| Sec. 3.3-3.4 Planting problem, reference design, practice rules (Table 3) | `treeplanter/tp_problem.py`, `treeplanter/tp_baselines.py` (TreePlanter port, `SPEC.md`), `globalgen/canopy_fix/noplant_patch.py` (`greedy_full`), `policy/export_site.py`, `policy/submod_bound.py`, `experiments/rules/gen_rules_v2.py`, `experiments/rules/eval_rules.py` | yes (site rasters, `policy/exported_fix2/`) |
| Sec. 3.5 Search baselines | `experiments/e123/e3.py` (physics greedy, hill climbing 400), `experiments/e123/e4.py` (hill climbing 96), `experiments/rules/e6.py` (genetic algorithm, iterated local search) | yes (site rasters, policy designs) |
| Sec. 3.6 Learned placement policy | `policy/train_policy.py`, `policy/phys_worker.py`, `policy/run_p11_grpo.sh` (stage 1), `policy/run_p16.sh` (stage 2), lineage runs `run_p10g.sh`, `run_p12d.sh`, `run_p13.sh`, `run_p15.sh`, `export_spill2.py`, `fit_out_model.py`; run records in `policy/runs/*/` | yes (`policy/exported_fix2/`, a CUDA GPU, 24 CPU workers) |
| Sec. 3.7 Evaluation and statistics | `experiments/rules/cluster_ci.py`, `extra_stats.py`, `analyze_rules.py`, `e6_analyze.py`, `budget_curves.py`, `experiments/e123/e123_report.py`, `e4_report.py`, `f3.py`, `experiments/exit/make_split.py` (`split_v1.json`) | no for the summaries (inputs shipped); see the notes for `extra_stats.py` and `analyze_rules.py` |
| Sec. 4.1, Fig. 3 and Supplementary S12 (placement dividend over practice rules) | `experiments/rules/analyze_rules.py` -> `rules_summary.json`, `rules_rows.json`, `rules_analysis95_e6.txt` | yes for a rerun (reads training-run `designs.jsonl`); final outputs shipped |
| Sec. 3.8, Sec. 4.2-4.3, Tables 4-6 and 8, Fig. 4 and 5 (plantable ground without carriageways) | `experiments/ped/plantable2_PROTOCOL.md` (fixed before the run; hashes in `plantable2_PROTOCOL.sha256`), `plantable2.py` (corrected targeted rules, interior designs, search in the interior), `plantable2_analyze.py` -> `plantable2_report.txt`, `plantable2_summary.json`; per-condition designs, trunk positions and cooling in `plantable2_out.tar.gz`; numbers computed after the fixed analysis: `posthoc_table4.py` (last two rows of Table 4), `posthoc_interior.py` (interior count of whole-zone designs), `posthoc_misc.py` (best single designs, shares of block cooling, values of Fig. 4) | no for the analysis (unpack `plantable_out.tar.gz` and `plantable2_out.tar.gz` in `experiments/ped/` first); yes for a rerun |
| Supplementary S10, first run on plantable ground, and the off-sample settings of Table 6 | `experiments/ped/plantable_PROTOCOL.md`, `plantable.py`, `plantable_analyze.py` -> `plantable_report.txt`, `plantable_summary.json`; `plantable_roads.py` -> `plantable_roads.json` (trunks on carriageways); `layout_plantable.py` (Fig. 5); per-condition results in `plantable_out.tar.gz` | no for the analysis; yes for a rerun |
| Sec. 4.2 comparison of the two aims, Supplementary S10 added comparisons, corrected second day (Table 6) and late afternoon on plantable ground | `experiments/ped/posthoc_v9.py` -> `posthoc_v9_report.txt`, `posthoc_v9_summary.json`; `plantable_fix_day2.py` (rescoring; the `DAY2` lines of `plantable_report.txt` and `plantable2_report.txt` had 40 conditions one hour off and are replaced by `posthoc_v9_report.txt`) | no for the statistics (`plantable_fix_out.tar.gz`, `plantable_out.tar.gz` and `plantable2_out.tar.gz` shipped, unpack in `experiments/ped`) |
| Supplementary S10 (cooling in the frontage zone on all open ground, called `P`, "pedestrian" or "zone" in the code; transmissivity 30 %) | `experiments/ped/ped_eval.py` (SOLWEIG reruns with hourly fields), `ped_analyze.py` -> `ped_summary.json`, `ped_diag_all.py` -> `ped_diag_all.json` (trunk positions, all 332 conditions; `ped_diag.py` sampled small trees only), `ped_diag_rules.py` -> `ped_diag_rules.json` (trunks inside the zone); all eight rules scored in the zone: `ped_rules.py`, `ped_rules_analyze.py` -> `ped_rules_summary.json` (per-condition `ped_rules_out/`); frontage greedy: `zone_greedy.py`, `zone_greedy_analyze.py` -> `zone_greedy_summary.json` (per-condition `zone_greedy_out/`); earlier layout figure: `layout_export.py`; per-condition results `experiments/ped/ped_out/` | yes for a rerun (site rasters, `policy/exported_fix2/`, rule designs, `e12_results.jsonl`); no for `ped_analyze.py` |
| Supplementary S10 (other settings and zone widths, street zone) | `experiments/ped/zone_robust.py` -> `zone_robust_out/`, `street_zone.py` (street segments in `street_osm/`, then street greedy) -> `street_zone_out/`, `zone_checks.py` -> `zone_checks.json` | yes for `zone_robust.py` and `street_zone.py` (site rasters; `street_zone.py` also needs the cooling maps that `zone_robust.py` writes); no for `zone_checks.py` |
| Sec. 4.1 by climate group, policy gain by city (Supplementary S5), exceedance shares, field pairs (Supplementary S9) | `experiments/rules/review_checks.py` -> `review_checks.json` | no |
| Sec. 3.4 and Supplementary S4 (greedy with corrected kernel and common spacing) | `experiments/rules/greedy_k0_check.py` -> `greedy_k0_check.json`, `greedy_spacing.py` -> `greedy_spacing_out/`, `greedy_spacing_analyze.py` -> `greedy_spacing_check.json` | yes for `greedy_spacing.py` and `greedy_k0_check.py` (`policy/exported_fix2/`); no for `greedy_spacing_analyze.py` |
| Table 7 (transfer to held-out blocks and unseen cities) | `experiments/e123/e12.py`, `experiments/rules/cluster_ci.py`, `extra_stats.py`, `experiments/paper_dl/e3sum.py`, `chk2.py` | no for the statistics (`e12_results.jsonl`, `e3_out/` shipped) |
| Supplementary S6 (equal-budget search) | `experiments/e123/e4.py`, `e4_report.py`, `experiments/rules/budget_curves.py`, `e6.py`, `e6_analyze.py` | no for the summaries (`e4_out/`, `e6_out/` shipped) |
| Supplementary S5 (policy gain and block form) | `experiments/e123/f3.py`, `f3_train.py`, `experiments/rules/extra_stats.py` | no for the statistics (`f3_features.jsonl`, `f3_train_features.jsonl` shipped); yes for a rerun of `f3.py` / `f3_train.py` (site rasters) |
| Supplementary S2 (policy under other simulation settings and by location) | `experiments/e123/e123_lib.py` (`VARIANTS`, `fields`, `decompose`), `e12.py`, `e123_report.py`, `experiments/rules/cluster_ci.py` | no for the statistics |
| Open-data versus LiDAR test (Sec. 3.7, Sec. 4.4) | `globalgen/validate_physics.py`, `globalgen/canopy_fix/phys_transfer.py`, `phys_masked.py`, `summarize_phys.py`; per-block results in `globalgen/canopy_fix/validation/physics/{best,mask8f}/` | yes (LiDAR and open-data blocks) |
| Earlier check: transmissivity 20 and 30 % on benchmark conditions | `multisite/reeval_psi.py`, `multisite/run_psi.sh`; results `multisite/runs_fix/*/*_n10/psi_sensitivity.json` | yes (site rasters and earlier search designs not shipped) |
| Field check, Los Angeles schoolyards (Discussion, Limitations) | `satellite/scripts/p3/` (`p3_ept.py`, `p3_naip.py`, `p3_layers.py`, `p3_insitu.py`, `p3_insitu_contrast.py`, `p3_insitu_spill.py`, `p3_insitu_spill_fit.py`); results `satellite/results/p3/insitu/` | no for the contrasts and the beyond-shadow fit; yes for the SOLWEIG reruns (USGS 3DEP point cloud, NAIP, OpenStreetMap) |
| Supplementary S3 (imitation round, negative) | `policy/train_policy_exitdev_v1.py`, `policy/run_exit.sh`, `experiments/exit/` | no for `analyze_r0.py` (`demos_r0.jsonl`, `policy/runs/exit_*/done.json` shipped); a rerun needs the training logs and `exported_fix2` |
| Language-model proposal pilot (negative, not in the paper) | `experiments/e5/e5_llm.py`, `run_e5.sh`, `start_qwen.sh`, `e5_report.py`, `experiments/e5_off/`; exploratory follow-ups `e5_extra.py`, `e5_robust.py` | no for `e5_report.py`, `e5_extra.py`, `e5_robust.py`; a rerun needs site rasters, `exported_fix2`, the policy training logs and a local Qwen3-32B server |

The plotting scripts of the figures are not part of this repository; the data files they read
(`rules_rows.json`, `budget_curves.json`, `e6_summary.json`, `f3_features.jsonl`, `cities_index.json`) are.

## Layout

```
street-tree-placement-rl/
  tree_rl_paths.py          ROOT, DATA_ROOT, data_path(), resolve(), interpreter variables PY_*
  requirements/             pip requirements per environment (solweig, torch, data, field)
  docs/                     ALGORITHM.md (methods as implemented), DATA.md (sources and licences)
  treeplanter/              headless GPL-3.0 port of TreePlanter v1.0 (problem, cheap objective, greedy), SPEC.md
  multisite/                SiteProblem: multi-site SOLWEIG wrapper, site registries, site.json files,
                            Bilbao tiling, sanity and shadow-kernel checks, transmissivity check
  backend_debug/            reproduction of the solweig 0.1.0b103 GPU shadow issue (REPORT.md)
  globalgen/                open-data block generator for 46 cities, validation against LiDAR
    canopy_fix/             LiDAR-trained canopy correction (U-Net + XGBoost), occupancy mask, final g3_ blocks,
                            open-data versus LiDAR physics test
  citygen/                  LiDAR block generator (Amsterdam AHN, Marseille IGN LiDAR HD, Phoenix USGS 3DEP)
  solweig_demos/data/       Gothenburg (Kronhuset) met file and citation; the demo rasters must be copied in (see Data)
  policy/                   exporter, policy network and GRPO trainer, SOLWEIG worker, run scripts, run records
    runs/                   args.json (and, where kept, done.json / log.csv / diag.csv) of the paper runs and done.json
                            of the imitation-round runs exit_*; weights of the paper policy only (p16surr_from_p11/last.pt)
  experiments/
    e123/                   E1 rescoring under 8 settings, E2 split by location, E3 30-condition searches,
                            E4 equal-budget hill climbing, F3 site features, reports
    rules/                  practice rules (generation, SOLWEIG scoring, analysis), E6 GA/ILS, bootstrap statistics
    exit/                   fixed data split (split_v1.json), imitation-round demonstrations (demos_r0.jsonl) and analysis
    e5/, e5_off/            language-model proposal pilot (online and offline)
    paper_dl/               checks of numbers quoted in the text
  satellite/                field check at three Los Angeles schoolyards (scripts/p3, results/p3/insitu)
  atlas/                    interactive atlas of the 166 held-out blocks (static page and its data; licence note in atlas/README.md)
```

## Interactive atlas

`atlas/` shows the 166 held-out blocks on a globe and in three dimensions, with the trunk positions of five designs, their
simulated Tmrt reduction and their cooling over the block and in the frontage zone. It needs a web server and a network
connection for MapLibre and the base map:

```bash
python3 -m http.server 8793 --directory atlas    # then open http://localhost:8793
```

Its data come from `experiments/ped/atlas_export.py` (SOLWEIG reruns) and `atlas/build_data.py`.

## Installation

The study used Python 3.11 and separate virtual environments for SOLWEIG, PyTorch training, the geodata build and
the field check. The environments only exchange files (`.npz`, `.json`) and the
line-based JSON protocol of `policy/phys_worker.py`, so they can stay separate. A single environment with all
packages also works.

```bash
python3.11 -m venv venv_solweig && venv_solweig/bin/pip install -r requirements/solweig.txt   # physics, search, rules scoring
python3.11 -m venv venv_torch   && venv_torch/bin/pip install -r requirements/torch.txt       # policy training, rule generation
python3.11 -m venv venv_data    && venv_data/bin/pip install -r requirements/data.txt         # open-data blocks, LiDAR, canopy correction
python3.11 -m venv venv_field   && venv_field/bin/pip install -r requirements/field.txt       # Los Angeles field check
```

Scripts find the interpreters through environment variables, defined in `tree_rl_paths.py`. Each defaults to the
interpreter that runs the script (shell scripts default to `python3`):

| Variable | Used for | Requirements file |
|---|---|---|
| `TREE_RL_PY_SOLWEIG` | every SOLWEIG run: `export_site.py`, `phys_worker.py`, experiments E1-E6, rule scoring, the field-check runs `satellite/scripts/p3/p3_insitu*.py` | `requirements/solweig.txt` |
| `TREE_RL_PY_TORCH` | `train_policy.py`, `submod_bound.py`, `fit_out_model.py`, `gen_rules_v2.py` | `requirements/torch.txt` |
| `TREE_RL_PY_GLOBAL` | `globalgen/` (including `canopy_fix/hk_truth.py`), `citygen/` (Amsterdam, Marseille) | `requirements/data.txt` |
| `TREE_RL_PY_LIDAR` | `citygen` Phoenix, `canopy_fix/truth.py`, `satellite/scripts/p3/p3_ept.py` | `requirements/data.txt` |
| `TREE_RL_PY_CANOPY` | canopy-correction models: `canopy_fix/baselines.py`, `train_unet.py`, `predict.py`, `predict_xgb.py`, `ensemble.py`, `evaluate.py`, `combine_global.py`, `occupied.py` | `requirements/data.txt` |
| `TREE_RL_PY_SAT` | `satellite/scripts/p3/p3_naip.py`, `p3_layers.py` | `requirements/field.txt` |

```bash
export TREE_RL_PY_SOLWEIG=$PWD/venv_solweig/bin/python
export TREE_RL_PY_TORCH=$PWD/venv_torch/bin/python
export TREE_RL_DATA=/path/to/large/disk      # optional: site rasters, downloads, exports and runs go here
python3 tree_rl_paths.py                     # prints ROOT, DATA_ROOT and the interpreters
```

`TREE_RL_DATA` (default: the repository root) is the root for everything large: `multisite/sites/`,
`multisite/cache_fix2/`, `multisite/runs_fix*/`, `solweig_demos/data/`, `treeplanter/download/`, `citygen/download/`,
`globalgen/download/`, `globalgen/work/`, `globalgen/canopy_fix/{download,work,data}/`, `policy/exported_fix2/`,
`policy/runs/`, `satellite/download/`, `satellite/work/`, `satellite/results/`. Paths stored in registries
(`met_file`) are relative to it. If you point it away from the repository, first copy the shipped files of these
folders there (`site.json` files, the two Gothenburg met files, the field data and results, the run records and
`multisite/runs_fix/`).

Hardware. Every SOLWEIG evaluation takes 7-9 s on four CPU threads. Policy training used one H100 GPU for the
network and 24 SOLWEIG worker processes (6 groups of 4, 2 threads each); stage 1 took 36.1 h and stage 2 9.9 h.
The canopy U-Net needs a CUDA GPU. The search experiments ran with 10-50 processes per machine.

Physics switches. All paper results use three environment variables, which the run scripts set:

| Variable | Effect |
|---|---|
| `SOLWEIG_NO_GPU=1` | shadows and sky view on the CPU (the GPU shadow kernel of solweig 0.1.0b103 ignores vegetation with a trunk zone below 1 m) |
| `MS_LEAF_ON=1` | trees leaf-on for blocks simulated in January (southern hemisphere); takes effect only together with `SOLWEIG_NO_GPU=1` |
| `MS_TREE_GROUND=0` | corrected shadow kernel of the cheap objective for policy, rules and search shortlists; leave it unset to reproduce the original TreePlanter greedy |

Cached no-tree runs and results of this physics mode go to `multisite/cache_fix2/` and `multisite/runs_fix2/`.

## Quick start

These commands run from a fresh clone, without site rasters or SOLWEIG, and recompute numbers reported in the paper
from the shipped intermediate results. They need `numpy`, `scipy` and `pandas` (and `pyproj` for the field check).

```bash
# Table 6 and Table 7 intervals (city-cluster bootstrap, 10,000 resamples) -> experiments/rules/cluster_ci.json
python3 experiments/rules/cluster_ci.py
# Table 7 point values and Supplementary Table S2 (cooling by location) -> experiments/e123/e123_report.json
python3 experiments/e123/e123_report.py
# Supplementary S6 (equal-budget hill climbing on 332 held-out conditions)
python3 experiments/e123/e4_report.py
# Supplementary S6: budget curves and the GA / ILS comparison on 162 unseen-city conditions
python3 experiments/rules/budget_curves.py
python3 experiments/rules/e6_analyze.py
# Numbers of the first search set and loss counts quoted in Sec. 4.2
python3 experiments/paper_dl/e3sum.py
python3 experiments/paper_dl/chk2.py
# Field check: shade-minus-sun contrasts (-15.3 K observed, -23.3 K simulated, -17.6 K at 30 % transmissivity, n = 13)
python3 -I satellite/scripts/p3/p3_insitu_contrast.py
# Field check: beyond-shadow fit (0.94 K predicted against 4.4 K model error)
python3 -I satellite/scripts/p3/p3_insitu_spill_fit.py
```

A first SOLWEIG run needs one block with its rasters. Athens uses the SOLWEIG demonstration data
(`solweig_demos/data/athens/`, see [Data](#data)):

```bash
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0
rm multisite/sites/athens/site.json          # the shipped site.json would skip rebuilding the rasters
$TREE_RL_PY_SOLWEIG multisite/site_problem.py --site athens --tree small --hours 9 16
$TREE_RL_PY_SOLWEIG -c "import sys; sys.path.insert(0, 'multisite'); from site_problem import SiteProblem, greedy; \
p = SiteProblem('athens', 'small', (9, 16)); g = greedy(p, 10); print(p.check(p.to_full(g['ys'], g['xs'])))"
```

The first command builds the Athens rasters and prints the block set-up as JSON. The second prints the result of
`check()` for a 10-tree greedy design under the corrected physics, including `cool_A` (K). For the reference greedy of
the paper (original kernel) leave `MS_TREE_GROUND` unset in that call.

## Data

The repository ships code, registries, per-site metadata (`site.json`), run records and the intermediate results
needed for the statistics. It does not ship the following, either because of size or because of licence limits:

| Not included | Why | How to obtain |
|---|---|---|
| Site rasters `multisite/sites/<site>/{DSM,DEM,CDSM,noplant,water,landcover}.tif` of the 460 open-data and 30 LiDAR blocks | derived from ODbL (Overture, OpenStreetMap) and CC BY-NC 4.0 (GlobalBuildingAtlas, 369 blocks) data; share-alike and non-commercial terms would bind the whole repository | rebuild with `globalgen` and `citygen` (below) |
| SOLWEIG and UMEP demonstration rasters (Athens, Bilbao, Gothenburg Kronhuset) and their weather files `athens_2023.epw`, `bilbao_2021.epw` | third-party data distributed with the `solweig` package and UMEP; redistribution terms not checked | copy from the `solweig` / UMEP demo data: `DSM.tif`, `DEM.tif`, `trees.gpkg`, `athens_2023.epw` into `solweig_demos/data/athens/`; `BDSM.tif`, `CDSM.tif`, `DEM.tif`, `bilbao_2021.epw` into `solweig_demos/data/bilbao/`; `DSM_KRbig.tif`, `DEM_KRbig.tif`, `CDSM_KRbig.tif`, `landcover.tif` into `solweig_demos/data/Goteborg_SWEREF99_1200/` |
| TreePlanter test rasters of Järntorget (`DSM.tif`, `DEM.tif`, `CDSM.tif`, `planting_area.shp`) | third-party test data of UMEP TreePlanter | copy into `treeplanter/download/TreePlanterTestData/` (the met file is shipped) |
| Raw downloads (Overture, Meta CHM, Copernicus DEM, Google Open Buildings, GlobalBuildingAtlas, GHSL, WorldCover, Sentinel-2, TMYx weather, LiDAR point clouds and rasters, Microsoft footprints) | size (5.1 GB of network reads for `globalgen`, 26.6 GB for `canopy_fix`); each source keeps its own licence | the generators download them anonymously and log every request to `download/manifest.jsonl` |
| TMYx weather files `globalgen/download/epw/*.epw`, `citygen/download/<city>/*TMYx*.epw` | climate.onebuilding.org terms | downloaded by `globalgen` / `citygen` |
| Canopy-correction model weights and predictions (`runs/unet_v2/best.pt`, `norm.npz`, `runs_v1/xgb/{clf,reg}.json`, `work/global/*/canopy_*.npz`, `noplant_*.npz`) | size | retrain (`canopy_fix`, below); configurations are shipped |
| Exported conditions `policy/exported_fix2/*.npz` (1,076 files) | size; regenerable | `bash policy/run_p10.sh export` |
| Policy checkpoints other than the paper policy (`policy/runs/p16surr_from_p11/last.pt` is shipped) and training logs `designs.jsonl` of the nine corrected-physics runs | size | rerun training; `args.json` of every run is shipped, plus `done.json` (p11, p16ctl, p16surr and the eight imitation-round runs `exit_*`), `log.csv` (p16ctl, p16surr) and `diag.csv` (p11, p16surr) |
| LiDAR point cloud and layers of the Los Angeles schoolyards (`satellite/work/p3/*/ept_grids.npz`, `layers.npz`) | size (about 600 MB of point cloud) | `satellite/scripts/p3/run_insitu.sh` |
| OpenStreetMap buildings of the schoolyards (`satellite/download/lausd_*/osm_buildings_bridges.json`) | live Overpass query; a rerun returns the current map | fetched by `p3_layers.py`; delete `osm_water.json` first so both files are fetched together |

What is shipped and used as input: the registries `multisite/generated_sites.json` (73 LiDAR and Bilbao blocks),
`generated_sites_global.json` (raw-Meta `g_` blocks, used only in the open-data versus LiDAR test),
`generated_sites_global_v3.json` (the 460 final `g3_` blocks); `policy/registry_all_v3.json` (roles, Köppen class,
held-out flag, weather month); `experiments/exit/split_v1.json` (held-out, unseen and seen subsets); the per-city
documents `globalgen/cities/`, `globalgen/cities_g3/` and `globalgen/status/cities.json` (windows, seeds, roles);
the observed field data `satellite/download/insitu/lausd/transects.csv` (Levinson et al., CC BY 4.0) and the
Open-Meteo weather of the three measurement days.

### Rebuilding the sites

```bash
source globalgen/env.sh
PYG=${TREE_RL_PY_GLOBAL:-python3}; PYL=${TREE_RL_PY_LIDAR:-python3}; PYC=${TREE_RL_PY_CANOPY:-python3}; PYS=${TREE_RL_PY_SOLWEIG:-python3}

# 1. LiDAR blocks (30): Amsterdam, Marseille, Phoenix -> multisite/sites/<city>_t*/, multisite/generated_sites.json
$PYG citygen/make_city_sites.py --city amsterdam
$PYG citygen/make_city_sites.py --city marseille
$PYL citygen/make_city_sites.py --city phoenix --work-root <scratch>
#    copy <scratch>/multisite/sites/phoenix_t*/ into multisite/sites/ and <scratch>/citygen/sites_phoenix.json into
#    citygen/ (the EPW stays in citygen/download/phoenix/; copy it there if the first call ran on another machine), then
$PYL citygen/make_city_sites.py --city phoenix --register-existing

# 2. Bilbao tiles (43) from the demo rasters; demo blocks athens, kronhuset, bilbao_w1, bilbao_w2 are built on first use
$PYS multisite/gen_bilbao_tiles.py
#    the shipped site.json of athens, kronhuset and the Bilbao blocks makes prepare_site() skip rebuilding:
#    delete them (or call site_problem.prepare_site(name, force=True)) once the demo rasters are in place

# 3. Raw open-data layers and the original g_ blocks (windows, seeds, roles reused by the final set)
$PYG -u -I globalgen/run_cities.py fetch && $PYG -u -I globalgen/run_cities.py build
$PYG -I globalgen/validate_rasters.py && $PYG -I globalgen/summarize_validation.py

# 4. Canopy correction (see the caveats below)
$PYG -I globalgen/canopy_fix/fetch_inputs.py --cities <24 LiDAR truth cities of cf_common.CITIES, without hongkong>
$PYG -I globalgen/canopy_fix/fetch_inputs.py --global-all
$PYL -I globalgen/canopy_fix/truth.py --cities <city> ...
$PYG -I globalgen/canopy_fix/make_dataset.py
$PYC -I globalgen/canopy_fix/baselines.py
$PYC -I globalgen/canopy_fix/train_unet.py --name unet_v2 --gpu 0 --iters 8000 --batch 16
$PYC -I globalgen/canopy_fix/predict.py --run unet_v2 --cities albuquerque sanjuan toulouse honolulu boston amsterdam marseille phoenix
$PYC -I globalgen/canopy_fix/ensemble.py --name ens_v2_xgb --members unet_v2 xgb --height-from unet_v2
$PYC -I globalgen/canopy_fix/evaluate.py --methods raw lin lin_ndvi xgb unet_v2 ens_v2_xgb --tag _all
$PYC -I globalgen/canopy_fix/predict.py --run unet_v2 --global-all
$PYC -I globalgen/canopy_fix/predict_xgb.py --dirs $TREE_RL_DATA/globalgen/canopy_fix/work/global/*
$PYC -I globalgen/canopy_fix/combine_global.py --name ens_v2_xgb --dirs $TREE_RL_DATA/globalgen/canopy_fix/work/global/*

# 5. Occupancy mask and the final 460 g3_ blocks -> multisite/sites/g3_*/, multisite/generated_sites_global_v3.json
$PYG -I globalgen/canopy_fix/ms_footprints.py
$PYC -I globalgen/canopy_fix/occupied.py curve
$PYG -I globalgen/canopy_fix/valgreedy.py build
SOLWEIG_NO_GPU=1 $PYS -I globalgen/canopy_fix/valgreedy.py run 0 1
$PYG -I globalgen/canopy_fix/valgreedy.py collect
$PYC -I globalgen/canopy_fix/occupied.py apply mask8 8 $TREE_RL_DATA/globalgen/canopy_fix/work/global/*
$PYC -I globalgen/canopy_fix/occupied.py apply mask2 2 $TREE_RL_DATA/globalgen/canopy_fix/work/global/*
$PYG -I globalgen/canopy_fix/regen_v2.py --run ens_v2_xgb --prefix g3 --noplant-tag mask8

# 6. Physics check and mask fallback (mask8 -> mask2 -> none where greedy cannot place 10 trees)
for i in 0 1 2 3 4 5; do VERIFY_SET=v3 SOLWEIG_NO_GPU=1 RAYON_NUM_THREADS=4 $PYS -I globalgen/canopy_fix/verify_v2.py --part $i --parts 6 & done; wait
VERIFY_SET=v3 $PYS -I globalgen/canopy_fix/verify_v2.py --collect
$PYG -I globalgen/canopy_fix/g3_fallback.py next    # then verify_v2.py --only <failed sites> and --collect; at most 2 rounds

# 7. Download and licence documents
$PYG -I globalgen/make_docs.py && $PYG -I globalgen/canopy_fix/make_manifest.py
```

Caveats for an exact rebuild of the canopy correction. The deployed members were trained before the thin-line
cleaning of the truth: `unet_v2` and the XGBoost member used 16 training cities including Washington DC and El Paso
(`data_v1/index.json`, `runs/unet_v2/config.json`, `runs_v1/xgb/params.json`). To reproduce them, train on the
uncleaned truth with an explicit list of those 16 cities, then move `runs/xgb` to `runs_v1/xgb`, which
`occupied.py` reads (`predict_xgb.py` and `ensemble.py` read `runs/xgb`, so run them before the move). The `unet_v2`
run was stopped after the evaluation at iteration 2,500, which `best.json` records (threshold 0.25). Hong Kong (listed
in `cf_common.CITIES` and `data/index.json`) takes its truth from `globalgen/canopy_fix/hk_truth.py` instead of
`truth.py`: classified airborne LiDAR of Sha Tin (Zenodo record 13311916, CC BY 4.0; download `validation.zip` to
`globalgen/canopy_fix/download/hk_zenodo/`), georeferenced to Overture footprints by cross-correlation; run it
before `make_dataset.py`. The physics
check of step 6 used the July day for all blocks, including the 110 southern-hemisphere blocks that the experiments
simulate in January.

## Reproducing the results

All commands run from the repository root unless a script changes directory itself (the run scripts do). The order
below follows the dependencies: export, training, evaluation of the policy, rules and searches, then statistics.
Commands that run inside the policy data folder use two shell variables:

```bash
REPO=$PWD; POL="${TREE_RL_DATA:-$REPO}/policy"
```

The experiment scripts resume: they skip conditions whose results already exist (`e12_results.jsonl`, `e3_out/`,
`e4_out/`, `e6_out/`, `rules_v2_out/`, `psi_sensitivity.json`). Move the shipped results away before a full rerun.

### 1. Export the 1,076 conditions

```bash
bash policy/run_p10.sh export        # writes export_fix2_logs/sites.txt (538 sites), exported_fix2/*.npz, exported_fix2/spill2/
```

Each `.npz` holds the cheap-objective weights `W`, the shadow kernel `K`, candidate cells, static maps, the climate
vector and the TreePlanter greedy design with its SOLWEIG cooling `greedy_A` (the ratio denominator). The `spill2/`
files are needed only by the lineage runs p10g, p12d and p13ratio and by `fit_out_model.py`.

Near-optimality of greedy on the cheap objective (1.0081 small, 1.0197 large):

```bash
cd "$POL" && $TREE_RL_PY_TORCH "$REPO/policy/submod_bound.py" --exported exported_fix2 --out runs/submod_bound; cd "$REPO"
```

### 2. Train the policy

```bash
bash policy/run_p11_grpo.sh 42 0        # stage 1: 300 GRPO iterations from the prior (p11_grpo_fix2_dil_s42)
# surrogate warm-start data for stage 2 (designs.jsonl of three lineage runs)
bash policy/run_p10g.sh 42 0
bash policy/run_p10g.sh 43 0
(cd "$POL" && $TREE_RL_PY_TORCH "$REPO/policy/fit_out_model.py" --exported exported_fix2 --labels ../multisite/runs_fix2 \
    --registry "$REPO/policy/registry_all_v3.json" --out runs/out_model)   # learned prior of p13ratio; needs per-tree labels (docs/ALGORITHM.md)
bash policy/run_p13.sh 42 0 ratio
bash policy/run_p16.sh surr 0 40        # stage 2: final paper policy (p16surr_from_p11, iteration 40)
bash policy/run_p16.sh ctl 0 40         # control arm without the surrogate (p16ctl_from_p11)
```

Each run writes `args.json`, `log.csv`, `diag.csv`, `designs.jsonl`, `best.pt`, `last.pt` and `done.json` under
`$POL/runs/<name>/`. The evaluation at the final iteration is only in `done.json` (`final_eval`) and in the
`designs.jsonl` rows with `tag = eval`; `log.csv` carries the previous evaluation on its last row. The paper policy is
the deterministic design of `p16surr_from_p11` at iteration 40 (`best.pt` = `last.pt`): 1.0587 on the 744 training
and 1.0531 on the 332 held-out conditions. The analysis of the practice rules and the imitation round also read the
`designs.jsonl` of `run_p12d.sh 42 0` and `run_p15.sh ctl|surr 0 60` (lineage).

A checkpoint of your own training can be scored without further training (deterministic designs on all 1,076
conditions). The weights of the paper policy are shipped as `policy/runs/p16surr_from_p11/last.pt`. The SOLWEIG workers inherit the physics switches, so set them first:

```bash
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0
cd "$POL" && $TREE_RL_PY_TORCH "$REPO/policy/train_policy.py" --exported exported_fix2 --out runs/eval_only \
  --phys-python "$TREE_RL_PY_SOLWEIG" --registry "$REPO/policy/registry_all_v3.json" --init runs/p16surr_from_p11/last.pt \
  --iters 0 --arch dil --channels 32 --algo grpo --spill2-all --rich-obs --gamma-init 1.0 --kl-coef 0.02 \
  --groups 6 --workers-per-group 4; cd "$REPO"
```

### 3. Data split

```bash
python3 experiments/exit/make_split.py          # split_v1.json (shipped; sha256 prefix 4290fd3560ba2260)
```

`e4_configs.txt` is the `held_out` list (332) and `e6_fwd.txt` the `unseen` list (162) of `split_v1.json`.

### 4. Practice rules (Table 4, Fig. 3)

```bash
bash experiments/rules/gen_then_eval.sh 10 10   # gen_rules_v2.py (torch env) -> rules_v2_designs.jsonl, then eval_rules.py for every condition
cd experiments/rules && WITH_E6=1 python3 analyze_rules.py > rules_analysis95_e6.txt && cd ../..   # after step 6 (E6)
```

`gen_rules_v2.py` stores the hash of its own source in the manifest and `eval_rules.py` copies it into every
result, so any edit to the generator changes the version tag of new results.

### 5. Held-out rescoring, split by location and first search set (Tables 5 and 7, Supplementary Table S2)

```bash
bash experiments/e123/run_e12.sh 50              # E1 (8 settings) + E2 on 332 held-out conditions -> e12_results.jsonl
cd experiments/e123 && python3 e123_report.py > e12_final_report.txt && cd ../..
cd experiments/e123 && python3 pick_e3.py > e3_configs.txt && cd ../..   # 30 conditions (shipped)
bash experiments/e123/run_e3.sh 6 10             # physics greedy + hill climbing from 3 starts, 400 evaluations -> e3_out/
python3 experiments/paper_dl/e3sum.py
```

### 6. Equal-budget search (Supplementary S6)

```bash
bash experiments/e123/run_e4.sh e4_configs.txt 6          # hill climbing, 96 evaluations, V0 and isotropic sky -> e4_out/
cd experiments/e123 && python3 e4_report.py > e4_report.txt && cd ../..
bash experiments/rules/run_e6.sh e6_fwd.txt 6 16          # GA and ILS on 162 unseen-city conditions -> e6_out/
python3 experiments/rules/e6_analyze.py                   # e6_summary.json, e6_rows.json
python3 experiments/rules/budget_curves.py                # budget_curves.json
```

The configuration lists are given relative to the script directory, because the scripts change into it.

### 7. Where transfer fails (Fig. 6) and statistics

```bash
export SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0
$TREE_RL_PY_SOLWEIG experiments/e123/f3.py 16          # after E1-E4: f3_features.jsonl (shipped)
$TREE_RL_PY_SOLWEIG experiments/e123/f3_train.py 16    # f3_train_features.jsonl (shipped; a rerun needs site rasters)
python3 experiments/rules/cluster_ci.py                # Tables 5 and 7 intervals
python3 experiments/rules/extra_stats.py               # seen-city row, Köppen groups, Spearman with BH-FDR, regression
python3 experiments/paper_dl/chk2.py
```

`extra_stats.py` reads the shipped `f3_train_features.jsonl` for the regression scaled by the training-set standard
deviation and runs from the shipped files alone; its output is `extra_stats.json`.
The script of the out-of-distribution count (five-nearest-neighbour distance over eight descriptors) is not included.

### 8. Simulation checks (Sec. 3.2)

```bash
bash backend_debug/batch1.sh                     # GPU and CPU base runs (GPU runs need a wgpu-capable GPU, e.g. Vulkan)
cd backend_debug && python3 summary_tags.py bilbao_w2 gpu_a cpu_a && cd ..
cd backend_debug && $TREE_RL_PY_SOLWEIG synthetic.py --run gpu && SOLWEIG_NO_GPU=1 $TREE_RL_PY_SOLWEIG synthetic.py --run cpu \
  && $TREE_RL_PY_SOLWEIG synthetic.py --compare gpu cpu && cd ..
SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 $TREE_RL_PY_SOLWEIG multisite/nodes_shadow_diag.py athens small   # repeat with MS_TREE_GROUND=0
SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 $TREE_RL_PY_SOLWEIG multisite/sanity_checks.py --site athens
```

`summary_tags.py` averages hours 9 to 16 inclusive (8 steps) and prints +3.629 K for `bilbao_w2`; over the 7 steps
of the paper window the difference is +3.644 K. `backend_debug/runjob.sh` with the variant lists `jobs2.txt` to
`jobs6.txt` repeats the runs that isolate the cause.

### 9. Transmissivity 20 and 30 % (Discussion)

```bash
bash multisite/run_psi.sh
```

`reeval_psi.py` skips a condition whose `psi_sensitivity.json` exists (the shipped results); move them away to rerun.
The Spearman correlation over optimised designs also needs the earlier search designs `runs_fix/*/*_n10/s*_A_s*.json`,
which are not shipped.

### 10. Open-data versus LiDAR test

```bash
$TREE_RL_PY_GLOBAL -I globalgen/canopy_fix/make_val_sites.py --run ens_v2_xgb --variant ens2
SITES="amsterdam_t0000_0000 amsterdam_t0300_0300 amsterdam_t0300_0900 amsterdam_t0600_0600 marseille_t0000_0000 marseille_t0300_0000 \
marseille_t0900_0300 marseille_t1200_0000 phoenix_t0000_0600 phoenix_t0600_0300 phoenix_t0600_0600 phoenix_t0900_0300"
SOLWEIG_NO_GPU=1 $TREE_RL_PY_SOLWEIG -I globalgen/canopy_fix/phys_transfer.py --variant best --n-random 20 --sites $SITES
$TREE_RL_PY_GLOBAL -I globalgen/canopy_fix/phys_masked.py build --variant mask8f --cfg 8
GREEDY_FULL=1 SOLWEIG_NO_GPU=1 $TREE_RL_PY_SOLWEIG -I globalgen/canopy_fix/phys_masked.py run --variant mask8f --sites $SITES
$TREE_RL_PY_GLOBAL -I globalgen/canopy_fix/summarize_phys.py best mask8f
```

The twelve blocks are fixed inputs. `GREEDY_FULL=1` selects the greedy without early stop and must be set by hand.
The shipped summary `results/physics_best_ens2_mask2_mask8_mask8f.md` also covers intermediate variants whose
per-block files are not shipped. Mean keep 0.887 (median 0.950, minimum 0.563) for the final chain.

### 11. Field check at three Los Angeles schoolyards

```bash
sh satellite/scripts/p3/run_insitu.sh                         # 3DEP point cloud, NAIP, OSM -> 1 m layers; SOLWEIG at transmissivity 0.03
SOLWEIG_NO_GPU=1 $TREE_RL_PY_SOLWEIG -I satellite/scripts/p3/p3_insitu.py --psi 0.3   # stops_psi0.3.csv
python3 -I satellite/scripts/p3/p3_insitu_contrast.py         # contrasts.csv, contrast_summary.csv
sh satellite/scripts/p3/run_insitu_spill.sh                   # stops_flux.csv
python3 -I satellite/scripts/p3/p3_insitu_spill_fit.py        # spill_fit.json
```

The paper uses the `tree` rows with LiDAR and author shade classes in agreement in `contrast_summary.csv`
(n = 13) and the post hoc clean subset of `spill_fit.json` (n = 117). The transmissivity of 0.30 was a single value
tried after the default result. `summary.csv` reports absolute bias by shade source over all stops and is not the
source of any number in the paper.

### 12. Supplementary analyses

```bash
# S3, imitation round 0 (pre-registration in experiments/exit/PREREG.txt)
python3 experiments/exit/build_demos.py                       # demos_r0.jsonl, demos_c1.jsonl (reads the nine training logs)
bash policy/run_exit.sh exit_c0_init r0 lse 1 0 0
bash policy/run_exit.sh exit_r0_lse_s1 r0 lse 1 0 30
bash policy/run_exit.sh exit_r0_lse_s2 r0 lse 2 0 30
bash policy/run_exit.sh exit_r0_max_s1 r0 max 1 0 30
bash policy/run_exit.sh exit_c1_self_s1 c1 lse 1 0 30
bash policy/run_exit.sh exit_c1_self_s2 c1 lse 2 0 30
bash policy/run_exit.sh exit_r0_lse_lr2e5_s1 r0 lse 1 0 30 --lr-exit 2e-5
bash policy/run_exit.sh exit_c1_self_lr2e5_s1 c1 lse 1 0 30 --lr-exit 2e-5
python3 experiments/exit/analyze_r0.py                        # runs from the shipped demos_r0.jsonl and exit_*/done.json
# Language-model proposal pilot (not in the paper): serve Qwen3-32B Q4_K_M with llama.cpp llama-server on 127.0.0.1:18631
#   (-c 98304 -np 4 --jinja --reasoning-format deepseek), or point E5_URL to another OpenAI-compatible endpoint
LLAMA_SERVER_BIN=/path/to/llama-server QWEN_GGUF=/path/to/Qwen3-32B-Q4_K_M.gguf bash experiments/e5/start_qwen.sh
bash experiments/e5/run_e5.sh experiments/e5 menu_random,rule,rule_hist,llm,llm_think 2
bash experiments/e5_off/run_off.sh menu_random,rule,rule_hist,llm,llm_think 2   # offline fixed-state comparison
python3 experiments/e5/e5_report.py                           # reads e5_out/, e5_out_2/ (two machines) and e5_offline_out/
python3 experiments/e5/e5_extra.py                            # exploratory follow-up: arms vs menu_random, cheap vs true gain
python3 experiments/e5/e5_robust.py                           # exploratory follow-up: robust offline metrics, split by start
```

`e5_extra.py` and `e5_robust.py` are exploratory analyses of the E5 pilot added after the planned summary
(not pre-specified); they read the same shipped result files as `e5_report.py`.

## Third-party data in this repository

The following third-party files are redistributed here under their own terms:

| File | Source | Licence |
|---|---|---|
| `satellite/download/insitu/lausd/transects.csv` | Levinson et al., schoolyard cart measurements, Zenodo, doi:10.5281/zenodo.23433299 | CC BY 4.0 |
| `solweig_demos/data/Goteborg_SWEREF99_1200/gbg19970606_2015a.txt` (met file) | SOLWEIG / UMEP demonstration data (Lindberg et al. 2008, 2018; see `CITATION.md` in that folder) | GPL-3.0 |
| `treeplanter/download/TreePlanterTestData/metfile.txt` | TreePlanter test data (Wallenberg, Lindberg and Rayner, 2022) | terms of UMEP TreePlanter |

`globalgen/canopy_fix/hk_truth.py` reads the Hong Kong annotated airborne LiDAR point clouds (Zenodo record
13311916, CC BY 4.0; original LiDAR of the Hong Kong Government, CEDD); the point clouds themselves are downloaded,
not shipped. Full citations of all data sources are in [docs/DATA.md](docs/DATA.md).

## Reproducibility notes

- Training used one seed (42). GPU nondeterminism and the asynchronous return of SOLWEIG results (which changes the
  order of `designs.jsonl` and with it the window of the surrogate) mean that a rerun is not bitwise identical.
- `train_policy.py` is a backward-compatible superset of the versions that ran the lineage runs; new options default
  to off. The defaults of its command line differ from the paper settings, which live in the run scripts and in
  `policy/runs/*/args.json`.
- The no-tree SOLWEIG run of each block under the training physics is cached under `multisite/cache_fix2/`, so the
  first evaluation of a block takes longer. The E1 settings and the E4 isotropic-sky runs recompute the no-tree run
  for every condition.

## Citation

```bibtex
@article{liu_street_tree_placement,
  author  = {Liu, Wei},
  title   = {How much does optimized tree placement add over practice rules? Radiant cooling in 538 urban blocks of 52 cities},
  journal = {Sustainable Cities and Society},
  note    = {Submitted},
  year    = {2026}
}
```

Software citation metadata is in [CITATION.cff](CITATION.cff).

## Licence

This repository is released under the GNU General Public License v3.0 ([LICENSE](LICENSE)).
`treeplanter/tp_problem.py` and `treeplanter/tp_baselines.py` are ports of the TreePlanter tool of UMEP-processing
(Wallenberg, Lindberg and Rayner, 2022; https://github.com/UMEP-dev/UMEP-processing), which is GPL-3.0, and
`multisite/site_problem.py` builds on them; GPL-3.0 for the whole repository follows from these files. The port
follows the current UMEP-processing source, not the Zenodo archive of the TreePlanter paper; the deviations are
listed in `treeplanter/SPEC.md`. The street segments in `experiments/ped/street_osm/` come from the Overture Maps transportation theme (release 2026-11-18.0), (c) OpenStreetMap contributors and Overture Maps Foundation, and are available under the ODbL 1.0. Data produced with this code carry the licences of their sources
([docs/DATA.md](docs/DATA.md)); in particular blocks built with GlobalBuildingAtlas heights are for non-commercial
use only.
