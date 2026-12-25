# Plantable-ground and off-sample checks: protocol

Written 2026-12-24, before any run of `plantable.py`. Known at that time: all earlier results of the paper, four internal
reviews, and the share of trunks near road centerlines in the earlier designs (street greedy 57 % within 3.5 m).

**Why.** Earlier designs could put trunks on carriageways, the zone comparisons set a zone-aimed greedy against rules that
were mostly not aimed at the zone, and every design was scored in the hours, day and physics it was optimized for.

**Plantable ground M.** Original candidate cells minus carriageways. Carriageway: cells whose centre lies within the half
width (assumed; the data give no widths) of the centerline of a non-tunnel road segment: motorway, trunk, primary 6.0 m;
secondary 5.0 m; tertiary 4.0 m; unclassified, residential 3.0 m; living_street, service 2.5 m; plus 0.5 m clearance.
Sensitivity W: half widths plus 2 m. Zones that are counted do not change (frontage P: 2-6 m from buildings; street R: ground
within 10 m of mapped streets and footpaths; block A).

**Designs on M** (ten trees, both sizes, 332 held-out conditions, common spacing of one crown diameter, corrected kernel):
- greedy for the block (GM), the frontage zone (ZM) and the street zone (SM);
- the six tier-1 rules as published in the paper, on M, five seeds;
- rules aimed at the street zone, five seeds: `kerb_row` (rows at two crown diameters along the carriageway edge, cells 0-3 m
  from it, start anywhere), `kerb_sunny` (same, sunniest 30 % of these cells), `street_sunny_row` (the sunny row on candidate
  cells in R), `street_sunniest` (cells of R from the sunniest down, two crown diameters apart), `street_random`;
- rules aimed at the frontage zone, five seeds: `building_side` (above), `bside_2d` (the same at two crown diameters),
  `front_sunniest` (cells 2-6 m from any wall from the sunniest down, whatever the orientation, two crown diameters apart; sun
  taken from the no-tree shadows), `front_random`.
Rules use geometry and no-tree sun only. Conditions without 500 cells of R, and designs with fewer than ten trees, are left
out and counted.

**Main measures.** Zone cooling under the main settings. For each zone the best targeted rule is chosen per condition on the
seed mean (favourable to the rules).
1. Optimization gain = zone greedy minus best targeted rule.
2. Targeting gain = best targeted rule minus best untargeted rule (six rules on M; `building_side` counts as targeted for P).
Each as K, as ratio of mean coolings and as mean of per-condition ratios, with 95 % city-cluster bootstrap (10,000 draws, seed 0).
Reading: a gain is claimed only if its interval lies above 0. The abstract and highlights then quote gain 1, not greedy
against untargeted rules. If gain 1 is not above 0 for a zone, the paper says that optimization added nothing clear there.

**Off-sample scoring** (fixed designs, nothing optimized again; first valid seed of each rule; rule choice kept from the main
settings, so it is not favourable to greedy or rules by re-selection):
- T30 transmissivity 0.30; ISO isotropic sky;
- HALF the same day at 09:30-15:30 (weather interpolated between hours);
- DAY2 the July or January day with the median daily radiation, 09:00-15:00;
- LATE the main day to 18:00: windows 16:00-18:00 and 09:00-18:00.
Designs: GM, ZM, SM, the targeted rules, the original greedy, policy, six original rules, and the best found design whose
positions are stored (BF). Measures: gain 1 for both zones; block-mean dividend BF minus best tier-1 rule; policy minus greedy.
Reading: a claim is called robust only for settings in which its interval lies above 0; every setting is reported.

**Analyses without new simulation.** Policy minus prior with city bootstrap (all held-out, unseen cities); frontage results at
absolute latitude below and above 23.5 degrees; results on ground at least 50 m inside the block edge (blocks are simulated
without their surroundings); group results with city-resampled intervals; roadway shares of all designs.

Everything is reported whatever the outcome. Changes after the first full run are listed below with date and reason.
