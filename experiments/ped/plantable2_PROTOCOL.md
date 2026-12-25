# Plantable ground, second run: corrected rules, interior designs, search

Written 2026-12-25, before any run of `plantable2.py`. Known at that time: all results of `plantable_report.txt` and the
second internal review. The first run stays on record and is reported.

**Why.** (1) The kerb rules followed all carriageways, but the street zone leaves out motorways and service roads, so part of
their trees stood outside the zone. (2) Targeted rules that could not fit ten trees were dropped, while greedy may always put
the rest of its trees next to the zone. Two blocks with small street zones (Kinshasa t0600_0600, Tehran t0600_0900) then gave a
third of the street optimization gain. (3) Near the block edge the missing surroundings leave the ground too sunny; the
interior check counted cooling where no design was aimed. (4) The street zone counts shade on carriageways. (5) Targeting gain
mixed aiming with the skill of the rule. (6) No search had been run on plantable ground.

**Changes to the targeted rules.** Kerb rules use only kerb cells inside the street zone. The random rules draw up to 20 times.
If a targeted rule places fewer than ten trees, the rest go to the free candidate cells nearest to the zone, at one crown
diameter (a zone too small for ten trees is served from its surroundings, as greedy may do). Nothing else changes; five seeds.

**Ground counted.** A, P, R as before; interior A_in, P_in, R_in (at least 50 m inside the edge); walkable R_w and P_w (zone
without carriageways); O_P and O_R, the block ground outside each zone.

**Designs.**
- C1 whole block: greedy GM, ZM, SM (stored positions), greedy aimed at R_w and P_w, six untargeted and nine targeted rules.
- C2 interior: candidates and counted ground both limited to the interior: greedy for A_in, R_in, P_in; all rules, three seeds.
- C3 original designs (greedy, policy, best stored design, best tier-1 rule) recounted on A_in and off carriageways.
- C4 off-sample settings as before for the rule now best in each condition where its design is new.
- C5 roads 2 m wider: targeted street rules again.
- D search: hill climbing with 96 evaluations (moves of e4.py, seed 0) from the interior greedy for A_in, candidates as C2.

**Measures.** Ratio of means, difference in K and median difference, 95 % city-cluster bootstrap (10,000 draws, seed 0).
Three steps for each zone, on one common set of conditions:
1. aiming = random inside the zone minus random on all plantable ground;
2. rule skill = best targeted rule (per condition, seed mean) minus random inside the zone;
3. optimization = zone greedy minus best targeted rule.
Also as before: best targeted minus best untargeted rule. Aiming is compared with rule skill plus optimization (placement
within the zone) by the paired difference.
Main results are those of C1; the interior designs C2 are the check for the edge. **Reading:** a gain is claimed without
qualification only if its interval lies above 0 in both C1 and C2. If it lies above 0 only in C1, the abstract says it was not
found in the interior. If aiming does not clearly exceed placement within the zone, the paper does not say it adds more.
Block mean: greedy and best searched design against the best of six rules, in C2 and D, with the same reading.
Influence: every zone gain is also given without the five conditions that contribute most, and as a median.

Everything is reported whatever the outcome.
