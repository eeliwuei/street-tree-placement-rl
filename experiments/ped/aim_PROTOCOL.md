# Does the effect of the aim hold in block interiors and under other settings? Fixed on 25 Dec 2026 before any run

Known beforehand: under the main settings, greedy aimed at the part of the street zone off carriageways cooled that part
by 0.614 K, greedy aimed at the whole street zone by 0.431 K (ratio of means 1.43, 1.35-1.53, 329 held-out conditions).
In the frontage zone the ratio was 1.12 (1.09-1.16, 331 conditions). Both comparisons were post hoc.

**Designs.** (a) Main designs SM, SWM, ZM, ZWM of `plantable2.py`, unchanged, rescored without optimizing again at 30 %
transmissivity, under an isotropic sky, 30 min later, on the day of median radiation (rows found by hour), and over ten
steps from 09:00 to 18:00 with its last three steps. (b) Interior designs: candidate cells at least 50 m inside the block
edge and off carriageways, as in `plantable2.py`. The stored interior designs aimed at a zone (SM, ZM), and new greedy
designs aimed at the zone's interior ground off carriageways. Both counted on that ground.

**Measure.** Mean cooling of the zone ground off carriageways (in (b) its interior part). Difference and ratio of means,
greedy aimed at that part against greedy aimed at the whole zone, 95 % intervals from 10,000 resamples of cities, seed 0.
Conditions as in the main comparison. Zones under 500 counted cells are left out.

**Reading, separately for the two zones.** The effect of the aim is said to hold in the interior, or under a setting, only
if the interval of the difference lies above zero there. All results are reported whatever the outcome.

**Check.** Rescored SM and ZM values of the whole zone must equal the stored values of `plantable.py` and
`plantable_fix_day2.py`.
