# Data

All files are plain CSV tables. The column `storm` links them.

| File | One row is | Rows |
|---|---|---|
| `storms.csv` | one storm | 991 |
| `rain.csv` | the rain of one storm | 991 |
| `runs_baseline.csv` | one SWMM run of a baseline storm (283 settings each) | 3,679 |
| `runs_task1.csv` to `runs_task4.csv` | one SWMM run of a future storm (283 settings each) | 62,260 |
| `runs_nonflooding.csv` | one SWMM run of a non-flooding storm (8 settings each) | 6,064 |

## Storm names

| Name | Meaning |
|---|---|
| `B01` to `B13` | Baseline storms |
| `S01_x1.0` to `S55_x1.3` | 55 future storms in time order; `x1.2` means 20% more rain than projected |
| `N001` to `N758` | Candidate storms that were not kept as flooding storms: no more than 1,000 m³ of flooding under the operating rules, and in at most one of eight other settings |

## storms.csv

| Column | Meaning |
|---|---|
| `storm` | Name of the storm |
| `set` | `baseline`, `task1` to `task4`, or `nonflooding` |
| `rain_factor` | 1.0, 1.1, 1.2 or 1.3 (future storms) |
| `climate_model` | Global model / regional model, grid size |
| `start` | Start of the storm in the climate simulation |
| `depth_mm` | Total rain, mm |
| `max_1h_mm` | Largest rain in one hour, mm |
| `rules_..._m3` | SWMM volumes when the gates and pumps follow the operating rules, m³ |

Empty cells: the value does not exist for this storm or was not kept.

## rain.csv

`step_1` to `step_286`: rain intensity in inches per hour, one value every 15 minutes (the unit used in the SWMM model).
Depth in mm = sum of the row × 0.25 h × 25.4.

## runs files

| Column | Meaning |
|---|---|
| `storm` | Name of the storm |
| `split` | `train`, `validation` or `test`, as used in the paper |
| `u1` to `u10` | Setting of each gate or pump during the whole run: 0 = closed or off, 1 = fully open or full speed |
| `overflow_m3` | Total combined sewer overflow = treated + untreated, m³ |
| `treated_m3` | Overflow that passes a storage basin first, m³ |
| `untreated_m3` | Overflow through the bypass gates, m³ |
| `flooding_m3` | Water that leaves the manholes, m³ |
| `to_plant_m3` | Water pumped to the treatment plant, m³ |

Gates and pumps:

| Control | Location |
|---|---|
| `u1`, `u2` | Inlet gates of the Seven Mile (7M) basin |
| `u3` | Gate between the two trunk sewers |
| `u4` | Bypass gate at the 7M basin |
| `u5` | Bypass gate at the Puritan–Fenkell (PF) basin |
| `u6`, `u7` | Inlet gates of the PF basin |
| `u8`, `u9` | Pumps of the PF basin |
| `u10` | Pump of the 7M basin |
