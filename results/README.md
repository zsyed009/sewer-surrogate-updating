# Results of the paper

| File | Content |
|---|---|
| `scores.csv` | Scores of every trained surrogate: 10 trainings (`seed` 0–9) per method and target |
| `scores_linear_models.csv` | Scores of the two linear models |
| `next_task_predictions.csv` | SWMM volume and Replay prediction (median of 10 trainings) for every run of Tasks 1–4, predicted before training on the task |

Columns of the score files:

| Column | Meaning |
|---|---|
| `target` | `overflow`, `untreated` or `flooding` |
| `method` | Update method |
| `test` | `next`, `baseline`, `held-out` or `nonflooding` (see the main README) |
| `task` | For `next`: the task that is predicted. Otherwise: the last task used for training (0 = baseline storms only) |
| `R2` | 1 = perfect; 0 = no better than the mean |
| `nRMSE_percent` | Root mean square error divided by the mean SWMM volume, % |
| `within_factor_2` | Share of runs within a factor of 2 of SWMM, or with both volumes below 1,000 m³ |
| `rank_correlation` | Agreement in the order of the settings within a storm (Spearman), median over the storms |
| `hit_rate` | Share of the runs above 1,000 m³ in SWMM that are also predicted above 1,000 m³ |
| `false_alarm_rate` | Share of the runs up to 1,000 m³ in SWMM that are predicted above 1,000 m³ |
