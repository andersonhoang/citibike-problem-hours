# Analysis plan: frozen before the test weeks (Sun 6 Dec 2026)

This file records every choice that is fixed BEFORE any test-week row (13-26 Oct 2025) is scored.
The commit that adds it carries the git tag `plan-frozen`. The test run (`analysis/09_final_test.py`)
comes after this commit. Agreed by Anderson, Joanna and Marcuz (Mission Control thread, 5-6 Dec 2026;
Joanna's agreement given to the team offline and relayed by Anderson).

## Checkpoint
GO. On validation week 6 the random forest with weather ties Baseline 2 on PR-AUC (0.4942 vs 0.4936) and is
slightly better on precision, recall and Brier at k = 20 (`data_processed/validation_scores.csv`). No fallback.

## Data and target
- 300 busiest stations, 1 Sep to 26 Oct 2025, one row per station and calendar hour (`data_processed/station_hour.csv`).
- Split (`src/config.py`): train weeks 1-5 (1 Sep-5 Oct), validation week 6 (6-12 Oct), test weeks 7-8 (13-26 Oct).
- Problem hour: |net flow| >= 15 (95th percentile of |net flow| on training weeks; `results/threshold.json`).

## Cut-off rule and features
- To predict hour H, use only data up to the end of hour H-3.
- 20 features (`data_processed/features.parquet`): f_arr_lag3, f_dep_lag3, f_net_lag3, f_arr_lag4, f_dep_lag4,
  f_net_lag4, f_arr_lag5, f_dep_lag5, f_net_lag5, f_net_lag24, f_net_lag168, f_problem_lag168, f_absnet_lag24,
  f_absnet_lag168, f_absnet_mean7d, f_activity_6h, f_hour, f_dow, f_weekend, f_holiday.
- With weather: the same 20 + f_temp_lag3, f_precip_lag3, f_wind_lag3, f_rain_lag3
  (`data_processed/features_weather.parquet`, weather observed at H-3).
- Models use only the `f_` columns (`feature_columns()` in `src/features.py`).

## Models and frozen settings
| Model | Settings (chosen on weeks 1-4 -> week 5) |
|---|---|
| Baseline 1 | problem flag of the same station-hour 168 h earlier |
| Baseline 2 | share of problem hours by station x hour of day x day type (weekday / weekend-or-holiday); station fallback |
| Lasso, no weather | L1 logistic regression, C = 0.1, standardised numbers, one-hot hour and day of week |
| Lasso, with weather | same, C = 0.03 |
| Random forest, no weather | 200 trees, min_samples_leaf = 20, max_features = sqrt, random_state = 42 |
| Random forest, with weather | same settings |

## Final fit
Every model and both baselines are refitted ONCE on weeks 1-6 (train + validation, 1 Sep-12 Oct) with the
settings above. No tuning, no model selection and no feature changes after this point.

## Metrics
PR-AUC (main), precision and recall at an alert budget of k = 20 station-hours per calendar hour
(`hour_col="hour_start"`), Brier score. Ties are broken by one shuffle with seed 42510. Accuracy is not used.

## After the test run
- Bootstrap confidence intervals and per-week / per-group results (Marcuz). They add intervals around the
  frozen test scores and change no model.
- Error analysis and failure cases (Anderson).
- Sensitivity (Joanna): 3% and 10% thresholds (|net flow| >= 18 and >= 10; `results/threshold.json`),
  and with versus without weather.

## Rules after the freeze
- The test weeks are scored once. Nobody changes models, features, threshold or settings after seeing them.
- If a bug is found, fix it, rerun, and say in the report that the test was rerun and why.
- `09_final_test.py` stops if `data_processed/test_scores.csv` already exists.
