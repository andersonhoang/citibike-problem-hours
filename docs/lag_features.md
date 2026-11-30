# Lag features: why each one is allowed

Notion task: **Lag features (2-hour rule) plus leakage test** (Anderson, reviewer Joanna).

## The rule (confirmed by the team on 22 Nov 2026)

To predict hour H, use only data up to the **end of hour H-3**. The two hours just before H (H-2 and H-1) are never used, because a planner needs about two hours to act on a prediction.

Example: to predict Friday 18:00, the newest hour allowed is Friday 15:00 (it finishes at 16:00).

## The 20 features (columns starting `f_`)

Version 2 (30 Nov 2026) added the four "station history" features at the end of the table; see "Version history" below.

| Feature | What it is | Why it is allowed |
|---|---|---|
| `f_arr_lag3`, `f_dep_lag3`, `f_net_lag3` | Arrivals, departures and net flow 3 hours before H | Hour H-3 is finished at the cut-off: the newest allowed hour. |
| `f_arr_lag4`, `f_dep_lag4`, `f_net_lag4` | The same, 4 hours before H | Older than H-3. |
| `f_arr_lag5`, `f_dep_lag5`, `f_net_lag5` | The same, 5 hours before H | Older than H-3. |
| `f_net_lag24` | Net flow at the same hour yesterday | 24 hours back, far before the cut-off. |
| `f_net_lag168` | Net flow at the same hour last week | 168 hours back. |
| `f_problem_lag168` | Was the same hour last week a problem hour (1) or not (0) | A week back. The threshold (15) comes from the training weeks only. |
| `f_absnet_lag24`, `f_absnet_lag168` | Size of the swing (absolute net flow, direction dropped) at the same hour yesterday and last week | 24 and 168 hours back. A problem hour is a big swing in either direction, so the size matters, not the sign. |
| `f_absnet_mean7d` | Average size of the swing at this same hour over the last 7 days (24, 48, ... 168 hours back) | All at least 24 hours back. It says how swingy this station usually is at this hour. |
| `f_activity_6h` | Trips in plus trips out over the 6 hours H-8 to H-3 | Ends at H-3. It says how busy the station has been lately. |
| `f_hour`, `f_dow`, `f_weekend` | Hour of day, day of week (1 = Monday), weekend flag | The calendar is known in advance. |
| `f_holiday` | 1 on Labor Day (1 Sep) and Columbus Day (13 Oct) | Holidays are known in advance. |

## How the lags are computed

Per station, on the complete hourly grid from 25 Aug to 26 Oct (1,512 hours per station). The grid is checked for gaps and duplicates first, so "k hours back" is exactly k rows back.

The week 25 to 31 Aug (`station_hour_history.csv`, built by `analysis/03_history.py`) is **not** part of the station-hour table. It only fills the lags of the first study week. Without it, every 1 to 7 Sep row would lack "same hour last week", and 50,400 rows (20% of the training rows) would have to be dropped. With it, **0 rows are dropped**.

## What the tests show (`analysis/04_test_features.py`)

- **Leakage test:** one station-hour is set to 999,999 arrivals, 500,000 departures and the matching net flow (all three, because the features use all three), and every feature is rebuilt. Nothing for any hour before that hour + 3 changes, in 4 cases (a training hour, an early hour, a history hour, the last hour of the data). The first change appears exactly at H0 + 3, so the test can see a change.
- **Hand check:** three rows (a normal hour, Labor Day 05:00 whose 7-day lag comes from the history file, Columbus Day 09:00) are recomputed in plain Python from the two CSV files. All 20 features match each time.

## Rule for the models: inputs are the `f_` columns only

`features.parquet` also holds `net_flow` and `problem_hour` for the SAME hour as the row. They are the answer, not inputs. A model that reads them would be told the outcome it is asked to predict. Select the inputs with `feature_columns(df)` from `src/features.py` (every column starting `f_`) and nothing else. The other columns are `station_id`, `hour_start` (the calendar hour; pass it as `hour_col` to the budget metrics), and `split` (fit on `train`, validate on `validation`, never load `test` before the plan freeze).

## Version history (for the report: we changed the features after seeing validation results)

| Version | Features | Week 6 PR-AUC, lasso | Week 6 PR-AUC, random forest |
|---|---|---|---|
| 1 (29 Nov, PRs #14, #15, #16) | 16 lag and calendar features | 0.351 | 0.444 |
| 2 (30 Nov, this change) | + 4 station-history features (20) | 0.470 | 0.484 |

Baseline 2 (historical rate by station, hour and day type) scores 0.494. With version 1 both models were clearly below it, because the 16 features say nothing about which station a row is. The four new features give the models the station's usual swing and recent busyness. Version 2 was run once on the models; nothing else was tuned against week 6. The version 1 numbers stay in the merged pull requests #15 and #16. This is a choice made after seeing validation results, so the report must say so.

## Problem-hour share by split (threshold 15)

Training 5.15%, validation 3.91%, test 4.29%. The threshold comes from the training weeks only.
