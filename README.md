# Citi Bike Problem Hours Prediction (42.510 Statistical Learning for Data Science, SUTD)

## What this is

For Citi Bike operations planners, can trip history, calendar, and weather information available up to the end of hour `H-3` (two hours ahead of target hour `H`) predict which station-hours at the 300 busiest NYC stations will be problem hours (`|net flow| >= 15` bikes, 1 Sep to 26 Oct 2025)? Prediction and association only — no causal claims.

- **Team:** Anderson Hoang, Joanna Chen, Marcuz Duong.
- **Software:** Python (`3.14.4`), as allowed by the course brief. Every table and figure regenerates from scripts with fixed random seeds.

## Data and licences

- **Citi Bike System Data (NYC, Aug–Oct 2025):** [https://citibikenyc.com/system-data](https://citibikenyc.com/system-data) (accessed 20 Nov 2026; 15,140,880 trips across 17 NYC CSVs; files with a `JC-` prefix are excluded). Under the Citi Bike Data Sharing Policy, **raw trip files are never committed, uploaded, or redistributed** (no repo, no shared Drive). They stay in the git-ignored `data_raw/` folder on each laptop and are retrieved by `get_data.py`. Only aggregated station-hour tables in `data_processed/` are kept in the repository (team decision, 16 Nov 2026). Trip records contain no rider names or personal IDs.
- **Open-Meteo Historical Weather API (NYC, 25 Aug–26 Oct 2025):** [https://open-meteo.com](https://open-meteo.com) (**CC BY 4.0**, [https://open-meteo.com/en/licence](https://open-meteo.com/en/licence); retrieved once on 22 Nov 2026 in UTC and converted to `America/New_York` local time). Saved snapshot: `data_processed/weather_hourly.csv` and `data_processed/weather_provenance.json`.

## Set up

1. Install **Python 3.14.4** (tested on 3.14.4; 3.10+ compatible) and create a fresh virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Verify the pinned 11-package environment (`polars==2.1.0`, `pandas==3.1.1`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `pyarrow==26.0.1`, `requests==2.34.2`, `ipykernel==7.4.0`, `nbconvert==7.17.2`):
   ```powershell
   python analysis/00_check_env.py   # expect 11/11 packages OK
   ```
3. Optional: if your raw Citi Bike files live outside `data_raw/` next to the scripts, create a git-ignored `local_settings.py` next to `get_data.py`:
   ```python
   from pathlib import Path
   DATA_DIR = Path(r"C:\your\raw\folder")
   ```

## How to reproduce (run in this order)

### Part 1: Raw trips to verified station-hour table

```powershell
python get_data.py          # downloads the 3 NYC zips (~2.8 GB), unzips, checks columns, cleans station fields
python station_hour.py test # self-test on a tiny synthetic file
python station_hour.py      # builds data_processed/station_hour.csv and excluded_stations.csv (~1 min)
python check_code.py        # code and git-safety checks: expect 5 of 5
python check_outputs.py     # data checks recounted from the raw trips: expect 17 of 17
```

Fingerprint of `data_processed/station_hour.csv` (PowerShell):

```powershell
Get-FileHash data_processed\station_hour.csv -Algorithm SHA256
```

Expected: `fad529850ef096b3ee3d6a7bc414362b9cb5fadfd8cb1b0c145eaa2a12f04114`. A match confirms your table equals the team's row for row (403,200 rows; 4,337,394 arrivals; 4,376,848 departures). `.gitattributes` keeps `data_processed/*.csv` byte-for-byte consistent across operating systems.

### Part 2: Full analysis — raw data to every table and figure in the report

Run from the repository root, in this order. Each script prints its checks and saved paths.

```powershell
python analysis/00_test_metrics.py          # hand-checked tests of PR-AUC, Brier, P@k, R@k, and calendar-hour guard
python -m src.splits                        # self-test and writes data_processed/split_dates.csv (56 days, 2 holidays)
# python analysis/01_weather_snapshot.py    # already frozen in data_processed/weather_hourly.csv; skip to keep snapshot
python analysis/02_threshold.py             # 5% / 3% / 10% thresholds from training weeks -> results/threshold.json
python analysis/03_eda.py                   # Figure 1 + 3 EDA figures -> figures/eda*.png, results/eda_summary.json
python analysis/03_history.py               # lag history 25-31 Aug (needs raw trips) -> data_processed/station_hour_history.csv
python analysis/04_features.py              # 20 lag+station-history+calendar features -> data_processed/features.parquet
python analysis/04_test_features.py         # H-3 leakage test (4 cases) + 3-row x 20-feature plain-Python hand check
python analysis/06_weather_join.py          # joins H-3 weather (+4 features) -> data_processed/features_weather.parquet
python analysis/07_baselines.py             # Baselines 1 & 2 on validation week 6 (Table 1) -> data_processed/validation_scores.csv
python analysis/05_lasso.py                 # Lasso (no weather, 20 features), tuned W1-4 -> W5, scored W6 (Table 1)
python analysis/05_lasso.py --weather       # Lasso (with weather, 24 features), same design (Table 1)
python analysis/08_random_forest.py         # Random forest (no weather, 20 features), tuned W1-4 -> W5, scored W6 (Table 1)
python analysis/08_random_forest.py --weather # Random forest (with weather, 24 features), same design (Table 1)
python analysis/09_final_test.py            # frozen plan (git tag plan-frozen): refit W1-6, score test W7-8 once (Table 2)
python analysis/10_bootstrap.py             # 1,000 whole-day bootstrap resamples + per-group scores (Table 2, Figure 2)
python analysis/11_sensitivity.py           # thresholds 10 / 15 / 18, without and with weather
python analysis/12_error_analysis.py        # error breakdown and failure cases at k = 20 (Figure 3)
```

- `analysis/ANALYSIS_PLAN.md` (committed at git tag `plan-frozen`, commit `20f916a`) locks every choice that `09` through `12` follow.
- `analysis/09_final_test.py` refuses to run if `data_processed/test_scores.csv` already exists (enforcing single test-set evaluation). To reproduce it in a clean clone, remove `data_processed/test_scores.csv` and `data_processed/test_predictions.parquet` first; a clean run recreates `test_scores.csv` byte for byte.

## Folder guide

| Folder | Contents |
|---|---|
| `src/` | Shared modules: study dates & holidays (`config.py`), split table (`splits.py`), evaluation metrics (`metrics.py`), H-3 feature builder (`features.py`) |
| `analysis/` | Numbered analysis scripts (`00`–`12`) and the frozen plan (`ANALYSIS_PLAN.md`) |
| `data_raw/` | Git-ignored local folder for raw Citi Bike zips and trip CSVs (never committed) |
| `data_processed/` | Aggregated station-hour tables, Parquet feature tables, validation/test score CSVs, bootstrap/sensitivity/error tables, weather snapshot |
| `docs/` | Feature cut-off justification (`lag_features.md`) and second-laptop rebuild verification (`rebuild_check_joanna.md`) |
| `figures/` | All 7 PNG figures generated from code (4 EDA figures, bootstrap CI chart, 2 error-analysis charts) plus `EDA_NOTES.md` |
| `results/` | JSON summaries (threshold, EDA, Lasso/RF validation summaries, error analysis summary) and validation prediction Parquets |
| `report/` | Report deliverables folder (final report drafted collaboratively in Google Docs) |
| `slides/` | Presentation materials folder |

## Expected outputs and verified clean-clone run time

Verified end-to-end on a **fresh clone** of `main` (`9dce079`) on Windows with a newly created **Python 3.14.4** virtual environment installed from `requirements.txt` (6 Dec 2026, Marcuz; raw trips pointed via git-ignored `local_settings.py`, frozen weather snapshot kept):

- **Fresh `.venv` + `pip install -r requirements.txt`:** 4.0 min (`241.4s`).
- **Full raw-to-final pipeline** (`check_code.py`, `00`–`12`, `station_hour.py`, `check_outputs.py`, excluding the ~2.8 GB Citi Bike zip download): **19.5 min** (`1,171.8s`; **23.6 min** combined with fresh install).
  - Key timings: `station_hour.py` 65s · `check_outputs.py` 8s · `05_lasso.py` (no/with weather) 144s / 185s · `08_random_forest.py` (no/with weather) 104s / 98s · `09_final_test.py` 101s · `10_bootstrap.py` 97s · `11_sensitivity.py` 268s · `12_error_analysis.py` 6s.
- **Verification checks:**
  - `check_code.py`: 5/5 PASS · `00_check_env.py`: 11/11 OK · `check_outputs.py`: 17/17 PASS · `04_test_features.py`: 4/4 leakage + 3x20 hand check PASS · `09_final_test.py` overwrite guard: PASS (exited 1).
  - `data_processed/station_hour.csv` SHA-256 matched `fad529850ef096b3ee3d6a7bc414362b9cb5fadfd8cb1b0c145eaa2a12f04114`.
  - All **10 CSV tables** (`station_hour`, `excluded_stations`, `split_dates`, `station_hour_history`, `validation_scores` ignoring `run_date`, `test_scores`, `test_bootstrap_ci`, `test_by_group`, `sensitivity_thresholds`, `error_analysis_tables`), **2 feature Parquets**, and **3 JSON summaries** reproduced identically (9 of 10 CSVs byte-identical; `test_predictions.parquet` max float diff `0.0` for baselines/Lasso and `<= 4.4e-16` for multi-core random forests).
  - All **7 PNG figures** regenerated with identical byte sizes (`figures/eda1`–`eda4`, `figures/test_bootstrap_ci.png`, `figures/error_recall_by_hour.png`, `figures/error_recall_by_group.png`).

## Files

| File | What it does |
|---|---|
| `get_data.py` | Downloads, unzips, checks columns, and cleans NYC Citi Bike station fields (shared functions) |
| `station_hour.py` | Selects the 300 busiest stations (training weeks only) and builds `data_processed/station_hour.csv` |
| `check_code.py` | Code rules and repo-safety checks (5/5) |
| `check_outputs.py` | Table checks plus independent recount from the 15,140,880 raw trips (17/17) |
| `check_stations.py` | Diagnostic for station names and IDs that change across months |
| `src/config.py`, `src/splits.py` | Single source of truth for study dates, splits, and holidays (`data_processed/split_dates.csv`) |
| `src/metrics.py` | PR-AUC, Brier score, precision/recall at alert budget (`hour_col="hour_start"` guard) |
| `src/features.py` | Reusable H-3 lag, station-history, and calendar feature builder (`feature_columns()`) |
| `analysis/00_check_env.py`, `00_test_metrics.py` | Verifies Python 3.14.4 + 11 pinned packages and hand-computed metric tests |
| `analysis/01_weather_snapshot.py` | Downloads NYC hourly weather once (Open-Meteo, CC BY 4.0) in UTC -> New York time |
| `analysis/02_threshold.py` | Computes 5%, 3%, and 10% problem-hour thresholds on training weeks (`results/threshold.json`) |
| `analysis/03_eda.py` | Generates 4 training-week EDA figures (`figures/eda*.png`) and `results/eda_summary.json` |
| `analysis/03_history.py` | Builds 25–31 Aug lag history (`data_processed/station_hour_history.csv`, 50,400 rows) |
| `analysis/04_features.py`, `04_test_features.py` | Builds `data_processed/features.parquet` (20 features, 0 rows dropped) + H-3 leakage/hand tests |
| `analysis/05_lasso.py` | Time-ordered L1 logistic regression (weeks 1–4 -> 5 tuning; week 6 scoring; `--weather` flag) |
| `analysis/06_weather_join.py` | Joins H-3 weather (+4 features) into `data_processed/features_weather.parquet` + leakage test |
| `analysis/07_baselines.py` | Scores Baseline 1 (same hour last week) and Baseline 2 (historical rate) on week 6 |
| `analysis/08_random_forest.py` | Random forest (200 trees, `min_samples_leaf` chosen on W1–4 -> W5; week 6 scoring; `--weather` flag) |
| `analysis/ANALYSIS_PLAN.md` | Frozen analysis plan committed before test scoring (git tag `plan-frozen`) |
| `analysis/09_final_test.py` | Refits all 6 frozen models on weeks 1–6 and scores test weeks 7–8 once (`data_processed/test_scores.csv`) |
| `analysis/10_bootstrap.py` | 1,000 whole-day bootstrap 95% CIs + per-week/per-group scores (`figures/test_bootstrap_ci.png`) |
| `analysis/11_sensitivity.py` | Sensitivity at 10% / 5% / 3% thresholds (`|net flow| >= 10, 15, 18`), without and with weather |
| `analysis/12_error_analysis.py` | Error breakdown and failure cases at `k = 20` (`figures/error_recall_by_*.png`) |
| `docs/lag_features.md` | Plain-English justification for every feature under the H-3 rule and v1 -> v2 history |
| `AI_USE.md` | Full course AI disclosure log with independent checks by team members |

## Data facts (verified on a fresh download, 20 Nov 2026)

| File | Size | Trips |
|---|---|---|
| `202508-citibike-tripdata.zip` | 953.9 MB | 5,121,533 |
| `202509-citibike-tripdata.zip` | 984.6 MB | 5,287,447 |
| `202510-citibike-tripdata.zip` | 881.3 MB | 4,731,900 |

Total 15,140,880 trips in 17 CSV files, 13 columns each. Files with a `JC-` prefix (Jersey City) are not used.

## AI use

See [`AI_USE.md`](AI_USE.md) for the full disclosure log of AI tools used (Claude, Claude Code, Antigravity), prompts, and independent verification checks performed by the team.

## Team rules (agreed 16 Nov 2026)

1. Station IDs: remove a trailing `_` or `_old`.
2. Station names: trim leading and trailing spaces.
3. Blank station IDs are dropped before the 300 busiest are picked.
4. A station is kept only if it is active on all 35 training days (1 Sep to 5 Oct 2025). Renamed, added or removed stations are excluded.
5. Trip volume = trips starting plus trips ending at the station in the training weeks. The 300 busiest are chosen from training weeks only.
6. A trip that crosses midnight is counted as an arrival at its end hour.
7. `data_processed/` aggregated files may be in the repo. Raw data never.

Do not change the question, split, metrics or methods without the team.
