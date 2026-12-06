# Citi Bike station-hour prediction (42.510 Statistical Learning for Data Science, SUTD)

Group project: Anderson Hoang, Joanna Chen, Marcuz Duong. Python only.

This repo builds the station-hour table: 300 busiest NYC Citi Bike stations x 24 hours x 56 days (1 Sep to 26 Oct 2025) = 403,200 rows, with departures, arrivals and net flow (arrivals minus departures).

## Raw data: licence warning

The Citi Bike trip files are licensed. **Never commit, upload or share them** (no shared Drive, no repo). They live in a git-ignored folder on your own laptop. Only the aggregated tables in `data_processed/` are in the repo (team decision, 16 Nov 2026).

## Set up

1. Python 3.10 or newer (built and tested with 3.14).
2. `pip install -r requirements.txt` (polars; tested with 2.1.0).
3. Optional: if your raw files are not in `data_raw/` next to the scripts, create `local_settings.py` next to `get_data.py` with these two lines. Create it in an editor such as Notepad or VS Code. It is git-ignored.

```python
from pathlib import Path
DATA_DIR = Path(r"C:\your\raw\folder")
```

## Run, in this order

```
python get_data.py          # downloads the 3 zips (about 3 GB), unzips, checks columns, cleans station fields
python station_hour.py test # self-test on a tiny made-up file
python station_hour.py      # builds data_processed/station_hour.csv and excluded_stations.csv (a few minutes)
python check_code.py        # code and git-safety checks: expect 5 of 5
python check_outputs.py     # data checks, recounted from the raw trips: expect 17 of 17 (a few minutes)
```

Fingerprint of the table (PowerShell):

```
Get-FileHash data_processed\station_hour.csv -Algorithm SHA256
```

Expected: `fad529850ef096b3ee3d6a7bc414362b9cb5fadfd8cb1b0c145eaa2a12f04114`. A match means your table equals the team's, row for row. If it differs, compare the row count and totals: 403,200 rows, 4,337,394 arrivals, 4,376,848 departures.

The CSVs in `data_processed/` are kept byte-for-byte as built (`.gitattributes` turns off Windows line-ending conversion for them), so the hash above is the same whether you hash the file right after cloning or after rebuilding it.

## Full analysis: raw data to every table and figure in the report

After the table is built (steps above), run these from the repository root, in this order. Each script prints what it saved.

```
python analysis/00_test_metrics.py          # hand-checked tests of the metric functions
python analysis/01_weather_snapshot.py      # weather snapshot (already saved in data_processed/; skip to keep the frozen copy)
python analysis/02_threshold.py             # problem-hour threshold from training weeks -> results/threshold.json
python analysis/03_eda.py                   # Figure 1 and the other EDA figures -> figures/eda*.png
python analysis/03_history.py               # lag history 25-31 Aug (needs the raw trips)
python analysis/04_features.py              # 20 features -> data_processed/features.parquet
python analysis/04_test_features.py         # leakage test and hand check
python analysis/06_weather_join.py          # + 4 weather features -> data_processed/features_weather.parquet
python analysis/07_baselines.py             # baselines on validation week 6 (Table 1)
python analysis/05_lasso.py                 # lasso, tuned on weeks 1-4 -> 5, scored on week 6 (Table 1)
python analysis/05_lasso.py --weather
python analysis/08_random_forest.py         # random forest, same design (Table 1)
python analysis/08_random_forest.py --weather
python analysis/09_final_test.py            # frozen models, test weeks 7-8 scored once (Table 2)
python analysis/10_bootstrap.py             # day-bootstrap intervals and per-group results (Table 2, Figure 2)
python analysis/11_sensitivity.py           # thresholds 10 / 15 / 18, with and without weather
python analysis/12_error_analysis.py        # error analysis (Figure 3)
```

- `analysis/ANALYSIS_PLAN.md` (git tag `plan-frozen`) is the frozen plan that `09` to `12` follow.
- `09_final_test.py` stops if `data_processed/test_scores.csv` already exists, because the test weeks are scored once. To reproduce it in a fresh clone, delete that file first; a correct run recreates it byte for byte.

## Files

| File | What it does |
|---|---|
| `get_data.py` | Download, unzip, column check, station cleaning rules (shared functions) |
| `station_hour.py` | Picks the 300 stations (training weeks only) and builds the table |
| `check_code.py` | Code rules and repo-safety checks |
| `check_outputs.py` | Table checks plus an independent recount from the raw trips |
| `check_stations.py` | Diagnostic: names and IDs that do not match across months |
| `data_processed/station_hour.csv` | The table: 403,200 rows |
| `data_processed/excluded_stations.csv` | 341 stations left out by the 35-day rule, with the reason |
| `analysis/01_weather_snapshot.py` | Downloads the hourly NYC weather once (Open-Meteo, CC BY 4.0), in UTC, converted to New York time |
| `data_processed/weather_hourly.csv` | Weather snapshot: 1,512 hours, 25 Aug to 26 Oct 2025 (temperature, precipitation, wind) |
| `data_processed/weather_provenance.json` | Query, parameters, retrieval time and response metadata of the snapshot |
| `analysis/03_history.py` | Hourly counts for the same 300 stations, 25 to 31 Aug 2025 (needs the raw trips): the lag history |
| `data_processed/station_hour_history.csv` | The lag history: 50,400 rows. Only fills the lags of the first study week |
| `src/features.py` | The lag and calendar features under the H-3 rule (reusable by the models) |
| `analysis/04_features.py` | Builds `data_processed/features.parquet`: 403,200 rows, 20 features, no row dropped |
| `analysis/04_test_features.py` | Leakage test (change one hour, nothing before that hour + 3 may move) and a hand check of three rows |
| `docs/lag_features.md` | Why each feature is allowed under the cut-off rule, in plain words |

## Data facts (verified on a fresh download, 20 Nov 2026)

| File | Size | Trips |
|---|---|---|
| `202508-citibike-tripdata.zip` | 953.9 MB | 5,121,533 |
| `202509-citibike-tripdata.zip` | 984.6 MB | 5,287,447 |
| `202510-citibike-tripdata.zip` | 881.3 MB | 4,731,900 |

Total 15,140,880 trips in 17 CSV files, 13 columns each. Files with a "JC-" prefix (Jersey City) are not used.

## Team rules (agreed 16 Nov 2026)

1. Station IDs: remove a trailing `_` or `_old`.
2. Station names: trim leading and trailing spaces.
3. Blank station IDs are dropped before the 300 busiest are picked.
4. A station is kept only if it is active on all 35 training days (1 Sep to 5 Oct 2025). Renamed, added or removed stations are excluded.
5. Trip volume = trips starting plus trips ending at the station in the training weeks. The 300 busiest are chosen from training weeks only.
6. A trip that crosses midnight is counted as an arrival at its end hour.
7. `data_processed/` CSV files may be in the repo. Raw data never.

Do not change the question, split, metrics or methods without the team.
