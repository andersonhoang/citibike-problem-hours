"""
analysis/04_features.py
Task: "Lag features (2-hour rule) plus leakage test" (Anderson).

Builds data_processed/features.parquet: one row per station-hour of the study period (1 Sep to 26 Oct 2025),
with the 20 lag, station-history and calendar features (columns starting "f_"), the outcome problem_hour, net_flow and the split.
The leakage test and the hand check are in analysis/04_test_features.py; run it after this script.
Run from the repository root:  python analysis/04_features.py   (after 03_history.py)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import polars as pl
from src.config import DATA
from src.features import build_features, feature_columns, load_grid, read_threshold, study_rows

TABLE = DATA / "station_hour.csv"
HISTORY_CSV = DATA / "station_hour_history.csv"
THRESHOLD_JSON = ROOT / "results" / "threshold.json"
FEATURES = DATA / "features.parquet"


def main():
    threshold = read_threshold(THRESHOLD_JSON)
    grid = load_grid(TABLE, HISTORY_CSV)
    print(f"Grid: {grid.height:,} rows ({grid['station_id'].n_unique()} stations x {grid.height // grid['station_id'].n_unique():,} hours), "
          f"problem-hour threshold {threshold}.")

    built = build_features(grid, threshold)
    f_cols = feature_columns(built)
    study = study_rows(built)
    before = study.height
    kept = study.drop_nulls(subset=f_cols)
    dropped = before - kept.height
    print(f"Study rows before dropping missing lags: {before:,}. Dropped for a missing lag: {dropped:,}. Kept: {kept.height:,}.")

    out = kept.select(["station_id", "hour_start", "split", "problem_hour", "net_flow"] + f_cols)
    out.write_parquet(FEATURES)
    print(f"Features ({len(f_cols)}): {', '.join(f_cols)}")
    by_split = out.group_by("split").agg(
        pl.len().alias("rows"), pl.col("problem_hour").mean().alias("problem_share")
    ).sort("split")
    for r in by_split.to_dicts():
        print(f"  {r['split']:<11} rows {r['rows']:>8,}   problem-hour share {r['problem_share']:.2%}")
    print(f"Saved: {FEATURES.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
