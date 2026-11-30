"""
analysis/04_test_features.py
Task: "Lag features (2-hour rule) plus leakage test" (Anderson). Two tests.

1. LEAKAGE TEST: copy the grid, set the net flow of ONE station-hour H0 to a huge value, rebuild every feature, and
   check that no feature of any target hour before H0 + 3 hours changed (for any station). It also checks that the
   first change appears exactly at H0 + 3, so the test would notice if it were blind.
2. HAND CHECK: three rows are recomputed in plain Python from the two CSV files (no polars shifts, no shared code
   with src/features.py) and compared with data_processed/features.parquet.

Run from the repository root:  python analysis/04_test_features.py   (after 04_features.py)
"""
import csv
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import polars as pl
from src.config import DATA, HOLIDAYS, TEST
from src.features import MIN_LAG, build_features, feature_columns, load_grid, read_threshold

TABLE = DATA / "station_hour.csv"
HISTORY_CSV = DATA / "station_hour_history.csv"
THRESHOLD_JSON = ROOT / "results" / "threshold.json"
FEATURES = DATA / "features.parquet"


def leakage_test(grid: pl.DataFrame, threshold: float) -> None:
    base = build_features(grid, threshold)
    f_cols = feature_columns(base)
    keys = ["station_id", "hour_start"]
    stations = sorted(grid["station_id"].unique().to_list())
    last_hour = datetime.combine(TEST[1], datetime.min.time()) + timedelta(hours=23)
    cases = [
        (stations[0], datetime(2025, 10, 1, 12)),      # a training hour in the middle of the study period
        (stations[150], datetime(2025, 9, 1, 2)),      # early in the study period
        (stations[299], datetime(2025, 8, 27, 10)),    # a history hour (before the study period)
        (stations[10], last_hour),                     # the very last hour of the data
    ]
    for station, h0 in cases:
        # Change arrivals, departures AND net flow of that one hour (the features use all three), consistently.
        hit = (pl.col("station_id") == station) & (pl.col("hour_start") == h0)
        changed = grid.with_columns(
            pl.when(hit).then(pl.lit(999_999, dtype=pl.Int64)).otherwise(pl.col("arrivals")).alias("arrivals"),
            pl.when(hit).then(pl.lit(500_000, dtype=pl.Int64)).otherwise(pl.col("departures")).alias("departures"),
        ).with_columns((pl.col("arrivals") - pl.col("departures")).alias("net_flow_new")).with_columns(
            pl.when(hit).then(pl.col("net_flow_new")).otherwise(pl.col("net_flow")).alias("net_flow")
        ).drop("net_flow_new")
        assert changed.filter(pl.col("arrivals") == 999_999).height == 1, "the test change was not applied"
        assert changed.filter(pl.col("net_flow") == 499_999).height == 1, "net flow was not changed with it"
        rebuilt = build_features(changed, threshold)
        joined = base.select(keys + f_cols).join(rebuilt.select(keys + f_cols), on=keys, suffix="_new")
        different = joined.filter(pl.any_horizontal([pl.col(c).ne_missing(pl.col(c + "_new")) for c in f_cols]))
        earliest_allowed = h0 + timedelta(hours=MIN_LAG)
        too_early = different.filter(pl.col("hour_start") < earliest_allowed)
        assert too_early.height == 0, f"LEAK: {too_early.height} rows before {earliest_allowed} changed (station {station}, H0 {h0})"
        if earliest_allowed <= last_hour:
            first_change = different.filter(pl.col("station_id") == station)["hour_start"].min()
            assert first_change == earliest_allowed, f"expected the first change at {earliest_allowed}, got {first_change}"
        print(f"  ok: station {station}, H0 {h0}: {different.height} rows changed, none before {earliest_allowed}")
    print(f"Leakage test passed: {len(cases)} cases.")


def hand_check(threshold: float) -> None:
    values = {}   # (station, hour_start) -> (departures, arrivals, net_flow)
    for path in (HISTORY_CSV, TABLE):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                when = datetime.strptime(r["date"], "%Y-%m-%d") + timedelta(hours=int(r["hour"]))
                values[(r["station_id"], when)] = (int(r["departures"]), int(r["arrivals"]), int(r["net_flow"]))
    features = pl.read_parquet(FEATURES)
    station = "6140.05"
    rows = [datetime(2025, 10, 1, 18),     # a normal hour
            datetime(2025, 9, 1, 5),       # first study week: the 7-day lag comes from the history file; also Labor Day
            datetime(2025, 10, 13, 9)]     # Columbus Day
    holiday_days = {d.isoformat() for d in HOLIDAYS}
    ok = True
    for H in rows:
        got = features.filter((pl.col("station_id") == station) & (pl.col("hour_start") == H)).to_dicts()[0]
        want = {}
        for k in (3, 4, 5):
            d, a, n = values[(station, H - timedelta(hours=k))]
            want[f"f_arr_lag{k}"], want[f"f_dep_lag{k}"], want[f"f_net_lag{k}"] = a, d, n
        want["f_net_lag24"] = values[(station, H - timedelta(hours=24))][2]
        want["f_net_lag168"] = values[(station, H - timedelta(hours=168))][2]
        want["f_problem_lag168"] = 1 if abs(values[(station, H - timedelta(hours=168))][2]) >= threshold else 0
        absnet = lambda hours_back: abs(values[(station, H - timedelta(hours=hours_back))][2])
        want["f_absnet_lag24"] = absnet(24)
        want["f_absnet_lag168"] = absnet(168)
        want["f_absnet_mean7d"] = sum(absnet(24 * d) for d in range(1, 8)) / 7                       # same hour, last 7 days
        want["f_activity_6h"] = sum(values[(station, H - timedelta(hours=k))][0] + values[(station, H - timedelta(hours=k))][1]
                                    for k in range(3, 9))                                            # trips in and out, H-3 ... H-8
        want["f_hour"] = H.hour
        want["f_dow"] = H.isoweekday()
        want["f_weekend"] = 1 if H.isoweekday() >= 6 else 0
        want["f_holiday"] = 1 if H.date().isoformat() in holiday_days else 0
        wrong = [name for name, value in want.items() if abs(got[name] - value) > 1e-9]
        print(f"  row {station} {H}: {len(want) - len(wrong)} of {len(want)} features match" + (f"  MISMATCH: {wrong}" if wrong else ""))
        ok = ok and not wrong
    assert ok, "hand check failed"
    print(f"Hand check passed: 3 rows, all {len(want)} features match a plain-Python recomputation.")


def main():
    threshold = read_threshold(THRESHOLD_JSON)
    print("LEAKAGE TEST")
    leakage_test(load_grid(TABLE, HISTORY_CSV), threshold)
    print("HAND CHECK")
    hand_check(threshold)
    print("All feature tests passed.")


if __name__ == "__main__":
    main()
