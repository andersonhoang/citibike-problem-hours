"""
analysis/03_history.py
Task: "Lag features (2-hour rule) plus leakage test" (Anderson), step 3: the lag history.

Hourly departures and arrivals for the SAME 300 stations from 25 to 31 Aug 2025 (HISTORY in src/config.py).
These rows are not part of the station-hour table, which starts on 1 Sep. They only fill the lags of the first
study week (for example "same hour last week"), so no early row loses a lag. Same columns and rules as station_hour.py.
Output: data_processed/station_hour_history.csv (300 stations x 24 hours x 7 days = 50,400 rows).
Run from the repository root (needs the raw trips, see README):  python analysis/03_history.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import polars as pl
from get_data import clean, has_real_id, list_trip_csvs, scan_csv
from src.config import DATA, HISTORY

TABLE = DATA / "station_hour.csv"
OUT = DATA / "station_hour_history.csv"
HISTORY_DAYS = (HISTORY[1] - HISTORY[0]).days + 1
EXPECTED_ROWS = 300 * 24 * HISTORY_DAYS


def main():
    # The 300 stations come from the saved table, so history and table use exactly the same stations.
    stations = (
        pl.read_csv(TABLE, infer_schema_length=0)
        .select("station_id", "station_name")
        .unique(subset=["station_id"])
        .sort("station_id")
    )
    ids = stations.get_column("station_id").to_list()
    assert len(ids) == 300, f"expected 300 stations, got {len(ids)}"

    trips = clean(pl.concat([scan_csv(p) for p in list_trip_csvs()])).select(
        "started_at", "ended_at", "start_station_id", "end_station_id"
    )

    # Departures by start hour, arrivals by end hour (a trip that ends in this week counts even if it started earlier).
    departures = (
        trips.filter(has_real_id("start_station_id") & pl.col("start_station_id").is_in(ids))
        .select(
            pl.col("start_station_id").alias("station_id"),
            pl.col("started_at").dt.truncate("1h").cast(pl.Datetime("us")).alias("hour_start"),
        )
        .filter(pl.col("hour_start").dt.date().is_between(*HISTORY))
        .group_by("station_id", "hour_start")
        .agg(pl.len().alias("departures"))
    )
    arrivals = (
        trips.filter(has_real_id("end_station_id") & pl.col("end_station_id").is_in(ids))
        .select(
            pl.col("end_station_id").alias("station_id"),
            pl.col("ended_at").dt.truncate("1h").cast(pl.Datetime("us")).alias("hour_start"),
        )
        .filter(pl.col("hour_start").dt.date().is_between(*HISTORY))
        .group_by("station_id", "hour_start")
        .agg(pl.len().alias("arrivals"))
    )
    flows = departures.join(arrivals, on=["station_id", "hour_start"], how="full", coalesce=True).with_columns(
        pl.col("departures", "arrivals").fill_null(0)
    )

    first = datetime.combine(HISTORY[0], datetime.min.time())
    last = datetime.combine(HISTORY[1], datetime.min.time()) + timedelta(hours=23)
    hours = (
        pl.datetime_range(first, last, interval="1h", eager=True)
        .cast(pl.Datetime("us"))
        .alias("hour_start")
        .to_frame()
        .lazy()
    )
    table = (
        stations.lazy()
        .join(hours, how="cross")
        .join(flows, on=["station_id", "hour_start"], how="left")
        .with_columns(pl.col("departures", "arrivals").fill_null(0).cast(pl.Int64))
        .with_columns(
            (pl.col("arrivals") - pl.col("departures")).alias("net_flow"),   # both are Int64, so no wrap-around
            pl.col("hour_start").dt.date().alias("date"),
            pl.col("hour_start").dt.hour().alias("hour"),
        )
        .select("station_id", "station_name", "date", "hour", "departures", "arrivals", "net_flow")
        .sort("station_id", "date", "hour")
        .collect()
    )

    # Checks.
    assert table.height == EXPECTED_ROWS, f"expected {EXPECTED_ROWS:,} rows, got {table.height:,}"
    assert table.get_column("station_id").n_unique() == 300
    assert table.filter(pl.col("net_flow") != pl.col("arrivals") - pl.col("departures")).height == 0
    assert table.filter((pl.col("departures") < 0) | (pl.col("arrivals") < 0)).height == 0
    # Independent recount straight from the trips: totals must equal the table's totals.
    direct = trips.select(
        (pl.col("start_station_id").is_in(ids) & pl.col("started_at").dt.date().is_between(*HISTORY))
        .sum().alias("departures"),
        (pl.col("end_station_id").is_in(ids) & pl.col("ended_at").dt.date().is_between(*HISTORY))
        .sum().alias("arrivals"),
    ).collect().to_dicts()[0]
    table_dep = table.get_column("departures").sum()
    table_arr = table.get_column("arrivals").sum()
    assert table_dep == direct["departures"], f"departures {table_dep:,} != trips {direct['departures']:,}"
    assert table_arr == direct["arrivals"], f"arrivals {table_arr:,} != trips {direct['arrivals']:,}"

    table.write_csv(OUT)
    print(f"History checks passed: {table.height:,} rows, {table_dep:,} departures, {table_arr:,} arrivals.")
    print(f"Saved: {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
