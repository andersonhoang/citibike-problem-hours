"""
src/features.py
Task: "Lag features (2-hour rule) plus leakage test" (Anderson).

Cut-off rule (confirmed by the team on 22 Nov 2026, Decision log "Cut-off rule for features (H-3)"):
to predict hour H, use only data up to the END of hour H-3. So the most recent hour a feature may look at
is H-3; the two hours just before H (H-2 and H-1) are never used.

Every feature column starts with "f_". Lags are computed within each station on the COMPLETE hourly grid
(25 Aug to 26 Oct, 63 days x 24 hours), so a lag of k hours is exactly k rows back, never "k rows of whatever
rows happen to exist". The week 25 to 31 Aug (the lag history) only fills the lags of the first study week.
"""
import functools
import json
import operator
from datetime import datetime

import polars as pl

from src.config import (HISTORY, HOLIDAYS, TEST, TRAIN, VALID)

MIN_LAG = 3                                              # H-3: the newest hour a feature may use
RECENT_LAGS = (MIN_LAG, MIN_LAG + 1, MIN_LAG + 2)        # 3, 4 and 5 hours back
DAY_LAG, WEEK_LAG = 24, 168                              # same hour yesterday, same hour last week
AVG_DAYS = 7                                             # the station's usual swing: average over the last 7 days
ACTIVITY_HOURS = 6                                       # how busy the station was in the 6 hours before the cut-off
GRID_DAYS = (TEST[1] - HISTORY[0]).days + 1              # 63 days: 25 Aug to 26 Oct
HOURS_PER_STATION = GRID_DAYS * 24                       # 1,512


def load_station_hour(path) -> pl.DataFrame:
    """Read a station-hour CSV with proper types and add hour_start (the start of each calendar hour)."""
    return (
        pl.read_csv(path, infer_schema_length=0)
        .with_columns(
            pl.col("date").str.to_date(),
            pl.col("hour", "departures", "arrivals", "net_flow").cast(pl.Int64),
        )
        .with_columns(
            (pl.col("date").cast(pl.Datetime("us")) + pl.duration(hours=pl.col("hour"))).alias("hour_start")
        )
    )


def load_grid(table_path, history_path) -> pl.DataFrame:
    """History + table as one complete hourly grid per station. Stops if any station has a gap or a duplicate hour."""
    grid = pl.concat([load_station_hour(history_path), load_station_hour(table_path)]).sort("station_id", "hour_start")
    per_station = grid.group_by("station_id").agg(
        pl.len().alias("rows"),
        pl.col("hour_start").n_unique().alias("distinct"),
        (pl.col("hour_start").max() - pl.col("hour_start").min()).dt.total_hours().alias("span_hours"),
    )
    assert (per_station["rows"] == HOURS_PER_STATION).all(), f"a station does not have {HOURS_PER_STATION:,} hourly rows"
    assert (per_station["distinct"] == HOURS_PER_STATION).all(), "duplicate hours for a station"
    assert (per_station["span_hours"] == HOURS_PER_STATION - 1).all(), "gap in the hourly grid"
    return grid


def read_threshold(path) -> float:
    """The 5% problem-hour threshold fixed from the training weeks (results/threshold.json)."""
    return float(json.loads(open(path, encoding="utf-8").read())["q0.95"]["threshold"])


def split_column() -> pl.Expr:
    """'train', 'validation' or 'test' by calendar date; 'history' for the week before the study period."""
    d = pl.col("date")
    return (
        pl.when(d.is_between(*TRAIN)).then(pl.lit("train"))
        .when(d.is_between(*VALID)).then(pl.lit("validation"))
        .when(d.is_between(*TEST)).then(pl.lit("test"))
        .otherwise(pl.lit("history"))
        .alias("split")
    )


def build_features(grid: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Add the f_ columns to every row of the grid. problem_hour is recomputed from net_flow and the threshold."""
    g = grid.sort("station_id", "hour_start").with_columns(
        (pl.col("net_flow").abs() >= threshold).cast(pl.Int64).alias("problem_hour")
    )
    lagged = []
    for k in RECENT_LAGS:                      # arrivals, departures and net flow at 3, 4 and 5 hours back
        for column, short in (("arrivals", "arr"), ("departures", "dep"), ("net_flow", "net")):
            lagged.append(pl.col(column).shift(k).over("station_id").alias(f"f_{short}_lag{k}"))
    lagged += [
        pl.col("net_flow").shift(DAY_LAG).over("station_id").alias(f"f_net_lag{DAY_LAG}"),
        pl.col("net_flow").shift(WEEK_LAG).over("station_id").alias(f"f_net_lag{WEEK_LAG}"),
        pl.col("problem_hour").shift(WEEK_LAG).over("station_id").alias(f"f_problem_lag{WEEK_LAG}"),
    ]
    # Station-history features (added 30 Nov 2026): what this station usually does at this hour. A problem hour is a
    # big swing in EITHER direction, so these use the size of the swing (absolute net flow), not its sign.
    # Every one looks back at least MIN_LAG hours, and most a day or more, so the H-3 rule holds.
    absnet = pl.col("net_flow").abs()
    same_hour_last_week = [absnet.shift(24 * d).over("station_id") for d in range(1, AVG_DAYS + 1)]   # 24, 48, ... 168 h back
    lagged += [
        absnet.shift(DAY_LAG).over("station_id").alias(f"f_absnet_lag{DAY_LAG}"),
        absnet.shift(WEEK_LAG).over("station_id").alias(f"f_absnet_lag{WEEK_LAG}"),
        (functools.reduce(operator.add, same_hour_last_week) / AVG_DAYS).alias(f"f_absnet_mean{AVG_DAYS}d"),
        # Trips in and out over the ACTIVITY_HOURS hours H-3 ... H-8: how busy the station has been lately.
        (pl.col("arrivals") + pl.col("departures")).shift(MIN_LAG).rolling_sum(ACTIVITY_HOURS)
        .over("station_id").alias(f"f_activity_{ACTIVITY_HOURS}h"),
    ]
    return g.with_columns(lagged).with_columns(
        # The calendar is known in advance, so these are safe at any cut-off.
        pl.col("hour_start").dt.hour().cast(pl.Int64).alias("f_hour"),
        pl.col("hour_start").dt.weekday().cast(pl.Int64).alias("f_dow"),                  # 1 = Monday ... 7 = Sunday
        (pl.col("hour_start").dt.weekday() >= 6).cast(pl.Int64).alias("f_weekend"),
        pl.col("date").is_in(list(HOLIDAYS)).cast(pl.Int64).alias("f_holiday"),
    )


def feature_columns(df: pl.DataFrame) -> list:
    return [c for c in df.columns if c.startswith("f_")]


def study_rows(built: pl.DataFrame) -> pl.DataFrame:
    """Keep the study period only (1 Sep to 26 Oct) and add the split column. History rows were only for the lags."""
    first = datetime.combine(TRAIN[0], datetime.min.time())
    return built.filter(pl.col("hour_start") >= first).with_columns(split_column())
