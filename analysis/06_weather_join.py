"""
analysis/06_weather_join.py
Task: "Join weather to the station-hour table (latest observed weather only)" (Joanna; reviewer Anderson).

Adds the latest OBSERVED weather to every row of data_processed/features.parquet and writes
data_processed/features_weather.parquet. features.parquet itself is not changed, so the "no weather"
models keep exactly the same inputs; the "with weather" models read the new file.

Cut-off: the same as the trip features (src/features.py, MIN_LAG = 3, team decision of 22 Nov 2026).
A row that predicts hour H gets the weather reading stamped H-3. Weather from H-2, H-1 or H itself is never used.
There is one citywide weather series, so every station gets the same weather for the same hour.

New columns (they start with f_, so feature_columns() picks them up in the weather file only):
  f_temp_lag3    air temperature at 2 m, degrees C, reading at H-3
  f_precip_lag3  precipitation, mm, Open-Meteo's total for the hour ending at the H-3 timestamp
  f_wind_lag3    wind speed at 10 m, km/h, reading at H-3
  f_rain_lag3    1 if f_precip_lag3 > 0, else 0
  weather_hour   the timestamp of the reading used (= hour_start - 3 h), kept for checking; not a model input

Run from the repository root (after 04_features.py):  python analysis/06_weather_join.py
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import polars as pl  # noqa: E402
from src.config import DATA, HISTORY, TEST  # noqa: E402
from src.features import MIN_LAG, feature_columns  # noqa: E402

FEATURES = DATA / "features.parquet"
WEATHER_CSV = DATA / "weather_hourly.csv"
PROVENANCE = DATA / "weather_provenance.json"
OUT = DATA / "features_weather.parquet"
LAG = timedelta(hours=MIN_LAG)
WEATHER_COLS = ["f_temp_lag3", "f_precip_lag3", "f_wind_lag3", "f_rain_lag3"]


def load_weather(path=WEATHER_CSV) -> pl.DataFrame:
    """Hourly weather in New York local time, one row per hour, no gaps."""
    wx = pl.read_csv(path, try_parse_dates=True).with_columns(pl.col("hour_start").cast(pl.Datetime("us")))
    assert wx["hour_start"].is_unique().all(), "duplicate weather hours"
    assert (wx["hour_start"].diff().drop_nulls() == timedelta(hours=1)).all(), "gap in the weather series"
    return wx


def lagged_weather(wx: pl.DataFrame) -> pl.DataFrame:
    """For each target hour H: the reading stamped H-3, renamed to the f_ columns."""
    return wx.select(
        (pl.col("hour_start") + LAG).alias("hour_start"),          # the target hour this reading is used for
        pl.col("hour_start").alias("weather_hour"),                 # when the reading was observed
        pl.col("temp_c").alias("f_temp_lag3"),
        pl.col("precip_mm").alias("f_precip_lag3"),
        pl.col("wind_kmh").alias("f_wind_lag3"),
        (pl.col("precip_mm") > 0).cast(pl.Int64).alias("f_rain_lag3"),
    )


def join_weather(feat: pl.DataFrame, wx: pl.DataFrame) -> pl.DataFrame:
    return feat.join(lagged_weather(wx), on="hour_start", how="left")


def confirm_time_zones(feat: pl.DataFrame, wx: pl.DataFrame) -> None:
    """Both tables must be on the same New York local clock before joining."""
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    assert "America/New_York" in prov["time_handling"], "weather was not converted to New York time"
    assert feat["hour_start"].dtype == pl.Datetime("us") and feat["hour_start"].dtype.time_zone is None
    assert wx["hour_start"].dtype.time_zone is None, "weather times must be naive New York local times"
    # Clock check: on the hourly grid, daylight saving would show as a missing or doubled hour.
    # Sep-Oct 2025 is EDT throughout (DST ends 2 Nov), so the weather grid must be complete.
    first, last = wx["hour_start"].min(), wx["hour_start"].max()
    assert first.date() == HISTORY[0] and last.date() == TEST[1], "weather must cover 25 Aug to 26 Oct"
    assert wx.height == int((last - first).total_seconds() // 3600) + 1 == 63 * 24, "weather grid is not complete"
    # Physical check: the average temperature should peak in the afternoon on a correct local clock.
    peak = wx.group_by(pl.col("hour_start").dt.hour().alias("h")).agg(pl.col("temp_c").mean()).sort("temp_c")[-1, "h"]
    assert 12 <= peak <= 17, f"temperature peaks at {peak}:00, so the clock looks shifted"
    print(f"Time zones: both naive New York local time; weather {first} to {last}, complete hourly grid; "
          f"mean temperature peaks at {peak:02d}:00.")


def main():
    feat = pl.read_parquet(FEATURES)
    wx = load_weather()
    confirm_time_zones(feat, wx)
    n_before, cols_before = feat.height, feature_columns(feat)

    out = join_weather(feat, wx)

    # Checks from the task's "Done when" and checklist.
    assert out.height == n_before, "row count changed in the join"
    assert out.select(pl.col(WEATHER_COLS + ["weather_hour"]).null_count()).sum_horizontal().item() == 0, "missing weather"
    assert (out["hour_start"] - out["weather_hour"] == LAG).all(), "a weather reading is not exactly 3 hours before its target hour"
    assert (out["weather_hour"] < out["hour_start"]).all(), "future weather"
    assert feature_columns(out) == cols_before + WEATHER_COLS, "unexpected feature columns"

    # Five rows checked against the raw weather file (independent lookup, not the join).
    raw = {r["hour_start"]: r for r in wx.iter_rows(named=True)}
    picks = out.filter(pl.col("station_id") == out["station_id"][0]).sort("hour_start")
    picks = picks.gather([0, 4 * 24 + 8, 21 * 24 + 17, 35 * 24 + 8, picks.height - 1])
    print("\nFive rows checked by hand (target hour -> weather reading used):")
    for r in picks.iter_rows(named=True):
        src = raw[r["hour_start"] - LAG]
        assert (r["f_temp_lag3"], r["f_precip_lag3"], r["f_wind_lag3"]) == (src["temp_c"], src["precip_mm"], src["wind_kmh"])
        print(f"  {r['hour_start']} ({r['split']:<10}) <- {r['weather_hour']}  "
              f"temp {r['f_temp_lag3']:5.1f} C  precip {r['f_precip_lag3']:4.1f} mm  wind {r['f_wind_lag3']:5.1f} km/h  OK")

    out.write_parquet(OUT)
    rain = (out.filter(pl.col("split") != "test")                     # test weeks stay unexamined before the freeze
            .group_by("split").agg(pl.col("f_rain_lag3").mean().round(4).alias("share_rain_lag3")).sort("split"))
    print(f"\nRows: {n_before:,} before, {out.height:,} after; missing weather values: 0; "
          f"features: {len(cols_before)} + {len(WEATHER_COLS)} weather = {len(feature_columns(out))}.")
    print("Share of rows where it rained in the cut-off hour:", dict(zip(rain["split"], rain["share_rain_lag3"])))
    print(f"Saved {OUT.relative_to(ROOT).as_posix()} (features.parquet unchanged).")


def leakage_test() -> None:
    """Changing any weather from H-2 onwards must not change row H; changing H-3 must change it."""
    base = datetime(2025, 9, 10, 0)
    wx = pl.DataFrame({"hour_start": [base + timedelta(hours=i) for i in range(24)],
                       "temp_c": [float(i) for i in range(24)], "precip_mm": [0.0] * 24, "wind_kmh": [5.0] * 24})
    wx = wx.with_columns(pl.col("hour_start").cast(pl.Datetime("us")))
    feat = pl.DataFrame({"station_id": ["A"], "hour_start": [base + timedelta(hours=12)]}).with_columns(
        pl.col("hour_start").cast(pl.Datetime("us")))
    before = join_weather(feat, wx)
    assert before["f_temp_lag3"].item() == 9.0                     # reading stamped 09:00 for target 12:00
    late = wx.with_columns(pl.when(pl.col("hour_start") >= base + timedelta(hours=10))
                           .then(999.0).otherwise(pl.col("temp_c")).alias("temp_c"))
    assert join_weather(feat, late)["f_temp_lag3"].item() == 9.0   # H-2, H-1, H changed: no effect
    h3 = wx.with_columns(pl.when(pl.col("hour_start") == base + timedelta(hours=9))
                         .then(-5.0).otherwise(pl.col("temp_c")).alias("temp_c"))
    assert join_weather(feat, h3)["f_temp_lag3"].item() == -5.0    # H-3 changed: the row changes (test can fail)
    print("Leakage test passed: weather from H-2 onwards never reaches row H; the H-3 reading does.")


if __name__ == "__main__":
    leakage_test()
    main()
