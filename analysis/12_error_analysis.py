"""
analysis/12_error_analysis.py
Task (Anderson): "Error analysis and failure cases" (Reviewer: Joanna).

Where does the best test model (random forest, no weather) miss problem hours, and where does it raise false
alarms? Compared with Baseline 2 (historical rate). Uses ONLY the saved single-run test predictions
(data_processed/test_predictions.parquet); nothing is refitted or tuned. Alerts = top 20 station-hours per
calendar hour, ties broken by the same seed-42510 shuffle as the scoring.

Sections
  1. Ceiling: how much recall is even possible with 20 alerts per hour.
  2. Hits, misses and false alarms.
  3. Recall by hour of day, day type (incl. the Columbus Day holiday), direction (filling / emptying),
     size of the imbalance, repeat vs first-time problem (problem 168 h earlier?), and rain at H-3.
  4. Stations with the most missed problem hours.
  5. How close the false alarms were (|net flow| just under 15?).
Descriptive only: these are patterns in prediction errors, not causes.

Run from the repository root:  python analysis/12_error_analysis.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, HOLIDAYS  # noqa: E402
from src.metrics import _top_k_alerts  # noqa: E402

K = 20
TIE_SEED = 42510
THR = 15
BEST = "rf_no_weather"
REF = "baseline2_hist_rate"
NAMES = {BEST: "Forest", REF: "Baseline 2"}
FIGURES = ROOT / "figures"
TABLE_CSV = DATA / "error_analysis_tables.csv"
SUMMARY_JSON = ROOT / "results" / "error_analysis_summary.json"


def load() -> pd.DataFrame:
    preds = pd.read_parquet(DATA / "test_predictions.parquet")
    extra = pd.read_parquet(DATA / "features_weather.parquet",
                            columns=["station_id", "hour_start", "split", "net_flow", "f_problem_lag168", "f_precip_lag3"],
                            filters=[("split", "==", "test")])
    df = preds.merge(extra.drop(columns="split"), on=["station_id", "hour_start"], how="left", validate="one_to_one")
    assert df["net_flow"].notna().all() and len(df) == 100_800
    assert ((df["net_flow"].abs() >= THR).astype(int) == df["y_true"]).all()
    df = df.sample(frac=1.0, random_state=TIE_SEED)   # same tie order as the scoring
    for col in (BEST, REF):
        alerts = _top_k_alerts(df.rename(columns={col: "y_prob"}), K, hour_col="hour_start")
        df[f"alert_{col}"] = df.index.isin(alerts.index)
    df["hour"] = df["hour_start"].dt.hour
    day = df["hour_start"].dt.date
    df["day_type"] = np.where(day.isin(HOLIDAYS), "Columbus Day (13 Oct)",
                              np.where(df["hour_start"].dt.day_of_week >= 5, "weekend", "weekday"))
    df["direction"] = np.where(df["net_flow"] > 0, "filling (more arrivals)", "emptying (more departures)")
    df["size"] = pd.cut(df["net_flow"].abs(), [THR - 0.5, 19.5, 29.5, np.inf], labels=["15-19", "20-29", "30+"])
    df["history"] = np.where(df["f_problem_lag168"] == 1, "also a problem 168 h earlier", "not a problem 168 h earlier")
    df["rain"] = np.where(df["f_precip_lag3"] > 0, "rain at H-3", "dry at H-3")
    return df


def recall_table(df: pd.DataFrame, by: str, section: str) -> pd.DataFrame:
    pos = df[df["y_true"] == 1]
    g = pos.groupby(by, observed=True)
    out = pd.DataFrame({
        "n_problem_hours": g.size(),
        "forest_recall": g[f"alert_{BEST}"].mean().round(4),
        "baseline2_recall": g[f"alert_{REF}"].mean().round(4),
    }).reset_index().rename(columns={by: "group"})
    out["group"] = out["group"].astype(str)
    out.insert(0, "section", section)
    return out


def main() -> None:
    df = load()
    pos = df["y_true"] == 1
    a = df[f"alert_{BEST}"]
    summary = {"model": "Random forest (no weather)", "alerts_per_hour": K, "threshold": THR}

    # 1. Ceiling: in an hour with more than 20 problem hours, at most 20 can be caught.
    per_hour = df.groupby("hour_start")["y_true"].sum()
    summary["ceiling"] = {
        "max_possible_recall_at_20": round(float(np.minimum(per_hour, K).sum() / per_hour.sum()), 4),
        "max_possible_precision_at_20": round(float(np.minimum(per_hour, K).sum() / (K * len(per_hour))), 4),
        "calendar_hours_with_more_than_20_problems": int((per_hour > K).sum()),
        "calendar_hours_with_zero_problems": int((per_hour == 0).sum()),
        "n_calendar_hours": int(len(per_hour)),
    }

    # 2. Hits, misses, false alarms.
    summary["counts"] = {
        "problem_hours": int(pos.sum()),
        "hits": int((pos & a).sum()),
        "misses": int((pos & ~a).sum()),
        "false_alarms": int((~pos & a).sum()),
        "alerts": int(a.sum()),
    }

    # 3. Recall by group.
    tables = [recall_table(df, "hour", "hour of day"),
              recall_table(df, "day_type", "day type"),
              recall_table(df, "direction", "direction"),
              recall_table(df, "size", "size of |net flow|"),
              recall_table(df, "history", "problem 168 h earlier"),
              recall_table(df, "rain", "weather at H-3")]

    # 4. Stations with the most missed problem hours.
    st = df[pos].groupby("station_id").agg(n_problem_hours=("y_true", "size"),
                                           forest_hits=(f"alert_{BEST}", "sum"),
                                           baseline2_hits=(f"alert_{REF}", "sum"))
    st["misses"] = st["n_problem_hours"] - st["forest_hits"]
    top = st.sort_values("misses", ascending=False).head(10)
    summary["stations"] = {
        "stations_with_a_problem_hour": int(len(st)),
        "stations_with_5plus_problem_hours_never_alerted": int(((st["n_problem_hours"] >= 5) & (st["forest_hits"] == 0)).sum()),
        "share_of_misses_in_top10_stations": round(float(top["misses"].sum() / st["misses"].sum()), 4),
        "share_of_problem_hours_in_top10_stations_by_misses": round(float(top["n_problem_hours"].sum() / pos.sum()), 4),
    }
    tables.append(pd.DataFrame({"section": "top 10 stations by misses", "group": top.index.astype(str),
                                "n_problem_hours": top["n_problem_hours"].values,
                                "forest_recall": (top["forest_hits"] / top["n_problem_hours"]).round(4).values,
                                "baseline2_recall": (top["baseline2_hits"] / top["n_problem_hours"]).round(4).values}))

    # 5. How close were the false alarms?
    fa = df[~pos & a]["net_flow"].abs()
    summary["false_alarms"] = {
        "share_with_abs_net_flow_10_to_14": round(float(((fa >= 10) & (fa < THR)).mean()), 4),
        "share_with_abs_net_flow_under_5": round(float((fa < 5).mean()), 4),
        "median_abs_net_flow": float(fa.median()),
    }

    table = pd.concat(tables, ignore_index=True)
    table.to_csv(TABLE_CSV, index=False, lineterminator="\n")
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Figure 1: recall by hour of day, with the number of problem hours behind it.
    h = table[table["section"] == "hour of day"].copy()
    h["group"] = h["group"].astype(int)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax2 = ax.twinx()
    ax2.bar(h["group"], h["n_problem_hours"], color="#dddddd", label="problem hours (right axis)")
    ax2.set_ylabel("problem hours in test")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(h["group"], h["forest_recall"], "o-", color="#1f77b4", label="Forest")
    ax.plot(h["group"], h["baseline2_recall"], "s--", color="#7f7f7f", label="Baseline 2")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day")
    ax.set_ylabel("recall at 20 alerts per hour")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.set_title("Test weeks 7-8: share of problem hours caught, by hour of day")
    fig.tight_layout()
    fig.savefig(FIGURES / "error_recall_by_hour.png", dpi=150)

    # Figure 2: recall by group.
    g = table[table["section"].isin(["day type", "direction", "size of |net flow|", "problem 168 h earlier", "weather at H-3"])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(g))
    ax.barh(y - 0.2, g["forest_recall"], height=0.4, color="#1f77b4", label="Forest")
    ax.barh(y + 0.2, g["baseline2_recall"], height=0.4, color="#bbbbbb", label="Baseline 2")
    ax.set_yticks(y, [f"{s}: {grp} (n={n})" for s, grp, n in zip(g["section"], g["group"], g["n_problem_hours"])],
                  fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("recall at 20 alerts per hour")
    ax.legend(loc="lower right")
    ax.set_title("Which problem hours are caught? (test weeks 7-8)")
    fig.tight_layout()
    fig.savefig(FIGURES / "error_recall_by_group.png", dpi=150)

    print(json.dumps(summary, indent=2))
    print(table[table["section"] != "hour of day"].to_string(index=False))
    print(f"\nSaved {TABLE_CSV.relative_to(ROOT).as_posix()}, results/error_analysis_summary.json, "
          "figures/error_recall_by_hour.png, figures/error_recall_by_group.png")


if __name__ == "__main__":
    main()
