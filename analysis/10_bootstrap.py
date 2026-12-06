"""
analysis/10_bootstrap.py
Task (Marcuz): "Bootstrap confidence intervals; per-week and per-group results" (Reviewer: Anderson).
Written and run with Anderson on 6 Dec.

Uses ONLY the saved single-run test predictions (data_processed/test_predictions.parquet). No model is refitted,
nothing is tuned, and the point estimates are exactly those in data_processed/test_scores.csv.

Bootstrap: resample the 14 test DAYS with replacement (a day keeps all its 300 x 24 station-hours together, so
hours within a day that move together stay together), 1,000 resamples, seed 42510, 95% percentile intervals.
For every model: PR-AUC, precision and recall at k = 20 per calendar hour, Brier score; and the paired
difference to Baseline 2 (same resampled days for both models).

Per-week and per-group results: weeks 7 and 8 separately; weekday vs weekend-or-holiday; peak hours
(07-09 and 16-19) vs other hours.

Run from the repository root:  python analysis/10_bootstrap.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, HOLIDAYS  # noqa: E402
from src.metrics import _top_k_alerts, brier, pr_auc, precision_at_budget, recall_at_budget  # noqa: E402

PREDS = DATA / "test_predictions.parquet"
SCORES = DATA / "test_scores.csv"
FIGURES = ROOT / "figures"
K = 20
TIE_SEED = 42510
N_BOOT = 1000
BOOT_SEED = 42510
PEAK_HOURS = {7, 8, 9, 16, 17, 18, 19}

MODELS = {   # prediction column -> model name used in test_scores.csv
    "baseline1_last_week": "Baseline 1: same station-hour last week",
    "baseline2_hist_rate": "Baseline 2: historical rate (station x hour x day type)",
    "lasso_no_weather": "Lasso logistic regression (no weather)",
    "lasso_weather": "Lasso logistic regression (with weather)",
    "rf_no_weather": "Random forest (no weather)",
    "rf_weather": "Random forest (with weather)",
}
SHORT = {"baseline1_last_week": "Baseline 1", "baseline2_hist_rate": "Baseline 2",
         "lasso_no_weather": "Lasso", "lasso_weather": "Lasso + weather",
         "rf_no_weather": "Forest", "rf_weather": "Forest + weather"}
REFERENCE = "baseline2_hist_rate"


def load() -> pd.DataFrame:
    """Test predictions in the same shuffled order the scoring used (seed 42510), so ties match exactly."""
    df = pd.read_parquet(PREDS)
    assert len(df) == 100_800 and set(MODELS) <= set(df.columns)
    df = df.sample(frac=1.0, random_state=TIE_SEED)
    df["day"] = df["hour_start"].dt.date
    return df


def hits_per_hour(df: pd.DataFrame, col: str) -> pd.Series:
    """Number of real problem hours among the top-k alerts of each calendar hour."""
    alerts = _top_k_alerts(df.rename(columns={col: "y_prob"}), K, hour_col="hour_start")
    return alerts.groupby("hour_start")["y_true"].sum()


def scores(df: pd.DataFrame, col: str) -> dict:
    d = df.rename(columns={col: "y_prob"})
    return {
        "pr_auc": pr_auc(d["y_true"], d["y_prob"]),
        "precision_at_budget": precision_at_budget(d, K, hour_col="hour_start"),
        "recall_at_budget": recall_at_budget(d, K, hour_col="hour_start"),
        "brier": brier(d["y_true"], d["y_prob"]),
    }


def bootstrap(df: pd.DataFrame) -> pd.DataFrame:
    days = np.array(sorted(df["day"].unique()))
    assert len(days) == 14
    day_rows = {d: np.flatnonzero(df["day"].values == d) for d in days}
    y = df["y_true"].to_numpy()

    # Per-day pieces for the budget metrics and Brier (a day is 24 whole calendar hours).
    hour_day = pd.Series(pd.to_datetime(sorted(df["hour_start"].unique()))).dt.date.values
    pos_day = df.groupby("day")["y_true"].sum().reindex(days).to_numpy()
    hits_day, sse_day = {}, {}
    for col in MODELS:
        h = hits_per_hour(df, col).sort_index()
        assert len(h) == 14 * 24
        hits_day[col] = pd.Series(h.to_numpy(), index=hour_day).groupby(level=0).sum().reindex(days).to_numpy()
        sse_day[col] = df.assign(se=(df[col] - df["y_true"]) ** 2).groupby("day")["se"].sum().reindex(days).to_numpy()

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(days), size=(N_BOOT, len(days)))
    rows_per_day = 300 * 24
    out = {col: {m: np.empty(N_BOOT) for m in ("pr_auc", "precision_at_budget", "recall_at_budget", "brier")}
           for col in MODELS}
    for b, pick in enumerate(draws):
        idx = np.concatenate([day_rows[days[i]] for i in pick])
        yb = y[idx]
        n_pos = pos_day[pick].sum()
        for col in MODELS:
            out[col]["pr_auc"][b] = average_precision_score(yb, df[col].to_numpy()[idx])
            hits = hits_day[col][pick].sum()
            out[col]["precision_at_budget"][b] = hits / (K * 24 * len(pick))
            out[col]["recall_at_budget"][b] = hits / n_pos
            out[col]["brier"][b] = sse_day[col][pick].sum() / (rows_per_day * len(pick))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}")

    rows = []
    for col in MODELS:
        point = scores(df, col)
        for metric, vals in out[col].items():
            diff = vals - out[REFERENCE][metric]
            better = (diff > 0) if metric != "brier" else (diff < 0)
            rows.append({
                "model": MODELS[col], "metric": metric, "point": round(point[metric], 6),
                "ci_low": round(float(np.percentile(vals, 2.5)), 6),
                "ci_high": round(float(np.percentile(vals, 97.5)), 6),
                "diff_vs_baseline2": round(point[metric] - scores(df, REFERENCE)[metric], 6),
                "diff_ci_low": round(float(np.percentile(diff, 2.5)), 6),
                "diff_ci_high": round(float(np.percentile(diff, 97.5)), 6),
                "share_resamples_better_than_baseline2": round(float(better.mean()), 3) if col != REFERENCE else None,
            })
    return pd.DataFrame(rows)


def by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Point scores for each test week, day type and peak / other hours."""
    wk7_end = pd.Timestamp("2025-10-20")
    is_weekend = (df["hour_start"].dt.day_of_week >= 5) | df["day"].isin(HOLIDAYS)
    groups = {
        "week 7 (13-19 Oct)": df["hour_start"] < wk7_end,
        "week 8 (20-26 Oct)": df["hour_start"] >= wk7_end,
        "weekday": ~is_weekend,
        "weekend or holiday": is_weekend,
        "peak hours 07-09, 16-19": df["hour_start"].dt.hour.isin(PEAK_HOURS),
        "other hours": ~df["hour_start"].dt.hour.isin(PEAK_HOURS),
    }
    rows = []
    for gname, mask in groups.items():
        sub = df[mask]
        for col in MODELS:
            s = scores(sub, col)
            rows.append({"group": gname, "model": MODELS[col], **{k: round(v, 6) for k, v in s.items()},
                         "n_rows": int(len(sub)), "n_problem_hours": int(sub["y_true"].sum())})
    return pd.DataFrame(rows)


def plot(ci: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, metric, label in ((axes[0], "pr_auc", "PR-AUC (higher is better)"),
                              (axes[1], "recall_at_budget", "Recall at 20 alerts per hour")):
        sub = ci[ci["metric"] == metric].reset_index(drop=True)
        names = [SHORT[c] for c in MODELS]
        for i, r in sub.iterrows():
            ax.errorbar(r["point"], i, xerr=[[r["point"] - r["ci_low"]], [r["ci_high"] - r["point"]]],
                        fmt="o", color="#1f77b4" if "Baseline" not in r["model"] else "#7f7f7f", capsize=3)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Test weeks 7-8: point estimate and 95% day-bootstrap interval")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "test_bootstrap_ci.png", dpi=150)


def main() -> None:
    df = load()
    committed = pd.read_csv(SCORES).set_index("model")
    for col, name in MODELS.items():   # point estimates must equal the single test run
        s = scores(df, col)
        for m, v in s.items():
            assert abs(round(v, 6) - committed.loc[name, m]) < 1e-9, (name, m, v, committed.loc[name, m])
    print("Point estimates match data_processed/test_scores.csv")

    ci = bootstrap(df)
    groups = by_group(df)
    ci.to_csv(DATA / "test_bootstrap_ci.csv", index=False, lineterminator="\n")
    groups.to_csv(DATA / "test_by_group.csv", index=False, lineterminator="\n")
    plot(ci)

    show = ci[ci["metric"].isin(["pr_auc", "recall_at_budget"])]
    print(show[["model", "metric", "point", "ci_low", "ci_high", "diff_vs_baseline2", "diff_ci_low", "diff_ci_high",
                "share_resamples_better_than_baseline2"]].to_string(index=False))
    print("\nPR-AUC by group:")
    print(groups.pivot(index="model", columns="group", values="pr_auc").round(3).to_string())
    print("\nSaved data_processed/test_bootstrap_ci.csv, data_processed/test_by_group.csv, figures/test_bootstrap_ci.png")


if __name__ == "__main__":
    main()
