"""
analysis/11_sensitivity.py
Task (Joanna): "Sensitivity: 3% and 10% thresholds; with vs without weather" (Reviewer: Marcuz).
Written and run with Anderson on 6 Dec. Pre-declared in analysis/ANALYSIS_PLAN.md (tag plan-frozen).

Question: do the conclusions change if a "problem hour" is defined more strictly or more loosely?
  - 10% of training station-hours: |net flow| >= 10  (results/threshold.json, q0.90)
  - 5%  (main analysis):           |net flow| >= 15  (q0.95)
  - 3%:                            |net flow| >= 18  (q0.97)
For each threshold the six frozen models (2 baselines; lasso and forest, each without and with weather) are refitted
on weeks 1-6 with the SAME frozen settings (lasso C = 0.1 / 0.03, forest leaf 20). Nothing is re-tuned for the new
thresholds. The one input that depends on the threshold, f_problem_lag168 (problem flag 168 h earlier), is
recomputed with the new threshold from f_net_lag168; Baseline 1 is that same flag.
The 15 run is a check: its scores must equal data_processed/test_scores.csv.

Run from the repository root:  python analysis/11_sensitivity.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, HOLIDAYS, TEST, TRAIN, VALID  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.metrics import brier, pr_auc, precision_at_budget, recall_at_budget  # noqa: E402

OUT_CSV = DATA / "sensitivity_thresholds.csv"
THRESHOLD_JSON = ROOT / "results" / "threshold.json"
K = 20
TIE_SEED = 42510
LASSO_C = {"no weather": 0.1, "with weather": 0.03}
RF_LEAF = 20
PARQUET = {"no weather": DATA / "features.parquet", "with weather": DATA / "features_weather.parquet"}
QUANTILES = {"q0.90": "10% of training hours", "q0.95": "5% (main analysis)", "q0.97": "3% of training hours"}


def load_module(file_name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, ROOT / "analysis" / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def with_threshold(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Target and the 168-h problem flag for this threshold."""
    out = df.copy()
    out["problem_hour"] = (out["net_flow"].abs() >= thr).astype(int)
    out["f_problem_lag168"] = (out["f_net_lag168"].abs() >= thr).astype(out["f_problem_lag168"].dtype)
    return out


def score(keys: pd.DataFrame, y: np.ndarray, prob: np.ndarray) -> dict:
    df = keys[["station_id", "hour_start"]].assign(y_true=y, y_prob=np.asarray(prob, dtype=float))
    df = df.sample(frac=1.0, random_state=TIE_SEED)
    return {
        "pr_auc": round(pr_auc(df["y_true"], df["y_prob"]), 6),
        "precision_at_budget": round(precision_at_budget(df, K, hour_col="hour_start"), 6),
        "recall_at_budget": round(recall_at_budget(df, K, hour_col="hour_start"), 6),
        "brier": round(brier(df["y_true"], df["y_prob"]), 6),
        "n_problem_hours": int(y.sum()),
        "problem_rate": round(float(y.mean()), 6),
    }


def main() -> None:
    thresholds = json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))
    lasso = load_module("05_lasso.py", "lasso_script")
    forest = load_module("08_random_forest.py", "rf_script")
    raw = {v: pd.read_parquet(p).sort_values(["station_id", "hour_start"]).reset_index(drop=True)
           for v, p in PARQUET.items()}

    # The stored 168-h flag must be exactly |f_net_lag168| >= 15, otherwise the recomputation is wrong.
    base = raw["no weather"]
    assert ((base["f_net_lag168"].abs() >= 15).astype(int) == base["f_problem_lag168"].astype(int)).all()

    rows = []
    for q, label in QUANTILES.items():
        thr = float(thresholds[q]["threshold"])
        print(f"Threshold |net flow| >= {thr:g} ({label})")
        for variant in ("no weather", "with weather"):
            df = with_threshold(raw[variant], thr)
            cols = feature_columns(df)
            fit = df[df["split"].isin(["train", "validation"])]
            test = df[df["split"] == "test"]
            assert fit["hour_start"].dt.date.min() == TRAIN[0] and fit["hour_start"].dt.date.max() == VALID[1]
            assert test["hour_start"].dt.date.min() == TEST[0] and len(test) == 100_800
            y = test["problem_hour"].to_numpy()

            if variant == "no weather":   # baselines do not use weather; compute them once per threshold
                rows.append({"threshold": thr, "definition": label,
                             "model": "Baseline 1: same station-hour last week",
                             **score(test, y, test["f_problem_lag168"].to_numpy())})
                day = df["hour_start"].dt.date
                df["day_type"] = np.where((df["hour_start"].dt.day_of_week >= 5) | day.isin(HOLIDAYS),
                                          "weekend_or_holiday", "weekday")
                df["hour"] = df["hour_start"].dt.hour
                fit_bt = df[df["split"].isin(["train", "validation"])]
                cell = fit_bt.groupby(["station_id", "hour", "day_type"])["problem_hour"].mean().rename("cell")
                station = fit_bt.groupby("station_id")["problem_hour"].mean().rename("station")
                t = df[df["split"] == "test"].join(cell, on=["station_id", "hour", "day_type"]).join(station, on="station_id")
                b2 = t["cell"].fillna(t["station"]).to_numpy()
                rows.append({"threshold": thr, "definition": label,
                             "model": "Baseline 2: historical rate (station x hour x day type)", **score(test, y, b2)})

            C = LASSO_C[variant]
            p = lasso.make_lasso(cols, C).fit(fit[cols], fit["problem_hour"]).predict_proba(test[cols])[:, 1]
            rows.append({"threshold": thr, "definition": label,
                         "model": f"Lasso logistic regression ({variant})", **score(test, y, p)})
            p = forest.make_rf(min_samples_leaf=RF_LEAF).fit(fit[cols], fit["problem_hour"]).predict_proba(test[cols])[:, 1]
            rows.append({"threshold": thr, "definition": label,
                         "model": f"Random forest ({variant})", **score(test, y, p)})
            print(f"  {variant}: done")

    table = pd.DataFrame(rows)
    main_run = table[table["threshold"] == 15.0].set_index("model")
    committed = pd.read_csv(DATA / "test_scores.csv").set_index("model")
    for m in committed.index:
        for metric in ("pr_auc", "precision_at_budget", "recall_at_budget"):
            assert abs(main_run.loc[m, metric] - committed.loc[m, metric]) < 1e-9, (m, metric)
        assert abs(main_run.loc[m, "brier"] - committed.loc[m, "brier"]) < 2e-6, (m, "brier")
    print("Threshold 15 reproduces data_processed/test_scores.csv")

    table.to_csv(OUT_CSV, index=False, lineterminator="\n")
    print(table.pivot(index="model", columns="threshold", values="pr_auc").round(3).to_string())
    print("\nRecall at 20 alerts per hour:")
    print(table.pivot(index="model", columns="threshold", values="recall_at_budget").round(3).to_string())
    print(f"\nSaved {OUT_CSV.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
