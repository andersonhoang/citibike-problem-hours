"""
analysis/09_final_test.py
Task (Marcuz; run by Anderson for him on 6 Dec): "Run the untouched test weeks ONCE" (Reviewer: Joanna).

Follows analysis/ANALYSIS_PLAN.md (git tag plan-frozen). No tuning and no model selection here:
  1. Every model is refitted once on weeks 1-6 (train + validation, 1 Sep-12 Oct) with its FROZEN settings:
     Lasso C = 0.1 (no weather) / 0.03 (with weather); random forest 200 trees, min_samples_leaf = 20.
     The model builders are imported from 05_lasso.py and 08_random_forest.py so they are the same objects.
  2. Both baselines are built the same way as in 07_baselines.py, with rates from weeks 1-6.
  3. Test weeks 7-8 (13-26 Oct) are predicted once and scored with src/metrics.py
     (k = 20 per calendar hour, hour_col="hour_start", tie seed 42510).
  4. Saves data_processed/test_predictions.parquet (one probability column per model) and
     data_processed/test_scores.csv. Stops if test_scores.csv already exists.

Run from the repository root:  python analysis/09_final_test.py
"""
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, HOLIDAYS, TEST, TRAIN, VALID  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.metrics import brier, pr_auc, precision_at_budget, recall_at_budget  # noqa: E402

TEST_SCORES_CSV = DATA / "test_scores.csv"
TEST_PREDS_PARQUET = DATA / "test_predictions.parquet"
THRESHOLD_JSON = ROOT / "results" / "threshold.json"

# Frozen settings (analysis/ANALYSIS_PLAN.md). Do not change after the test run.
ALERT_BUDGET_PER_HOUR = 20
TIE_SEED = 42510
LASSO_C = {"no weather": 0.1, "with weather": 0.03}
RF_LEAF = {"no weather": 20, "with weather": 20}
PARQUET = {"no weather": DATA / "features.parquet", "with weather": DATA / "features_weather.parquet"}


def load_module(file_name: str, alias: str):
    """Import a numbered analysis script (its name starts with a digit) to reuse its model builder."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "analysis" / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_fit_test(variant: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Weeks 1-6 for fitting, weeks 7-8 for the single test prediction."""
    df = pd.read_parquet(PARQUET[variant])
    cols = feature_columns(df)
    assert all(c.startswith("f_") for c in cols), "inputs must be f_* columns only"
    assert "net_flow" not in cols and "problem_hour" not in cols, "target columns must never be inputs"
    assert df[cols].notna().all().all(), "missing values found in f_* features"
    fit = df[df["split"].isin(["train", "validation"])].copy()
    test = df[df["split"] == "test"].copy()
    assert fit["hour_start"].dt.date.min() == TRAIN[0] and fit["hour_start"].dt.date.max() == VALID[1]
    assert test["hour_start"].dt.date.min() == TEST[0] and test["hour_start"].dt.date.max() == TEST[1]
    assert len(test) == 300 * 24 * 14, "test weeks must be complete"
    return fit, test.sort_values(["station_id", "hour_start"]).reset_index(drop=True), cols


def baselines(test_keys: pd.DataFrame, thr: float) -> tuple[pd.Series, pd.Series, int, pd.Series]:
    """Baseline 1 (flag 168 h earlier) and Baseline 2 (weeks 1-6 rate by station x hour x day type)."""
    sh = pd.read_csv(DATA / "station_hour.csv", dtype={"station_id": str}, parse_dates=["date"])
    sh["hour_start"] = sh["date"] + pd.to_timedelta(sh["hour"], unit="h")
    sh["day"] = sh["date"].dt.date
    sh["day_type"] = np.where((sh["date"].dt.day_of_week >= 5) | sh["day"].isin(HOLIDAYS),
                              "weekend_or_holiday", "weekday")
    sh["y_true"] = (sh["net_flow"].abs() >= thr).astype(int)

    rows = test_keys[["station_id", "hour_start"]].merge(
        sh[["station_id", "hour_start", "hour", "day_type", "y_true"]], on=["station_id", "hour_start"], how="left")
    assert rows["y_true"].notna().all() and len(rows) == len(test_keys)

    past = sh[["station_id", "hour_start", "y_true"]].rename(columns={"y_true": "b1"})
    past["hour_start"] = past["hour_start"] + pd.Timedelta(hours=168)
    b1 = rows.merge(past, on=["station_id", "hour_start"], how="left")["b1"]
    assert b1.notna().all(), "every test hour needs its value from 7 days earlier"

    fit = sh[(sh["day"] >= TRAIN[0]) & (sh["day"] <= VALID[1])]
    assert fit["day"].nunique() == 42, "baseline rates must use weeks 1-6 only"
    cell = fit.groupby(["station_id", "hour", "day_type"])["y_true"].mean().rename("rate_cell")
    station = fit.groupby("station_id")["y_true"].mean().rename("rate_station")
    out = rows.join(cell, on=["station_id", "hour", "day_type"]).join(station, on="station_id")
    n_fallback = int(out["rate_cell"].isna().sum())
    b2 = out["rate_cell"].fillna(out["rate_station"])
    assert b2.notna().all()
    return b1.astype(float), b2.astype(float), n_fallback, rows["y_true"].astype(int)


def score(name: str, keys: pd.DataFrame, y: pd.Series, prob: pd.Series, thr: float, note: str) -> dict:
    """Same metrics and tie handling as on validation."""
    df = keys[["station_id", "hour_start"]].assign(y_true=y.values, y_prob=np.asarray(prob, dtype=float))
    df = df.sample(frac=1.0, random_state=TIE_SEED)
    k = ALERT_BUDGET_PER_HOUR
    return {
        "model": name,
        "split": "test (weeks 7-8)",
        "threshold_abs_net_flow": thr,
        "pr_auc": round(pr_auc(df["y_true"], df["y_prob"]), 6),
        "precision_at_budget": round(precision_at_budget(df, k, hour_col="hour_start"), 6),
        "recall_at_budget": round(recall_at_budget(df, k, hour_col="hour_start"), 6),
        "brier": round(brier(df["y_true"], df["y_prob"]), 6),
        "alert_budget_per_hour": k,
        "n_rows": int(len(df)),
        "n_problem_hours": int(df["y_true"].sum()),
        "problem_rate": round(float(df["y_true"].mean()), 6),
        "random_guess_pr_auc": round(float(df["y_true"].mean()), 6),
        "note": note,
        "script": "analysis/09_final_test.py",
        "run_date": date.today().isoformat(),
    }


def main() -> None:
    if TEST_SCORES_CSV.exists():
        print(f"STOP: {TEST_SCORES_CSV.relative_to(ROOT).as_posix()} already exists. The test weeks are scored once.")
        print("If a bug forces a rerun, delete the file on purpose and say so in the report.")
        sys.exit(1)

    thr = float(json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))["q0.95"]["threshold"])
    lasso = load_module("05_lasso.py", "lasso_script")
    forest = load_module("08_random_forest.py", "rf_script")

    preds = None
    rows = []
    for variant in ("no weather", "with weather"):
        fit, test, cols = load_fit_test(variant)
        print(f"[{variant}] fit rows={len(fit):,} (weeks 1-6), test rows={len(test):,}, features={len(cols)}")
        if preds is None:
            preds = test[["station_id", "hour_start", "problem_hour"]].rename(columns={"problem_hour": "y_true"})
            b1, b2, n_fallback, y_sh = baselines(preds, thr)
            assert (y_sh.values == preds["y_true"].values).all(), "problem flag differs between tables"
            preds["baseline1_last_week"] = b1.values
            preds["baseline2_hist_rate"] = b2.values
            rows.append(score("Baseline 1: same station-hour last week", preds, preds["y_true"], b1, thr,
                              "risk is the 0/1 problem flag 168 h earlier"))
            rows.append(score("Baseline 2: historical rate (station x hour x day type)", preds, preds["y_true"], b2,
                              thr, f"weeks 1-6 rates; {n_fallback} test rows used the station fallback"))
        assert (test["station_id"].values == preds["station_id"].values).all()
        assert (test["hour_start"].values == preds["hour_start"].values).all()

        tag = "weather" if variant == "with weather" else "no_weather"
        C = LASSO_C[variant]
        m = lasso.make_lasso(cols, C).fit(fit[cols], fit["problem_hour"])
        p = m.predict_proba(test[cols])[:, 1]
        preds[f"lasso_{tag}"] = p
        rows.append(score(f"Lasso logistic regression ({variant})", preds, preds["y_true"], p, thr,
                          f"{len(cols)} f_* cols; C={C} frozen; refit on weeks 1-6"))

        leaf = RF_LEAF[variant]
        m = forest.make_rf(min_samples_leaf=leaf).fit(fit[cols], fit["problem_hour"])
        p = m.predict_proba(test[cols])[:, 1]
        preds[f"rf_{tag}"] = p
        rows.append(score(f"Random forest ({variant})", preds, preds["y_true"], p, thr,
                          f"{len(cols)} f_* cols; n_estimators={forest.N_ESTIMATORS}, min_samples_leaf={leaf} "
                          "frozen; refit on weeks 1-6"))

    preds.to_parquet(TEST_PREDS_PARQUET, index=False)
    table = pd.DataFrame(rows)
    table.to_csv(TEST_SCORES_CSV, index=False, lineterminator="\n")
    show = ["model", "pr_auc", "precision_at_budget", "recall_at_budget", "brier"]
    print("\nTest weeks 7-8 (scored once):")
    print(table[show].to_string(index=False))
    print(f"\nProblem hours in test: {rows[0]['n_problem_hours']} of {rows[0]['n_rows']} "
          f"(random-guess PR-AUC {rows[0]['problem_rate']:.4f})")
    print(f"Saved {TEST_PREDS_PARQUET.relative_to(ROOT).as_posix()} and {TEST_SCORES_CSV.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
