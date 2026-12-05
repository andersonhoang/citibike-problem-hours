"""
analysis/08_random_forest.py
Task (Marcuz, W2): "Random forest first run (default settings)" (without weather first; Reviewer: Joanna).

Rules respected:
  1. Never loads split == "test" rows (filtered at Parquet read time + assert).
  2. Inputs are ONLY the f_* columns from feature_columns(df) in src/features.py (never net_flow or problem_hour).
  3. Compares three min_samples_leaf values (1 = scikit-learn default, 20, 50) using TRAINING WEEKS ONLY
     (fit weeks 1-4 -> score PR-AUC on week 5), so validation week 6 is never used for model selection.
  4. Refits the chosen RandomForestClassifier on all 5 training weeks and scores validation week 6 once via
     src/metrics.py with hour_col="hour_start" (calendar hour) and TIE_SEED=42510, matching analysis/07_baselines.py.
  5. Saves feature importances as descriptive / predictive only (never a causal statement).

Run from the repository root:
  python analysis/08_random_forest.py             # without weather: data_processed/features.parquet (20 features)
  python analysis/08_random_forest.py --weather   # with weather: data_processed/features_weather.parquet (20 + 4 weather)
"""
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, TRAIN, VALID  # noqa: E402
from src.features import feature_columns  # noqa: E402
from src.metrics import brier, pr_auc, precision_at_budget, recall_at_budget  # noqa: E402

WEATHER = "--weather" in sys.argv[1:]
FEATURES_PARQUET = DATA / ("features_weather.parquet" if WEATHER else "features.parquet")
VARIANT = "with weather" if WEATHER else "no weather"      # goes into the model name in validation_scores.csv
TAG = "weather" if WEATHER else "no_weather"               # goes into the result file names
SCORES_CSV = DATA / "validation_scores.csv"
THRESHOLD_JSON = ROOT / "results" / "threshold.json"
RESULTS = ROOT / "results"

# Fixed settings (kept as explicit parameters for the plan freeze).
ALERT_BUDGET_PER_HOUR = 20
TIE_SEED = 42510
RANDOM_STATE = 42
N_ESTIMATORS = 200
LEAF_GRID = (1, 20, 50)   # 1 = sklearn default; 20 & 50 limit overfitting and speed up trees


def make_rf(min_samples_leaf: int = 50, n_estimators: int = N_ESTIMATORS) -> RandomForestClassifier:
    """Random forest with fixed random_state, sqrt features per split, and all CPU cores."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def load_train_validation() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Read train + validation rows only (test rows are never loaded) and return (train, valid, f_cols)."""
    df = pd.read_parquet(FEATURES_PARQUET, filters=[("split", "!=", "test")])
    assert "test" not in set(df["split"]), "STOP: test-week rows must never be loaded before plan freeze"

    cols = feature_columns(df)
    assert len(cols) > 0 and all(c.startswith("f_") for c in cols), "inputs must be f_* columns only"
    assert "net_flow" not in cols and "problem_hour" not in cols, "target columns must never be inputs"
    assert df[cols].notna().all().all(), "missing values found in f_* features"

    train = df[df["split"] == "train"].copy()
    valid = df[df["split"] == "validation"].copy()
    assert train["hour_start"].dt.date.min() == TRAIN[0] and train["hour_start"].dt.date.max() == TRAIN[1]
    assert valid["hour_start"].dt.date.min() == VALID[0] and valid["hour_start"].dt.date.max() == VALID[1]
    return train, valid, cols


def select_leaf_on_training(train: pd.DataFrame, features: list[str], leaf_grid=LEAF_GRID) -> tuple[int, pd.DataFrame]:
    """Compare min_samples_leaf values strictly inside training weeks (fit weeks 1-4 -> score week 5)."""
    tune_fit_end = TRAIN[0] + timedelta(days=27)   # 28 days = weeks 1-4 (1 Sep to 28 Sep)
    d = train["hour_start"].dt.date
    fit_df = train[d <= tune_fit_end]
    eval_df = train[d > tune_fit_end]
    assert fit_df["hour_start"].dt.date.nunique() == 28 and eval_df["hour_start"].dt.date.nunique() == 7

    rows = []
    for leaf in leaf_grid:
        t0 = time.time()
        model = make_rf(min_samples_leaf=leaf).fit(fit_df[features], fit_df["problem_hour"])
        prob = model.predict_proba(eval_df[features])[:, 1]
        rows.append({
            "n_estimators": N_ESTIMATORS,
            "min_samples_leaf": leaf,
            "max_features": "sqrt",
            "week5_pr_auc": round(pr_auc(eval_df["problem_hour"], prob), 6),
            "week5_brier": round(brier(eval_df["problem_hour"], prob), 6),
            "fit_seconds": round(time.time() - t0, 1),
        })
        print(f"  min_samples_leaf={leaf:<3d}  week5 PR-AUC={rows[-1]['week5_pr_auc']:.4f}  "
              f"Brier={rows[-1]['week5_brier']:.4f}  ({rows[-1]['fit_seconds']}s)")

    tab = pd.DataFrame(rows)
    best_leaf = int(tab.loc[tab["week5_pr_auc"].idxmax(), "min_samples_leaf"])
    return best_leaf, tab


def score_validation(valid: pd.DataFrame, prob: np.ndarray, thr: float, best_leaf: int, k: int) -> dict:
    """Score validation week 6 via src/metrics.py with calendar-hour budget grouping and neutral tie-breaking."""
    df = valid[["station_id", "hour_start", "problem_hour"]].rename(columns={"problem_hour": "y_true"}).copy()
    df["y_prob"] = prob
    df = df.sample(frac=1.0, random_state=TIE_SEED)
    return {
        "model": f"Random forest ({VARIANT})",
        "split": "validation (week 6)",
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
        "note": (f"{len(feature_columns(valid))} f_* cols ({FEATURES_PARQUET.name}); n_estimators={N_ESTIMATORS}, "
                 f"min_samples_leaf={best_leaf} chosen on weeks 1-4 -> week 5, max_features=sqrt"),
        "script": "analysis/08_random_forest.py",
        "run_date": date.today().isoformat(),
    }


def write_scores(new_row: dict) -> pd.DataFrame:
    """Append this row to data_processed/validation_scores.csv, replacing any earlier row of the same model
    (so the no-weather and with-weather rows of this script are kept side by side)."""
    new = pd.DataFrame([new_row])
    if SCORES_CSV.exists():
        old = pd.read_csv(SCORES_CSV)
        old = old[old["model"] != new_row["model"]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(SCORES_CSV, index=False, lineterminator="\n")
    return new


def run_toy_test() -> None:
    """Known-answer test on a nonlinear symmetric signal (both + and - tails trigger y=1, unlike linear Lasso)."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = 800
    toy = pd.DataFrame({
        "f_signed_flow": rng.normal(size=n),
        "f_noise": rng.normal(size=n),
        "f_hour": rng.choice([3, 8], size=n),
    })
    y = ((toy["f_signed_flow"].abs() > 1.2) & (toy["f_hour"] == 8)).astype(int)
    cols = ["f_signed_flow", "f_noise", "f_hour"]
    model = make_rf(min_samples_leaf=5, n_estimators=50).fit(toy[cols], y)
    probs = model.predict_proba(toy[cols])[:, 1]
    ap = pr_auc(y, probs)
    assert ap > 0.90, f"Expected toy RF PR-AUC > 0.90 on symmetric nonlinear signal, got {ap:.4f}"
    print(f"Toy test PASSED: symmetric nonlinear signal PR-AUC={ap:.4f}")


def main() -> None:
    run_toy_test()

    thr = float(json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))["q0.95"]["threshold"])
    train, valid, cols = load_train_validation()
    print(f"Loaded train={len(train):,} rows, validation={len(valid):,} rows, features={len(cols)}")

    print("Selecting min_samples_leaf on training weeks only (fit weeks 1-4 -> score week 5):")
    best_leaf, leaf_tab = select_leaf_on_training(train, cols)
    print(f"Chosen min_samples_leaf = {best_leaf}")

    t0 = time.time()
    final_model = make_rf(min_samples_leaf=best_leaf).fit(train[cols], train["problem_hour"])
    valid_prob = final_model.predict_proba(valid[cols])[:, 1]
    fit_sec = round(time.time() - t0, 1)
    print(f"Refitted final Random Forest on all 5 training weeks in {fit_sec}s")

    imp = (
        pd.Series(final_model.feature_importances_, index=cols)
        .sort_values(ascending=False)
        .round(6)
    )
    row = score_validation(valid, valid_prob, thr, best_leaf, k=ALERT_BUDGET_PER_HOUR)

    RESULTS.mkdir(exist_ok=True)
    summary = {
        "model": row["model"],
        "features": cols,
        "selection_split": "fit weeks 1-4 (1-28 Sep) -> score PR-AUC on week 5 (29 Sep-5 Oct)",
        "chosen_settings": {
            "n_estimators": N_ESTIMATORS,
            "min_samples_leaf": best_leaf,
            "max_features": "sqrt",
            "random_state": RANDOM_STATE,
            "final_fit_seconds": fit_sec,
        },
        "leaf_comparison": leaf_tab.to_dict(orient="records"),
        "feature_importances_note": "Mean decrease in impurity; descriptive/predictive only, NOT causal.",
        "feature_importances": [{"feature": f, "importance": float(v)} for f, v in imp.items()],
        "validation_week6": row,
    }
    (RESULTS / f"rf_{TAG}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    preds_out = valid[["station_id", "hour_start", "problem_hour"]].copy()
    preds_out["y_prob"] = valid_prob
    preds_out.to_parquet(RESULTS / f"rf_{TAG}_valid_preds.parquet", index=False)

    table = write_scores(row)
    print("\nValidation Week 6 (shared table):")
    cols_show = ["model", "pr_auc", "precision_at_budget", "recall_at_budget", "brier"]
    print(table[cols_show].to_string(index=False))
    print("\nTop 10 feature importances (descriptive only, NOT causal):")
    print(imp.head(10).to_string())


if __name__ == "__main__":
    main()
