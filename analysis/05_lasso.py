"""
analysis/05_lasso.py
Task (Marcuz, W2): "Lasso logistic regression with time-ordered tuning" (without weather first; Reviewer: Anderson).

Rules respected:
  1. Never loads split == "test" rows (filtered at Parquet read time + assert).
  2. Inputs are ONLY the f_* columns from feature_columns(df) in src/features.py (never net_flow or problem_hour).
  3. Preprocessing (StandardScaler + OneHotEncoder) fits inside a scikit-learn Pipeline on training rows only.
  4. Penalty strength C is tuned over 8 log-spaced values using TRAINING WEEKS ONLY (fit weeks 1-4, score PR-AUC
     on week 5) so validation week 6 is never used for tuning.
  5. Scored on validation week 6 via src/metrics.py with hour_col="hour_start" (calendar hour) and a fixed-seed
     neutral shuffle for ties, matching analysis/07_baselines.py.

Run from the repository root:
  python analysis/05_lasso.py             # without weather: data_processed/features.parquet (20 features)
  python analysis/05_lasso.py --weather   # with weather: data_processed/features_weather.parquet (20 + 4 weather)
"""
import json
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

# Fixed settings (kept as explicit parameters so they can be confirmed at the plan freeze).
ALERT_BUDGET_PER_HOUR = 20
TIE_SEED = 42510
RANDOM_STATE = 42
C_GRID = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
CAT_COLS = ("f_hour", "f_dow")


def make_lasso(features: list[str], C: float) -> Pipeline:
    """Standardise numeric f_* features, one-hot encode hour & day-of-week, fit L1 logistic regression."""
    cats = [c for c in CAT_COLS if c in features]
    nums = [c for c in features if c not in cats]
    pre = ColumnTransformer([
        ("num", StandardScaler(), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
    ])
    # l1_ratio=1.0 selects pure L1 (Lasso) in scikit-learn >= 1.8; liblinear supports exact L1 on binary targets.
    # No class_weight="balanced": up-weighting positives distorts predicted probabilities and worsens Brier score.
    clf = LogisticRegression(
        l1_ratio=1.0,
        C=C,
        solver="liblinear",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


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


def tune_on_training(train: pd.DataFrame, features: list[str], c_grid=C_GRID) -> tuple[float, pd.DataFrame]:
    """Time-ordered tuning inside training weeks only: fit weeks 1-4, choose C by PR-AUC on week 5."""
    tune_fit_end = TRAIN[0] + timedelta(days=27)   # 28 days = weeks 1-4 (1 Sep to 28 Sep)
    d = train["hour_start"].dt.date
    fit_df = train[d <= tune_fit_end]
    eval_df = train[d > tune_fit_end]
    assert fit_df["hour_start"].dt.date.nunique() == 28 and eval_df["hour_start"].dt.date.nunique() == 7

    rows = []
    for C in c_grid:
        t0 = time.time()
        model = make_lasso(features, C).fit(fit_df[features], fit_df["problem_hour"])
        prob = model.predict_proba(eval_df[features])[:, 1]
        n_nonzero = int((model.named_steps["clf"].coef_ != 0).sum())
        rows.append({
            "C": C,
            "week5_pr_auc": round(pr_auc(eval_df["problem_hour"], prob), 6),
            "week5_brier": round(brier(eval_df["problem_hour"], prob), 6),
            "nonzero_coefs": n_nonzero,
            "fit_seconds": round(time.time() - t0, 1),
        })
        print(f"  C={C:<6g}  week5 PR-AUC={rows[-1]['week5_pr_auc']:.4f}  nonzero={n_nonzero:<2d}  ({rows[-1]['fit_seconds']}s)")

    tab = pd.DataFrame(rows)
    best_C = float(tab.loc[tab["week5_pr_auc"].idxmax(), "C"])
    return best_C, tab


def extract_coefficients(model: Pipeline) -> pd.DataFrame:
    """Return every transformed feature and its fitted Lasso coefficient, ordered by |coef|."""
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_.ravel()
    return (
        pd.DataFrame({"feature": names, "coef": coefs})
        .assign(abs_coef=lambda d: d["coef"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns="abs_coef")
        .reset_index(drop=True)
    )


def score_validation(valid: pd.DataFrame, prob: np.ndarray, thr: float, best_C: float, n_nonzero: int, k: int) -> dict:
    """Score validation week 6 using src/metrics.py with calendar-hour budget grouping and neutral tie-breaking."""
    df = valid[["station_id", "hour_start", "problem_hour"]].rename(columns={"problem_hour": "y_true"}).copy()
    df["y_prob"] = prob
    df = df.sample(frac=1.0, random_state=TIE_SEED)
    return {
        "model": f"Lasso logistic regression ({VARIANT})",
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
        "note": f"{len(feature_columns(valid))} f_* cols ({FEATURES_PARQUET.name}); C={best_C:g} tuned on weeks 1-4 -> week 5; {n_nonzero} nonzero coefs",
        "script": "analysis/05_lasso.py",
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
    """Known-answer test on a small synthetic table: L1 recovers signal (PR-AUC > 0.95) and drops pure noise."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = 600
    toy = pd.DataFrame({
        "f_signal": rng.normal(size=n),
        "f_noise": rng.normal(size=n),
        "f_hour": rng.integers(0, 24, size=n),
        "f_dow": rng.integers(1, 8, size=n),
    })
    y = (toy["f_signal"] > 1.0).astype(int)
    cols = ["f_signal", "f_noise", "f_hour", "f_dow"]
    model = make_lasso(cols, C=0.1).fit(toy[cols], y)
    probs = model.predict_proba(toy[cols])[:, 1]
    ap = pr_auc(y, probs)
    coefs = extract_coefficients(model).set_index("feature")["coef"]
    assert ap > 0.95, f"Expected toy PR-AUC > 0.95, got {ap:.4f}"
    assert coefs["num__f_signal"] > 1.0 and abs(coefs["num__f_noise"]) < 0.05, coefs.to_dict()
    print(f"Toy test PASSED: PR-AUC={ap:.4f}, signal coef={coefs['num__f_signal']:.2f}, noise coef={coefs['num__f_noise']:.4f}")


def main() -> None:
    run_toy_test()

    thr = float(json.loads(THRESHOLD_JSON.read_text(encoding="utf-8"))["q0.95"]["threshold"])
    train, valid, cols = load_train_validation()
    print(f"Loaded train={len(train):,} rows, validation={len(valid):,} rows, features={len(cols)} ({cols})")

    print("Tuning Lasso C on training weeks only (fit weeks 1-4 -> score week 5):")
    best_C, tuning_tab = tune_on_training(train, cols)
    print(f"Chosen C = {best_C:g}")

    t0 = time.time()
    final_model = make_lasso(cols, best_C).fit(train[cols], train["problem_hour"])
    valid_prob = final_model.predict_proba(valid[cols])[:, 1]
    print(f"Refitted final Lasso on all 5 training weeks in {time.time() - t0:.1f}s")

    coefs = extract_coefficients(final_model)
    nonzero = coefs[coefs["coef"] != 0]
    row = score_validation(valid, valid_prob, thr, best_C, len(nonzero), k=ALERT_BUDGET_PER_HOUR)

    RESULTS.mkdir(exist_ok=True)
    summary = {
        "model": row["model"],
        "features": cols,
        "tuning_split": "fit weeks 1-4 (1-28 Sep) -> score PR-AUC on week 5 (29 Sep-5 Oct)",
        "chosen_C": best_C,
        "tuning_table": tuning_tab.to_dict(orient="records"),
        "n_total_transformed_features": int(len(coefs)),
        "n_nonzero_coefs": int(len(nonzero)),
        "nonzero_coefs": [
            {"feature": r["feature"], "coef": round(float(r["coef"]), 6)}
            for _, r in nonzero.iterrows()
        ],
        "validation_week6": row,
    }
    (RESULTS / f"lasso_{TAG}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    preds_out = valid[["station_id", "hour_start", "problem_hour"]].copy()
    preds_out["y_prob"] = valid_prob
    preds_out.to_parquet(RESULTS / f"lasso_{TAG}_valid_preds.parquet", index=False)

    table = write_scores(row)
    print("\nValidation Week 6 (shared table):")
    cols_show = ["model", "pr_auc", "precision_at_budget", "recall_at_budget", "brier"]
    print(table[cols_show].to_string(index=False))
    print(f"\nTop 10 non-zero Lasso coefficients ({len(nonzero)} kept of {len(coefs)} total):")
    print(nonzero.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
