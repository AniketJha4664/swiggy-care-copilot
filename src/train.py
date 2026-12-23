"""Part B2: Refund-risk model training, tuning, and evaluation."""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier


RANDOM_STATE = 42
DATA_PATH = Path("data/processed/orders_model.csv")
MODELS_DIR = Path("models")
REPORT_PATH = Path("docs/training_results.txt")

TARGET = "refund_requested"

DROP_COLUMNS = [
    "order_id",
    "customer_id",
    "order_date",
    "membership_level",
    "city_tier",
    "distance_band",
    TARGET,
]

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]

def prepare_features(df):
    """Prepare fully numeric model features."""

    X = df.drop(
        columns=DROP_COLUMNS,
        errors="ignore",
    ).copy()

    # Convert segment IDs into categorical values.
    if "segment" in X.columns:
        X["segment"] = X["segment"].astype(str)

    # Encode all remaining categorical columns.
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    X = pd.get_dummies(
        X,
        columns=categorical_cols,
        dtype=int,
    )

    # One-hot encode distance_band if present in original data.
    if "distance_band" in df.columns:
        distance_dummies = pd.get_dummies(
            df["distance_band"],
            prefix="distance_band",
            dtype=int,
        )

        X = pd.concat(
            [X, distance_dummies],
            axis=1,
        )

    # Convert all features to numeric.
    X = X.astype(float)

    # Validate missing and infinite values.
    if X.isna().any().any():
        raise ValueError(
            "Missing values found in model features."
        )

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(
            "Infinite values found in model features."
        )

    return X


def metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
    }


def main():

    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    REPORT_PATH.parent.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(DATA_PATH)

    X = prepare_features(df)
    y = df[TARGET].astype(int)

    city_groups = df["city_tier"]

    X_train, X_test, y_train, y_test, city_train, city_test = (
        train_test_split(
            X,
            y,
            city_groups,
            test_size=0.2,
            stratify=y,
            random_state=RANDOM_STATE,
        )
    )

    print("=== DATA SPLIT ===")
    print("Train:", y_train.value_counts().to_dict())
    print("Test:", y_test.value_counts().to_dict())

    baseline_accuracy = 1 - y_test.mean()
    print("Always-no-refund accuracy:", baseline_accuracy)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            )),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }

    baseline_results = []
    fitted_models = {}

    print("\n=== UNTUNED MODEL COMPARISON ===")

    for name, model in models.items():

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
        )

        model.fit(X_train, y_train)

        train_prob = model.predict_proba(X_train)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

        result = {
            "model": name,
            "cv_auc_mean": scores.mean(),
            "cv_auc_std": scores.std(),
            "train_auc": roc_auc_score(y_train, train_prob),
            **metrics(y_test, test_prob),
        }

        baseline_results.append(result)
        fitted_models[name] = model

    baseline_df = pd.DataFrame(baseline_results)
    print(baseline_df.round(4).to_string(index=False))

    best_baseline_name = baseline_df.sort_values(
        "cv_auc_mean", ascending=False
    ).iloc[0]["model"]

    best_baseline = fitted_models[best_baseline_name]

    joblib.dump(
        {
            "model": best_baseline,
            "features": list(X.columns),
            "model_name": best_baseline_name,
        },
        MODELS_DIR / "model_v1.pkl",
    )

    print("\nBest untuned baseline:", best_baseline_name)

    print("\n=== RANDOM FOREST GRID SEARCH ===")

    rf_search = GridSearchCV(
        RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        param_grid={
            "max_depth": [4, 8, 12],
            "min_samples_leaf": [2, 5, 10],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )

    rf_search.fit(X_train, y_train)

    print("RF best parameters:", rf_search.best_params_)
    print("RF best CV ROC AUC:", rf_search.best_score_)

    print("\n=== XGBOOST RANDOMIZED SEARCH ===")

    xgb_search = RandomizedSearchCV(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        param_distributions={
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.1, 0.2],
            "subsample": [0.8, 1.0],
        },
        n_iter=15,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    xgb_search.fit(X_train, y_train)

    print("XGB best parameters:", xgb_search.best_params_)
    print("XGB best CV ROC AUC:", xgb_search.best_score_)

    if rf_search.best_score_ >= xgb_search.best_score_:
        champion = rf_search.best_estimator_
        champion_name = "Random Forest"
    else:
        champion = xgb_search.best_estimator_
        champion_name = "XGBoost"

    joblib.dump(
        {
            "model": champion,
            "features": list(X.columns),
            "model_name": champion_name,
        },
        MODELS_DIR / "model_v2.pkl",
    )

    print("\nChampion:", champion_name)

    probabilities = champion.predict_proba(X_test)[:, 1]

    print("\n=== THRESHOLD COST ANALYSIS ===")

    threshold_results = []

    for threshold in THRESHOLDS:
        preds = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, preds, labels=[0, 1]
        ).ravel()

        cost = 15 * fp + 120 * fn

        threshold_results.append({
            "threshold": threshold,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "TN": tn,
            "cost": cost,
        })

    threshold_df = pd.DataFrame(threshold_results)
    print(threshold_df.to_string(index=False))

    best_threshold = float(
        threshold_df.sort_values(
            ["cost", "threshold"]
        ).iloc[0]["threshold"]
    )

    print("RISK_THRESHOLD:", best_threshold)

    print("\n=== L1 VS L2 REGULARIZATION ===")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    for penalty in ["l1", "l2"]:
        lr = LogisticRegression(
            l1_ratio=1.0 if penalty == "l1" else 0.0,
            solver="liblinear",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

        lr.fit(X_train_scaled, y_train)

        zero_mask = np.isclose(
            lr.coef_[0], 0, atol=1e-12
        )

        dropped = list(X.columns[zero_mask])

        print(
            penalty,
            "zero coefficients:",
            int(zero_mask.sum()),
        )
        print("Dropped features:", dropped)

    rf = fitted_models["Random Forest"]

    print("\nRF OOB score:", rf.oob_score_)

    importances = pd.Series(
        rf.feature_importances_,
        index=X.columns,
    ).sort_values(ascending=False)

    top10 = importances.head(10)

    print("\n=== TOP 10 RF IMPORTANCES ===")
    print(top10.to_string())

    permutation = permutation_importance(
        rf,
        X_test,
        y_test,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_repeats=5,
        n_jobs=-1,
    )

    perm_series = pd.Series(
        permutation.importances_mean,
        index=X.columns,
    )

    print("\n=== PERMUTATION IMPORTANCE FOR TOP 10 ===")
    print(perm_series.loc[top10.index].to_string())

    print("\n=== FAIRNESS CHECK ===")

    final_preds = (
        probabilities >= best_threshold
    ).astype(int)

    fairness_rows = []

    for group in ["Metro", "Tier-2"]:

        mask = city_test == group

        yg = y_test[mask]
        pg = final_preds[mask.to_numpy()]

        fairness_rows.append({
            "city_tier": group,
            "sample_size": len(yg),
            "positive_count": int(yg.sum()),
            "predicted_risky_rate": float(pg.mean()),
            "recall": recall_score(
                yg, pg, zero_division=0
            ),
            "precision": precision_score(
                yg, pg, zero_division=0
            ),
        })

    fairness_df = pd.DataFrame(fairness_rows)
    print(fairness_df.round(4).to_string(index=False))

    print("\n=== ABSOLUTE FAIRNESS GAPS ===")

    for col in [
        "predicted_risky_rate",
        "recall",
        "precision",
    ]:
        gap = abs(
            fairness_df.iloc[0][col]
            - fairness_df.iloc[1][col]
        )
        print(col, round(gap, 4))

    summary = {
        "best_baseline": best_baseline_name,
        "champion": champion_name,
        "risk_threshold": best_threshold,
        "rf_best_params": rf_search.best_params_,
        "xgb_best_params": xgb_search.best_params_,
        "rf_cv_auc": float(rf_search.best_score_),
        "xgb_cv_auc": float(xgb_search.best_score_),
    }

    with open(
        MODELS_DIR / "training_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()