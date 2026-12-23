"""Single and batch refund-risk predictions."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import build_features


ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = ROOT / "models"
SEGMENTS_PATH = ROOT / "data/processed/customer_segments.csv"

RISK_THRESHOLD = 0.2


def load_model(version="v2"):
    """Load a trained model and its feature schema."""

    if version not in ("v1", "v2"):
        raise ValueError("Version must be 'v1' or 'v2'.")

    path = MODELS_DIR / f"model_{version}.pkl"

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)


def attach_segments(df):
    """Attach known segments or infer unseen customer segments."""

    data = df.copy()

    segments = pd.read_csv(SEGMENTS_PATH)

    data = data.merge(
        segments,
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    unknown_mask = data["segment"].isna()

    if unknown_mask.any():
        scaler, kmeans = joblib.load(
            MODELS_DIR / "segmenter.pkl"
        )

        cols = [
            "orders_last_90d",
            "avg_order_value_inr",
            "customer_tenure_days",
        ]

        unknown = data.loc[unknown_mask, cols]

        if unknown.isna().any().any():
            raise ValueError(
                "Unseen customers require all three "
                "customer segmentation features."
            )

        scaled = scaler.transform(unknown)

        data.loc[unknown_mask, "segment"] = (
            kmeans.predict(scaled)
        )

    return data

def prepare_prediction_features(df, feature_names):
    """Build features and align them with the training schema."""

    from src.train import prepare_features

    # Generate the same engineered features used during training.
    data = build_features(df)

    # Attach customer segments.
    data = attach_segments(data)

    # Use exactly the same encoding logic as training.
    X = prepare_features(data)

    # Check for duplicate feature names.
    duplicates = X.columns[X.columns.duplicated()].tolist()

    if duplicates:
        raise ValueError(
            f"Duplicate feature columns detected: {duplicates}"
        )

    # Align columns with the saved model schema.
    X = X.reindex(
        columns=feature_names,
        fill_value=0,
    )

    return X.astype(float)



def predict_one(order_dict, version="v2"):
    """Predict refund probability for one order."""

    bundle = load_model(version)

    df = pd.DataFrame([order_dict])

    X = prepare_prediction_features(
        df,
        bundle["features"],
    )

    probability = float(
        bundle["model"].predict_proba(X)[0, 1]
    )

    return probability


def predict_batch(input_csv, output_csv, version="v2"):
    """Predict refund probabilities for a CSV batch."""

    bundle = load_model(version)

    orders = pd.read_csv(input_csv)

    X = prepare_prediction_features(
        orders,
        bundle["features"],
    )

    probabilities = bundle["model"].predict_proba(X)[:, 1]

    result = orders.copy()

    result["refund_risk_probability"] = probabilities

    result["is_high_risk"] = (
        probabilities >= RISK_THRESHOLD
    ).astype(int)

    output_path = Path(output_csv)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
    output_path,
    index=False,
    float_format="%.17g",
)

    return result