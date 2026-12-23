"""Part A3: Feature engineering for Swiggy Care Copilot."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path("data/processed/orders_clean.csv")
OUTPUT_PATH = Path("data/processed/orders_features.csv")

CATEGORICAL_COLUMNS = [
    "city_tier",
    "cuisine_category",
    "payment_mode",
    "weather",
]

MEMBERSHIP_MAPPING = {
    "Basic": 0,
    "Silver": 1,
    "Gold": 2,
}

DISTANCE_LABELS = [
    "Very Short",
    "Short",
    "Medium",
    "Long",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate engineered features from cleaned orders.

    The refund_requested target is optional to support
    future inference using predict_one().
    """

    features = df.copy()

    # 1. Datetime features
    features["order_date"] = pd.to_datetime(
        features["order_date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    features["order_month"] = features["order_date"].dt.month

    features["order_dayofweek"] = (
        features["order_date"].dt.dayofweek
    )

    features["is_weekend"] = (
        features["order_dayofweek"] >= 5
    ).astype(int)

    # 2. Derived numerical features
    features["delay_min"] = (
        features["actual_delivery_min"]
        - features["promised_eta_min"]
    )

    if (features["promised_eta_min"] <= 0).any():
        raise ValueError(
            "promised_eta_min must be greater than zero."
        )

    features["delay_ratio"] = (
        features["delay_min"]
        / features["promised_eta_min"]
    )

    if (features["items_count"] <= 0).any():
        raise ValueError(
            "items_count must be greater than zero."
        )

    features["value_per_item"] = (
        features["order_value_inr"]
        / features["items_count"]
    )

    # 3. Distance bands
    distance = features["delivery_distance_km"]

    if (distance < 0).any():
        raise ValueError(
            "delivery_distance_km cannot be negative."
        )

    max_distance = float(distance.max())

    # Ensure the final bin covers all observed distances.
    upper_edge = max(15.0, max_distance + 0.001)

    distance_edges = [
        0,
        2,
        5,
        8,
        upper_edge,
    ]

    features["distance_band"] = pd.cut(
        distance,
        bins=distance_edges,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )

    # 4. Ordinal membership encoding
    features["membership_level_code"] = (
        features["membership_level"].map(
            MEMBERSHIP_MAPPING
        )
    )

    if features["membership_level_code"].isna().any():
        raise ValueError(
            "Unknown membership_level found."
        )

    features["membership_level_code"] = (
        features["membership_level_code"].astype(int)
    )

    # 5. One-hot encoding
    features = pd.get_dummies(
        features,
        columns=CATEGORICAL_COLUMNS,
        prefix=CATEGORICAL_COLUMNS,
        dtype=int,
    )

    # Retain original city tier for Part B fairness analysis.
    features["city_tier"] = df["city_tier"].values

    # 6. Validate output
    if features.isna().sum().sum() != 0:
        missing = features.isna().sum()
        raise ValueError(
            f"Missing values detected:\n{missing[missing > 0]}"
        )

    numeric = features.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError(
            "Infinite or invalid numeric values detected."
        )

    assert len(features) == len(df)

    return features


if __name__ == "__main__":

    print("Loading cleaned orders...")

    cleaned = pd.read_csv(INPUT_PATH)

    print(f"Input shape: {cleaned.shape}")

    engineered = build_features(cleaned)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    engineered.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"Output shape: {engineered.shape}")

    print(f"Missing values: {engineered.isna().sum().sum()}")

    print(
        f"Unique order IDs: "
        f"{engineered['order_id'].is_unique}"
    )

    print(
        f"Refund target retained: "
        f"{'refund_requested' in engineered.columns}"
    )

    print(f"Saved to: {OUTPUT_PATH}")

    print("\nNew feature preview:")

    preview_columns = [
        "order_id",
        "order_month",
        "order_dayofweek",
        "is_weekend",
        "delay_min",
        "delay_ratio",
        "value_per_item",
        "distance_band",
        "membership_level_code",
    ]

    print(
        engineered[preview_columns].head().to_string(
            index=False
        )
    )