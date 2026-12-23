"""Customer segmentation using K-Means clustering."""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


INPUT_PATH = Path("data/processed/orders_features.csv")

SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
ORDERS_MODEL_PATH = Path("data/processed/orders_model.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]


def prepare_customer_data(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level data into one row per customer."""

    required = ["customer_id"] + SEGMENT_FEATURES

    missing = [c for c in required if c not in orders.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    customers = (
        orders.groupby("customer_id", as_index=False)[SEGMENT_FEATURES]
        .mean()
    )

    if customers[SEGMENT_FEATURES].isna().any().any():
        raise ValueError("Missing customer-level values detected.")

    return customers


def evaluate_kmeans(X_scaled):
    """Evaluate K-Means for k=2 through k=6."""

    results = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init="auto",
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_
        silhouette = silhouette_score(X_scaled, labels)

        results.append(
            {
                "k": k,
                "inertia": round(inertia, 3),
                "silhouette_score": round(silhouette, 4),
            }
        )

    return pd.DataFrame(results)


def fit_segments(customers: pd.DataFrame, k: int = 3):
    """Fit scaler and final K-Means model."""

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        customers[SEGMENT_FEATURES]
    )

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init="auto",
    )

    segments = kmeans.fit_predict(X_scaled)

    result = customers.copy()
    result["segment"] = segments

    return result, scaler, kmeans


def create_segment_profiles(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize customer clusters and refund-request rates."""

    customer_profile = (
        customers.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
    )

    joined = orders.merge(
        customers[["customer_id", "segment"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    refund_rates = (
        joined.groupby("segment")["refund_requested"]
        .mean()
        .mul(100)
        .rename("refund_rate_pct")
    )

    profiles = customer_profile.join(refund_rates)

    return profiles.round(2)


def main():

    print("Loading engineered orders...")

    orders = pd.read_csv(INPUT_PATH)

    print(f"Order rows: {len(orders)}")

    customers = prepare_customer_data(orders)

    print(f"Unique customers: {len(customers)}")

    assert len(customers) == 1048, (
        f"Expected 1048 customers, found {len(customers)}"
    )

    # Standardize customer features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        customers[SEGMENT_FEATURES]
    )

    # Evaluate candidate cluster counts
    scores = evaluate_kmeans(X_scaled)

    print("\n=== K-Means Evaluation ===")
    print(scores.to_string(index=False))

    # Final clustering
    final_k = 3

    segmented, scaler, kmeans = fit_segments(
        customers,
        k=final_k,
    )

    # Save customer segments
    SEGMENTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    segmented[
        ["customer_id", "segment"]
    ].to_csv(
        SEGMENTS_PATH,
        index=False,
    )

    # Save scaler and K-Means model
    SEGMENTER_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        (scaler, kmeans),
        SEGMENTER_PATH,
    )

    # Join segments onto orders
    orders_model = orders.merge(
        segmented[["customer_id", "segment"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    assert orders_model["segment"].notna().all()

    orders_model.to_csv(
        ORDERS_MODEL_PATH,
        index=False,
    )

    # Segment profiles
    profiles = create_segment_profiles(
        segmented,
        orders,
    )

    print("\n=== Segment Profiles ===")
    print(profiles.to_string())

    print("\nSuggested segment names:")
    print("Assign descriptive names based on actual profile means.")
    print("- Frequent Loyalists")
    print("- High-Value Diners")
    print("- New/Occasional Buyers")

    print("\nSaved:")
    print(SEGMENTS_PATH)
    print(ORDERS_MODEL_PATH)
    print(SEGMENTER_PATH)


if __name__ == "__main__":
    main()
    