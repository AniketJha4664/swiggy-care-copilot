"""Part A: Data loading, auditing, cleaning, and EDA for Swiggy Care Copilot."""

from pathlib import Path
import pandas as pd


RAW_ORDERS_PATH = Path("data/raw/orders.csv")
RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")


def read_orders(path: str | Path = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Read raw orders CSV into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Read raw tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, exact duplicate count, and numeric summary."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: deduplicate, parse dates, impute missing values, flag IQR outliers."""
    cleaned = df.copy()

    # 1. Remove exact duplicate rows (keep first occurrence)
    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)

    # 2. Convert order_date to datetime using explicit format
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # 3. Impute missing numeric values with median (robust to skew and outliers)
    for col in ["restaurant_rating", "customer_age"]:
        median_val = cleaned[col].median()
        cleaned[col] = cleaned[col].fillna(median_val)

    # 4. Flag order_value_inr outliers using the 1.5 x IQR rule (do not delete)
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_fence)
        | (cleaned["order_value_inr"] > upper_fence)
    )

    # Integrity checks required by Part A
    assert len(cleaned) == 4000, f"Expected 4000 rows, got {len(cleaned)}"
    assert cleaned.isna().sum().sum() == 0, "Cleaned DataFrame still has missing values"
    assert cleaned["order_id"].is_unique, "order_id is not unique after cleaning"

    return cleaned


def run_eda(df: pd.DataFrame) -> None:
    """Print all EDA tables required for docs/eda_findings.md."""
    eda_cols = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating",
    ]

    # (a) Five-number summary + skewness
    summary_rows = []
    outlier_rows = []
    for col in eda_cols:
        s = df[col]
        q1 = s.quantile(0.25)
        med = s.quantile(0.50)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        n_outliers = int(((s < low_fence) | (s > high_fence)).sum())

        summary_rows.append(
            {
                "column": col,
                "min": round(float(s.min()), 2),
                "Q1": round(float(q1), 2),
                "median": round(float(med), 2),
                "Q3": round(float(q3), 2),
                "max": round(float(s.max()), 2),
                "skewness": round(float(s.skew()), 3),
            }
        )
        outlier_rows.append(
            {
                "column": col,
                "lower_fence": round(float(low_fence), 2),
                "upper_fence": round(float(high_fence), 2),
                "outlier_count": n_outliers,
                "outlier_pct": round(100.0 * n_outliers / len(df), 2),
            }
        )

    print("\n=== EDA (a): Five-Number Summary ===")
    print(pd.DataFrame(summary_rows).to_markdown(index=False))

    print("\n=== EDA (b): 1.5 x IQR Outliers ===")
    print(pd.DataFrame(outlier_rows).to_markdown(index=False))

    # (c) Correlation of each numeric column with refund_requested, sorted by |corr|
    num_df = df.select_dtypes(include="number")
    corrs = num_df.corr()["refund_requested"].drop("refund_requested")
    corr_df = (
        corrs.to_frame(name="correlation_with_refund_requested")
        .assign(abs_corr=lambda x: x["correlation_with_refund_requested"].abs())
        .sort_values("abs_corr", ascending=False)
        .drop(columns="abs_corr")
        .round(4)
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    print("\n=== EDA (c): Correlations with refund_requested ===")
    print(corr_df.to_markdown(index=False))

    # (d) Refund rate (%) by city_tier, payment_mode, and weather
    for grp_col in ["city_tier", "payment_mode", "weather"]:
        grp = (
            df.groupby(grp_col)["refund_requested"]
            .agg(orders="count", refunds="sum", refund_rate_pct=lambda x: round(100.0 * x.mean(), 2))
            .reset_index()
        )
        print(f"\n=== EDA (d): Refund Rate by {grp_col} ===")
        print(grp.to_markdown(index=False))


if __name__ == "__main__":
    raw_df = read_orders(RAW_ORDERS_PATH)
    audit = audit_orders(raw_df)

    print("=== DATA AUDIT ===")
    print(f"Raw shape: {audit['shape']}")
    print(f"Exact duplicate rows: {audit['duplicate_rows']}")

    schema_df = pd.DataFrame(
        {
            "column": audit["dtypes"].index,
            "dtype": audit["dtypes"].astype(str).values,
            "missing_count": audit["missing_counts"].values,
        }
    )
    print("\n--- Column Dtypes & Missing Values ---")
    print(schema_df.to_markdown(index=False))

    print("\n--- Numeric Summary (Raw) ---")
    print(audit["describe"].round(2).to_markdown())

    clean_df = clean_orders(raw_df)
    CLEAN_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_ORDERS_PATH, index=False)
    print(f"\nSaved cleaned orders to {CLEAN_ORDERS_PATH} with shape {clean_df.shape}")
    print(f"is_high_value_order flagged count: {int(clean_df['is_high_value_order'].sum())}")
    print(f"Median restaurant_rating used: {raw_df.drop_duplicates()['restaurant_rating'].median()}")
    print(f"Median customer_age used: {raw_df.drop_duplicates()['customer_age'].median()}")

    run_eda(clean_df)
