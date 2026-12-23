"""Four plain Python tools for the Swiggy Care Copilot agent."""

from pathlib import Path
import re
import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")

_ORDERS_CACHE: pd.DataFrame | None = None


def _load_orders() -> pd.DataFrame:
    """Load and cache cleaned orders."""
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        _ORDERS_CACHE = pd.read_csv(CLEAN_ORDERS_PATH)
    return _ORDERS_CACHE


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return key delivery and billing fields."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.match(order_id.strip()):
        return {"error": f"Malformed order ID: {order_id}. Expected ORD followed by 6 digits."}

    oid = order_id.strip()
    df = _load_orders()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order {oid} not found."}

    row = match.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    delay = actual - promised

    return {
        "order_id": oid,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 to compute late-delivery wallet credit in INR."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Compute refund-risk probability for an order using Part A features and model_v2."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.match(order_id.strip()):
        return {"error": f"Malformed order ID: {order_id}."}

    oid = order_id.strip()
    df = _load_orders()
    match = df.loc[df["order_id"] == oid]
    if match.empty:
        return {"error": f"Order {oid} not found."}

    row_dict = match.iloc[0].drop(labels=["refund_requested"], errors="ignore").to_dict()
    prob = float(predict_one(row_dict, version="v2"))
    return {
        "order_id": oid,
        "risk_probability": round(prob, 4),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": prob >= RISK_THRESHOLD,
    }


def search_policy(query: str) -> dict:
    """Retrieve the top-3 care policy sections matching the query."""
    results = retrieve(query, k=3)
    return {"query": query, "results": results}