"""Part F: FastAPI serving layer for Swiggy Care Copilot."""

from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
app = FastAPI(title="Swiggy Care Copilot API", version="1.0.0")

# In-memory session store: one Memory object per session_id
SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., description="YYYY-MM-DD or DD-MM-YYYY")
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str = Field(..., min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=100.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: bool = False


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(payload: OrderRiskRequest) -> dict:
    try:
        prob = float(predict_one(payload.model_dump(), version=MODEL_VERSION))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
    return {
        "risk_probability": round(prob, 6),
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": prob >= RISK_THRESHOLD,
    }


@app.post("/triage")
def triage(payload: TriageRequest) -> dict:
    if not payload.ticket_text.strip():
        raise HTTPException(status_code=422, detail="ticket_text must not be blank.")
    category, confidence = classify_ticket(payload.ticket_text)
    return {"category": category, "confidence": round(float(confidence), 4)}


@app.post("/ask")
def ask(payload: AskRequest) -> dict:
    if not payload.message.strip():
        raise HTTPException(status_code=422, detail="message must not be blank.")
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session)
    return {
        "session_id": payload.session_id,
        "answer": result["answer"],
        "trace": result["trace"],
    }