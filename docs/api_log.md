# API Request Log and Latency Benchmarks

## 1. Server Start Command
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

## 2. Live Endpoint Request/Response Logs

### POST /predict-risk

**Valid #1** — HTTP `200` (82.92 ms)

Request:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response:
```json
{
  "risk_probability": 0.283985,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

**Valid #2** — HTTP `200` (53.59 ms)

Request:
```json
{
  "order_id": "ORD001259",
  "customer_id": "C0788",
  "order_date": "2026-06-17",
  "order_hour": 14,
  "city": "Jaipur",
  "city_tier": "Tier-2",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 276,
  "delivery_distance_km": 6.5,
  "promised_eta_min": 44,
  "actual_delivery_min": 55,
  "restaurant_rating": 4.1,
  "customer_age": 21.0,
  "customer_tenure_days": 633,
  "orders_last_90d": 21,
  "avg_order_value_inr": 337,
  "is_high_value_order": false
}
```
Response:
```json
{
  "risk_probability": 0.032169,
  "risk_threshold": 0.2,
  "is_high_risk": false
}
```

**Invalid payload (bad city_tier & negative value)** — HTTP `422` (4.74 ms)

Request:
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Mars",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": -50,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
Response:
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Input should be 'Metro' or 'Tier-2'",
      "input": "Mars",
      "ctx": {
        "expected": "'Metro' or 'Tier-2'"
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -50,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```

### POST /triage

**Valid #1** — HTTP `200` (7.43 ms)

Request:
```json
{
  "ticket_text": "my order has not arrived and it is late"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.477
}
```

**Valid #2** — HTTP `200` (6.52 ms)

Request:
```json
{
  "ticket_text": "money got debited from UPI but order not confirmed"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.809
}
```

**Invalid payload (empty ticket_text)** — HTTP `422` (4.02 ms)

Request:
```json
{
  "ticket_text": ""
}
```
Response:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

### POST /ask

**Valid #1** — HTTP `200` (65.41 ms)

Request:
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "s1"
}
```
Response:
```json
{
  "session_id": "s1",
  "answer": "Order ORD000266 arrived in 134 minutes (promised 30 minutes), a delay of 104 minutes. Under policy P01, the late-delivery compensation is INR 100. Predicted refund risk is 0.8359 (high risk: True). [P01]",
  "trace": [
    {
      "thought": "Valid order ID ORD000266 present/remembered; fetch order details first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found; check late-delivery compensation under policy P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Evaluate refund risk for ORD000266 using model_v2.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8359,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

**Valid #2** — HTTP `200` (1585.48 ms)

Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "s1"
}
```
Response:
```json
{
  "session_id": "s1",
  "answer": " [P02]",
  "trace": [
    {
      "thought": "Classified as 'refund_status' (0.43) with no order ID; search policy handbook.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": [
        {
          "chunk_id": "P02",
          "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
          "score": 0.7221833686543748
        },
        {
          "chunk_id": "P01",
          "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
          "score": 0.3789564044010522
        },
        {
          "chunk_id": "P05",
          "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
          "score": 0.37238785663205326
        }
      ]
    }
  ]
}
```

**Invalid payload (missing session_id)** — HTTP `422` (15.64 ms)

Request:
```json
{
  "message": "Hello"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Hello"
      }
    }
  ]
}
```

## 3. Batch vs. Real-Time Prediction Benchmark

- **Max absolute difference (first 20 orders, in-memory):** `0.00e+00` (within `1e-9` tolerance)

| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
|---|---|---|---|
| Real-time (`predict_one`) | 100 orders (sequential) | 5795.10 | 57.95 |
| Batch (`predict_batch`) | 4,000 orders (vectorized) | 171.62 | 0.0429 |

### When to Use Each Mode
Real-time prediction (`predict_one`) should be used for live customer-care chat (`/ask`), incoming ticket triage, and in-flight delivery alerts where a single order needs an immediate decision in milliseconds. Batch prediction (`predict_batch`) should be used for scheduled operational jobs—such as a nightly or hourly scan of thousands of active or completed orders to generate a proactive outreach queue—because vectorized feature engineering and inference amortize overhead and process orders much faster per record.