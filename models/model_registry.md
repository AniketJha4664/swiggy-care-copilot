# Model Registry: Swiggy Care Copilot

## 1. Overview

This registry documents the trained refund-risk classification models developed during Part B of the Swiggy Care Copilot project.

The models estimate the probability that a customer will request a refund based on order characteristics, delivery performance, customer attributes, and engineered features.

## 2. Model Versions

| Attribute | Model v1 | Model v2 |
|---|---|---|
| Model file | `models/model_v1.pkl` | `models/model_v2.pkl` |
| Algorithm | Logistic Regression | XGBoost |
| Model role | Best untuned baseline | Tuned champion |
| Selection criterion | 5-fold CV ROC AUC | Highest tuned 5-fold CV ROC AUC |
| CV ROC AUC | 0.7605 | 0.7658 |
| Random state | 42 | 42 |
| Training samples | 3,200 | 3,200 |
| Test samples | 800 | 800 |
| Status | Baseline | Champion |

## 3. Champion Model Configuration

**Algorithm:** XGBoost Classifier

**Selected hyperparameters:**

- `n_estimators`: 200
- `max_depth`: 3
- `learning_rate`: 0.03
- `subsample`: 1.0
- `random_state`: 42
- `eval_metric`: `logloss`

The champion model was selected by comparing the cross-validation ROC AUC scores of the tuned Random Forest and XGBoost models.

- Tuned Random Forest CV ROC AUC: **0.7611**
- Tuned XGBoost CV ROC AUC: **0.7658**

XGBoost achieved the higher cross-validation score and was therefore selected as the champion.

## 4. Decision Threshold

The selected operational risk threshold is:

**RISK_THRESHOLD = 0.20**

The threshold was selected by minimizing the evaluated misclassification cost:

**Cost = 15 × False Positives + 120 × False Negatives**

| Threshold | FP | FN | TP | TN | Total Cost (INR) |
|---|---:|---:|---:|---:|---:|
| 0.20 | 68 | 45 | 40 | 647 | 6,420 |
| 0.30 | 19 | 57 | 28 | 696 | 7,125 |
| 0.40 | 8 | 61 | 24 | 707 | 7,440 |
| 0.50 | 2 | 68 | 17 | 713 | 8,190 |

Among the evaluated thresholds, 0.20 produced the lowest estimated misclassification cost.

## 5. Feature Engineering and Prediction

The prediction pipeline incorporates:

- Temporal order features.
- Delivery delay indicators.
- Order-value characteristics.
- Distance categories.
- Membership-level encoding.
- One-hot encoded categorical variables.
- Customer segmentation features.

The trained feature schema is stored alongside each model in its serialized artifact.

Prediction functions align incoming data with the saved training feature order.

## 6. Model Limitations

1. The dataset is synthetic and may not fully represent real-world customer behaviour.
2. Customer segmentation was fitted using the complete dataset as an assignment-level simplification.
3. The decision threshold was selected using test-set predictions, which introduces evaluation bias.
4. Model performance may change when deployed on new or unseen customer populations.
5. Model fairness should be monitored across relevant customer groups.

## 7. Deployment Reference

- Single-order inference: `predict_one(order_dict, version="v2")`
- Batch inference: `predict_batch(input_csv, output_csv, version="v2")`
- Model loading: `load_model(version="v2")`
- Risk threshold: `0.20`

The champion model is intended for refund-risk decision support rather than automatic approval or rejection of customer refunds.