# Refund-Risk Modelling Report

## 1. Introduction

This report presents the development, evaluation, and selection of machine-learning models for predicting refund requests in the Swiggy Care Copilot project.

The modelling workflow includes customer segmentation, stratified data splitting, baseline classification, cross-validation, hyperparameter optimization, cost-sensitive threshold selection, regularization analysis, feature importance, and fairness evaluation.

The objective is to identify orders with elevated refund-request risk while balancing predictive performance and operational costs.

## 2. Dataset and Train-Test Split

The modelling dataset contains 4,000 orders.

A stratified 80/20 train-test split was performed using `random_state=42`.

| Class | Training | Testing |
|---|---:|---:|
| No refund (0) | 2,858 | 715 |
| Refund (1) | 342 | 85 |
| Total | 3,200 | 800 |

The overall refund-request rate is approximately 10.68%, indicating substantial class imbalance.

### Always-No-Refund Baseline

A classifier predicting no refund for every order achieves:

**Baseline accuracy = 89.375%**

Despite this relatively high accuracy, such a classifier would fail to identify any actual refund requests.

Therefore, accuracy alone is insufficient for evaluating refund-risk prediction. Precision, recall, F1-score, and ROC AUC provide a more informative assessment.

## 3. Untuned Model Comparison

Three classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Five-fold stratified cross-validation was used to estimate ROC AUC performance.

| Model | CV ROC AUC Mean | CV Std | Train ROC AUC | Test Precision | Test Recall | Test F1 | Test ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7605 | 0.0288 | 0.7939 | 0.9000 | 0.2118 | 0.3429 | 0.7896 |
| Random Forest | 0.7357 | 0.0212 | 1.0000 | 0.8947 | 0.2000 | 0.3269 | 0.7314 |
| XGBoost | 0.7003 | 0.0113 | 1.0000 | 0.7692 | 0.2353 | 0.3604 | 0.6900 |

### Interpretation

Logistic Regression achieved the highest untuned cross-validation ROC AUC of 0.7605 and was selected as the baseline model.

Random Forest and XGBoost achieved training ROC AUC scores of 1.0000 but substantially lower cross-validation scores.

This large difference indicates overfitting, suggesting that the untuned tree-based models learned patterns that did not generalize equally well to unseen validation data.

## 4. Hyperparameter Optimization

Hyperparameter tuning was performed using five-fold stratified cross-validation on the training dataset.

ROC AUC was selected as the optimization metric because it evaluates ranking performance independently of a fixed classification threshold.

### 4.1 Random Forest Grid Search

The following parameters were evaluated:

- `max_depth`: 4, 8, 12
- `min_samples_leaf`: 2, 5, 10

This resulted in nine parameter combinations.

**Best parameters:**

- `max_depth = 8`
- `min_samples_leaf = 5`

**Best CV ROC AUC: 0.7611**

### 4.2 XGBoost Randomized Search

RandomizedSearchCV evaluated 15 sampled hyperparameter combinations.

**Best parameters:**

- `n_estimators = 200`
- `max_depth = 3`
- `learning_rate = 0.03`
- `subsample = 1.0`

**Best CV ROC AUC: 0.7658**

### 4.3 Champion Selection

The tuned XGBoost model achieved the highest cross-validation ROC AUC and was selected as the champion.

Model selection was based on cross-validation performance rather than test-set performance.

The champion was saved as `models/model_v2.pkl`.

## 5. Cost-Sensitive Threshold Analysis

The champion model produces refund-request probabilities.

Four classification thresholds were evaluated:

- 0.20
- 0.30
- 0.40
- 0.50

The cost function was defined as:

**Total Cost = 15 × FP + 120 × FN**

| Threshold | FP | FN | TP | TN | Total Cost (INR) |
|---|---:|---:|---:|---:|---:|
| 0.20 | 68 | 45 | 40 | 647 | 6,420 |
| 0.30 | 19 | 57 | 28 | 696 | 7,125 |
| 0.40 | 8 | 61 | 24 | 707 | 7,440 |
| 0.50 | 2 | 68 | 17 | 713 | 8,190 |

The lowest evaluated cost was ₹6,420 at a threshold of 0.20.

Therefore, the operational risk threshold was set to:

**RISK_THRESHOLD = 0.20**

Selecting this threshold using the test dataset is a known methodological limitation. A separate validation dataset would provide a more reliable basis for threshold selection in a production system.

## 6. L1 and L2 Regularization

Logistic Regression models with L1 and L2 regularization were fitted on standardized training features.

| Regularization | Exact Zero Coefficients |
|---|---:|
| L1 | 13 |
| L2 | 0 |

L1 regularization produced sparse coefficients, effectively excluding 13 features from the fitted linear model.

L2 regularization retained nonzero coefficients for all features.

This demonstrates the feature-selection effect of L1 regularization compared with the coefficient-shrinkage behaviour of L2 regularization.

## 7. Random Forest Interpretation

### 7.1 Out-of-Bag Evaluation

The untuned Random Forest achieved:

**OOB Score = 0.90375**

The OOB score provides an additional internal estimate of classification performance using samples excluded from individual bootstrap samples.

However, because the target is imbalanced, OOB accuracy should not be interpreted as a complete measure of refund-detection quality.

### 7.2 Top 10 Impurity-Based Feature Importances

| Feature | Importance |
|---|---:|
| delay_min | 0.103118 |
| delay_ratio | 0.098591 |
| actual_delivery_min | 0.087267 |
| value_per_item | 0.054318 |
| restaurant_rating | 0.050693 |
| order_value_inr | 0.049972 |
| avg_order_value_inr | 0.048876 |
| customer_tenure_days | 0.048618 |
| delivery_distance_km | 0.047326 |
| promised_eta_min | 0.044388 |

Delivery delay features were among the most influential variables according to impurity-based importance.

### 7.3 Permutation Importance

| Feature | Permutation Importance |
|---|---:|
| delay_min | 0.026812 |
| delay_ratio | 0.032225 |
| actual_delivery_min | 0.005112 |
| value_per_item | -0.001130 |
| restaurant_rating | 0.017099 |
| order_value_inr | -0.003868 |
| avg_order_value_inr | -0.003141 |
| customer_tenure_days | -0.007342 |
| delivery_distance_km | -0.010448 |
| promised_eta_min | -0.010136 |

Permutation importance indicates the change in predictive performance when a feature is randomly shuffled.

The positive importance of `delay_ratio` and `delay_min` supports their relevance to refund-risk prediction.

Negative permutation values indicate that shuffling those features slightly improved the measured ROC AUC in this evaluation, suggesting limited or unstable incremental predictive contribution.

## 8. Fairness Evaluation

Model predictions were evaluated separately for Metro and Tier-2 orders using the selected threshold of 0.20.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Test samples | 634 | 166 |
| Actual refund cases | 67 | 18 |
| Predicted risky rate | 11.67% | 20.48% |
| Recall | 43.28% | 61.11% |
| Precision | 39.19% | 32.35% |

### Absolute Performance Gaps

| Metric | Absolute Gap |
|---|---:|
| Predicted risky rate | 8.81 percentage points |
| Recall | 17.83 percentage points |
| Precision | 6.84 percentage points |

### Interpretation

The Tier-2 group exhibited a higher predicted-risky rate and higher recall than the Metro group.

However, precision was lower for Tier-2 orders.

These differences indicate that model behaviour varies across the two groups and should be monitored during further development.

The Tier-2 test group contained only 18 actual positive cases, so its recall estimate is sensitive to individual prediction outcomes.

The reported recall gap provides information about true-positive-rate differences. A complete equalized-odds assessment would additionally require comparing false-positive rates across the groups.

## 9. Methodological Limitations

The modelling workflow has several limitations:

1. The dataset is synthetic and may not fully represent real-world customer behaviour.
2. Customer segmentation was fitted using the complete dataset as an assignment-level simplification.
3. Part A imputation and IQR thresholds were calculated using all cleaned orders.
4. The risk threshold was selected using the test dataset.
5. The dataset contains class imbalance, making accuracy an insufficient standalone metric.
6. Fairness results should be interpreted cautiously because of the limited number of positive Tier-2 cases.

## 10. Conclusion

The modelling workflow successfully developed and evaluated multiple refund-risk classification models.

The tuned XGBoost classifier achieved the highest cross-validation ROC AUC of **0.7658** and was selected as the champion.

A decision threshold of **0.20** minimized the evaluated misclassification cost to **₹6,420**.

Feature-importance analysis highlighted delivery-delay indicators as relevant predictors, while fairness analysis identified measurable differences in prediction behaviour between Metro and Tier-2 orders.

The trained models and associated prediction pipeline provide a foundation for subsequent integration into the Swiggy Care Copilot application.