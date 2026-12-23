# Exploratory Data Analysis (EDA) Findings

## 1. Introduction

Exploratory Data Analysis (EDA) was conducted on the cleaned synthetic Swiggy Care Copilot dataset to investigate order characteristics, identify potential outliers, evaluate relationships between numerical variables and refund requests, and examine variations in refund rates across categorical groups.

The analysis was performed on `data/processed/orders_clean.csv`, containing **4,000 unique orders** after removing 80 exact duplicate records from the original dataset of 4,080 orders.

The cleaned dataset contains no missing values and serves as the foundation for subsequent feature engineering and predictive modelling.

---

## 2. Five-Number Summary and Distribution Analysis

The five-number summary was calculated for four numerical variables:

1. `order_value_inr`
2. `delivery_distance_km`
3. `actual_delivery_min`
4. `restaurant_rating`

The analysis includes the minimum, first quartile (Q1), median, third quartile (Q3), maximum, and skewness coefficient.

### 2.1 Descriptive Statistics

| column               |   min |    Q1 |   median |    Q3 |   max |   skewness |
|:---------------------|------:|------:|---------:|------:|------:|-----------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |     12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |      1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |      2.599 |
| restaurant_rating    |   2.5 |   3.8 |      4.1 |   4.4 |     5 |     -0.144 |

### 2.2 Interpretation of Skewness

Among the four numerical variables, **`order_value_inr`** exhibited the highest absolute skewness coefficient of **12.594**.

The distribution was **positively skewed**, indicating that the variable has a relatively longer **right tail**.

This suggests that **most orders are clustered around lower to moderate order values (with a median of 311 INR and an interquartile range of 245 to 429 INR), while a small number of orders have substantially higher values extending up to 8,874 INR**.

In particular, the distribution of `order_value_inr` should be examined for unusually expensive orders, as these may represent bulk purchases or high-value transactions.

Such observations are important from a customer-service perspective because high-value transactions may involve greater financial exposure when refunds are requested.

---

## 3. Outlier Detection Using the Interquartile Range Method

Potential outliers were identified using the **1.5 × Interquartile Range (IQR) rule**.

For each numerical variable, the IQR was calculated as:

**IQR = Q3 − Q1**

The lower and upper outlier thresholds were defined as:

- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR

Observations falling outside these thresholds were classified as potential outliers.

### 3.1 Outlier Detection Results

| column               |   lower_fence |   upper_fence |   outlier_count |   outlier_pct |
|:---------------------|--------------:|--------------:|----------------:|--------------:|
| order_value_inr      |         -31   |         705   |             410 |         10.25 |
| delivery_distance_km |          -2.1 |           9.9 |             105 |          2.62 |
| actual_delivery_min  |           9   |          89   |             105 |          2.62 |
| restaurant_rating    |           2.9 |           5.3 |              23 |          0.57 |

### 3.2 Interpretation of Outliers

The variable **`order_value_inr`** contained the largest number of potential outliers, with **410 observations**, representing **10.25%** of the cleaned dataset.

For `order_value_inr`, the analysis identified **410** potential outliers.

These observations were retained rather than removed because unusually high order values may represent legitimate customer purchases, including large group orders or premium restaurant transactions.

Removing these records could eliminate important business information and potentially distort the analysis of refund-related financial exposure.

Accordingly, the cleaning pipeline introduced the boolean feature `is_high_value_order` to identify unusually valued transactions while preserving the original observations.

---

## 4. Correlation Analysis with Refund Requests

Pearson correlation coefficients were calculated to examine linear associations between numerical variables and the target variable `refund_requested`.

The correlation coefficients range from −1 to +1:

- **Positive correlation:** Higher values of a variable tend to be associated with an increased refund-request indicator.
- **Negative correlation:** Higher values tend to be associated with a decreased refund-request indicator.
- **Correlation close to zero:** Little or no linear association is observed.

The numerical features were ranked according to the absolute magnitude of their correlation coefficients.

### 4.1 Correlation Results

| feature              |   correlation_with_refund_requested |
|:---------------------|------------------------------------:|
| actual_delivery_min  |                              0.3323 |
| restaurant_rating    |                             -0.12   |
| order_hour           |                              0.0784 |
| items_count          |                              0.0503 |
| avg_order_value_inr  |                              0.0366 |
| orders_last_90d      |                             -0.0364 |
| customer_tenure_days |                             -0.0175 |
| delivery_distance_km |                              0.0161 |
| promised_eta_min     |                              0.0143 |
| customer_age         |                             -0.0072 |
| order_value_inr      |                              0.0032 |

### 4.2 Interpretation of Correlations

The strongest absolute correlation with `refund_requested` was observed for **`actual_delivery_min`**, with a correlation coefficient of **0.3323**.

This indicates a **positive linear association** between the feature and refund requests.

The second-strongest association was observed for **`restaurant_rating`**, with a correlation coefficient of **−0.12**.

These findings suggest that **longer delivery times are moderately associated with a higher likelihood of refund requests, whereas orders from higher-rated restaurants are weakly associated with fewer refund requests, highlighting the importance of timely fulfilment and restaurant quality in customer satisfaction**.

The identified relationships may help guide feature selection and model interpretation in subsequent predictive modelling stages.

However, correlation does not establish causation. These associations should therefore be interpreted as statistical relationships rather than direct evidence that a particular feature causes customers to request refunds.

---

## 5. Refund Rate Analysis Across Categorical Variables

Refund-request rates were evaluated across three categorical variables:

1. `city_tier`
2. `payment_mode`
3. `weather`

The refund rate was calculated as:

**Refund Rate (%) = (Number of Refund Requests / Total Orders) × 100**

This analysis helps identify differences in refund-request frequency across customer and delivery-related categories.

### 5.1 Refund Rate by City Tier

| city_tier   |   orders |   refunds |   refund_rate_pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

#### Interpretation

The highest refund-request rate was observed in **Tier-2**, with a refund rate of **13.10%**.

In comparison, **Metro** recorded a refund rate of **10.05%**.

The difference between the two groups was **3.05 percentage points**.

This variation indicates that refund-request frequency differs across city tiers in the synthetic dataset.

Potential explanations may involve differences in delivery conditions, customer ordering patterns, or operational characteristics. However, further analysis would be necessary to determine which factors contribute to the observed difference.

These findings may also be useful when evaluating model performance and fairness across city-tier groups in Part B.

---

### 5.2 Refund Rate by Payment Mode

| payment_mode     |   orders |   refunds |   refund_rate_pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

#### Interpretation

Among the payment methods, **Cash on Delivery** recorded the highest refund-request rate of **12.10%**.

The lowest refund-request rate was observed for **UPI**, at **10.06%**.

This represents a difference of **2.04 percentage points** between the highest- and lowest-rate payment categories.

The observed variation suggests that payment mode may be associated with refund-request behaviour.

However, payment method alone should not be interpreted as a causal factor. Differences may reflect other characteristics of the orders or customers using each payment method.

---

### 5.3 Refund Rate by Weather Conditions

| weather   |   orders |   refunds |   refund_rate_pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

#### Interpretation

The highest refund-request rate was recorded under **Rain** conditions, at **14.68%**.

The lowest refund-request rate was observed during **Clear** conditions, at **9.72%**.

The difference between these conditions was **4.96 percentage points**.

These findings suggest that weather conditions may be associated with differences in refund-request frequency.

Adverse weather can potentially affect delivery operations, but the observed group-level differences do not independently establish that weather caused the refund requests.

Further analysis incorporating delivery delays and other operational variables would help evaluate this relationship.

---

## 6. Consolidated Key Findings

The exploratory analysis produced the following key observations:

1. **Distribution characteristics:** The most skewed numerical variable was **`order_value_inr`**, with a skewness coefficient of **12.594**.

2. **Outlier identification:** The highest number of potential outliers was detected in **`order_value_inr`**, with **410 observations**.

3. **Refund correlations:** The numerical feature most strongly associated with refund requests was **`actual_delivery_min`**, with a Pearson correlation coefficient of **0.3323**.

4. **City-tier differences:** **Tier-2** exhibited the highest refund-request rate of **13.10%**.

5. **Payment-mode differences:** **Cash on Delivery** recorded the highest refund-request rate of **12.10%**.

6. **Weather-related differences:** **Rain** recorded the highest refund-request rate of **14.68%**.

These findings provide a descriptive foundation for understanding order characteristics and refund-request patterns in the synthetic dataset.

---

## 7. Implications for Subsequent Modelling

The EDA findings will inform the subsequent feature engineering and predictive modelling stages of the Swiggy Care Copilot project.

The following considerations are particularly relevant:

- **Feature engineering:** Numerical distributions and observed associations can guide the construction of meaningful derived features, including delivery delays and order-value indicators.
- **Outlier preservation:** Potentially legitimate high-value orders should be retained to preserve business-relevant information.
- **Categorical variables:** City tier, payment mode, and weather conditions may provide useful information for predicting refund requests.
- **Model evaluation:** Predictive performance should be evaluated using appropriate validation procedures rather than relying exclusively on descriptive correlations.
- **Fairness assessment:** Differences in refund-request rates across city tiers provide a reason to examine model performance separately for different groups.

Overall, the analysis establishes a structured understanding of the cleaned dataset and supports the transition to **Part A3: Feature Engineering** and subsequent predictive modelling.