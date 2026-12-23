# Data Audit Report

## 1. Raw Dataset Overview

The raw synthetic orders dataset is stored in `data/raw/orders.csv`.

| Metric | Value |
|---|---|
| Raw orders | 4,080 |
| Exact duplicate rows | 80 |
| Cleaned orders | 4,000 |
| Missing values after cleaning | 0 |
| Unique order IDs after cleaning | 4,000 |

## 2. Column Data Types and Missing Values

The following table presents the data types and missing-value counts for each column in the original dataset.

--- Column Dtypes & Missing Values ---
| column               | dtype   |   missing_count |
|:---------------------|:--------|----------------:|
| order_id             | str     |               0 |
| customer_id          | str     |               0 |
| order_date           | str     |               0 |
| order_hour           | int64   |               0 |
| city                 | str     |               0 |
| city_tier            | str     |               0 |
| cuisine_category     | str     |               0 |
| membership_level     | str     |               0 |
| payment_mode         | str     |               0 |
| weather              | str     |               0 |
| items_count          | int64   |               0 |
| order_value_inr      | int64   |               0 |
| delivery_distance_km | float64 |               0 |
| promised_eta_min     | int64   |               0 |
| actual_delivery_min  | int64   |               0 |
| restaurant_rating    | float64 |             169 |
| customer_age         | float64 |             195 |
| customer_tenure_days | int64   |               0 |
| orders_last_90d      | int64   |               0 |
| avg_order_value_inr  | int64   |               0 |
| refund_requested     | int64   |               0 |

## 3. Numeric Summary of Raw Data

Descriptive statistics were calculated for the numerical columns, including count, mean, standard deviation, minimum, quartiles, and maximum.

--- Numeric Summary (Raw) ---
|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## 4. Data Cleaning Decisions

### 4.1 Duplicate Removal

A total of 80 exact duplicate rows were removed using `drop_duplicates(keep="first")`, leaving 4,000 unique orders.

### 4.2 Date Conversion

The `order_date` column was converted from string format (`DD-MM-YYYY`) to datetime using the explicit format `%d-%m-%Y`.

### 4.3 Missing Value Imputation

Missing values in `restaurant_rating` and `customer_age` were replaced with their respective median values.

Median imputation was chosen because it is robust to skewness and extreme observations.

- Restaurant rating median: 4.1
- Customer age median: 410

### 4.4 Outlier Detection

Potential outliers in `order_value_inr` were identified using the 1.5 × IQR rule.

- Lower fence = Q1 − 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR

The `is_high_value_order` column flags observations outside these limits.

High-value orders were retained because they may represent legitimate bulk orders and carry meaningful refund risk.

- Number of flagged orders: 410

### 4.5 Data Integrity Verification

The cleaned dataset was verified to contain:

- 4,000 rows.
- Zero missing values.
- Unique `order_id` values.

The final cleaned dataset was saved to `data/processed/orders_clean.csv`.

## 5. Known Simplifications and Data Leakage Considerations

For this assignment, median imputation and IQR thresholds are calculated using the complete cleaned dataset.

In a production machine-learning pipeline, these statistics would normally be learned from the training dataset and applied consistently to validation and test datasets.

Feature scaling is deferred to Part B, where it will be fitted using the training split to avoid data leakage.

The planned clustering analysis in Part B uses the complete dataset as an assignment-level simplification.

## 6. Feature Engineering Decisions

### 6.1 Temporal Features

Three temporal features were derived from `order_date`:

- `order_month`: Month of the order.
- `order_dayofweek`: Day of the week, where Monday = 0 and Sunday = 6.
- `is_weekend`: Binary indicator equal to 1 for Saturday and Sunday, and 0 otherwise.

### 6.2 Derived Numerical Features

The following features were constructed:

- `delay_min = actual_delivery_min - promised_eta_min`
- `delay_ratio = delay_min / promised_eta_min`
- `value_per_item = order_value_inr / items_count`

Positive delivery delays indicate deliveries completed after the promised estimated arrival time. Input denominators were validated to prevent division by zero.

### 6.3 Distance Binning

Delivery distances were grouped using `pd.cut()` with `include_lowest=True`:

- Very Short: 0–2 km
- Short: Greater than 2 km to 5 km
- Medium: Greater than 5 km to 8 km
- Long: Greater than 8 km, extending beyond the maximum observed distance.

The upper boundary was dynamically adjusted to ensure that all valid delivery distances were assigned to a category.

### 6.4 Membership Level Encoding

Membership levels were mapped according to their natural ordinal hierarchy:

- Basic = 0
- Silver = 1
- Gold = 2

Alphabetical encoding would incorrectly assign Basic = 0, Gold = 1, and Silver = 2, which would fail to preserve the actual membership hierarchy.

### 6.5 One-Hot Encoding

The following categorical variables were one-hot encoded:

- `city_tier`
- `cuisine_category`
- `payment_mode`
- `weather`

The original `city_tier` was retained for group-level fairness analysis in Part B.

### 6.6 Data Integrity and Leakage Prevention

The pipeline retains `customer_id`, `order_id`, and `refund_requested` when available.

The target variable `refund_requested` is optional to support future inference.

No scaling was applied during feature engineering. Scaling will be fitted using the training split in Part B to reduce the risk of data leakage.

The final engineered dataset was saved as `data/processed/orders_features.csv`.