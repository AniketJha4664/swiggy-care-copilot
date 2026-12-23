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