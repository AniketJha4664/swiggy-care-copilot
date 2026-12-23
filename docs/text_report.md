# Ticket Text Classification Report

## 1. Introduction

This report presents the development and evaluation of ticket text classification models for the Swiggy Care Copilot project.

The objective is to automatically classify customer-support tickets into six categories using natural language processing and supervised machine learning.

The dataset contains 900 synthetic customer-support tickets.

Two classification approaches were evaluated:

1. TF-IDF with Logistic Regression.
2. SentenceTransformer embeddings with a PyTorch multilayer perceptron (MLP).

## 2. Dataset Overview

The dataset is stored in `data/raw/tickets.csv`.

| Attribute | Description |
|---|---|
| Total tickets | 900 |
| Text column | `ticket_text` |
| Target column | `category` |
| Number of categories | 6 |
| Missing values | 0 |
| Training samples | 720 |
| Testing samples | 180 |

### 2.1 Class Distribution

```text
wrong_or_missing_item    150
payment_failure          150
late_delivery            150
app_or_account           150
food_quality             150
refund_status            150
```

The stratified train-test split preserves the class distribution in the training and testing datasets (120 training samples and 30 testing samples per class).

## 3. Text Cleaning and Preprocessing

Text cleaning was performed using the following sequence:

1. Convert text to lowercase.
2. Remove URLs, mentions, hashtags, and order references.
3. Remove punctuation and digits.
4. Tokenize using whitespace.

Additional preprocessing involved English stopword removal and WordNet lemmatization.

### 3.1 Five Before-and-After Examples

| # | Original | Cleaned | Preprocessed |
|---|---|---|---|
| 1 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` | `promised refund nothing come back account disappointed` |
| 2 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` | `got paneer instead chicken wrong item delivered urgent` |
| 3 | `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | `card was charged and the app says payment pending this is urgent` | `card charged app say payment pending urgent` |
| 4 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` | `incomplete order delivered raita absent` |
| 5 | `order delayed by almost an hour, nobody is updating me, thanks` | `order delayed by almost an hour nobody is updating me thanks` | `order delayed almost hour nobody updating thanks` |

### 3.2 Stemming Versus Lemmatization

Porter stemming reduces words to simplified roots, which may not always be valid English words.

WordNet lemmatization aims to return dictionary-based word forms.

Three words occurring in the ticket corpus were compared using both methods:

| Word | Porter Stem | WordNet Lemma |
|---|---|---|
| `running` | `run` | `running` |
| `studies` | `studi` | `study` |
| `deliveries` | `deliveri` | `delivery` |

WordNet lemmatization was selected because preserving readable words is useful for interpreting customer-service complaints.

## 4. Bag-of-Words and TF-IDF

Bag-of-Words represents documents using token-frequency information, while TF-IDF adjusts term weights according to their frequency across the document collection.

### 4.1 Sparsity Comparison

```text
BoW:
Shape: (900, 202)
Non-zero entries: 6923
Sparsity (%): 96.192

TF-IDF:
Shape: (900, 202)
Non-zero entries: 6923
Sparsity (%): 96.192
```

### 4.2 Manual TF-IDF Calculation

The manual TF-IDF calculation used:

$$\text{TF} = \frac{\text{Term occurrences}}{\text{Total document tokens}}$$

$$\text{IDF} = \ln\left(\frac{\text{Total documents}}{\text{Documents containing the term}}\right)$$

$$\text{TF-IDF} = \text{TF} \times \text{IDF}$$

The selected corpus term and document were:

- Term: `promised`
- Document index: `0`
- Term frequency numerator: `1`
- Document token count: `7`
- Document frequency: `1`
- Corpus size: `10`

Calculated results:

- TF: `0.142857`
- IDF: `2.302585`
- TF-IDF: `0.328941` (reported as `0.3289` in output logs)

All calculations were verified to at least four decimal places.

## 5. Classifier 1: TF-IDF and Logistic Regression

The first classifier used a scikit-learn pipeline combining `TfidfVectorizer` and Logistic Regression.

The vectorizer and classifier were fitted exclusively on the training dataset to avoid test-data leakage.

### 5.1 Evaluation Results

- Test Accuracy: `0.9389`
- Test Macro-F1: `0.9388`

### 5.2 Classification Report

```text
                       precision    recall  f1-score   support

       app_or_account       0.91      0.97      0.94        30
         food_quality       1.00      0.90      0.95        30
        late_delivery       0.94      0.97      0.95        30
      payment_failure       0.94      0.97      0.95        30
        refund_status       0.93      0.90      0.92        30
wrong_or_missing_item       0.93      0.93      0.93        30

             accuracy                           0.94       180
            macro avg       0.94      0.94      0.94       180
         weighted avg       0.94      0.94      0.94       180
```

### 5.3 Confusion Matrix

```text
[[29  0  0  1  0  0]
 [ 1 27  0  0  1  1]
 [ 1  0 29  0  0  0]
 [ 0  0  1 29  0  0]
 [ 1  0  0  1 27  1]
 [ 0  0  1  0  1 28]]
```

## 6. Classifier 2: MiniLM and PyTorch MLP

The second classifier used `all-MiniLM-L6-v2` sentence embeddings with 384 dimensions.

The neural network architecture consisted of:

- Input layer: 384 features.
- Hidden layer: 128 neurons.
- ReLU activation.
- Dropout: 0.3.
- Output layer: 6 logits.

Training used CrossEntropyLoss and Adam optimization with learning rate 0.001 and weight decay 0.0001.

The model was trained for 120 epochs.

### 6.1 Evaluation Results

- Test accuracy: `0.9556`
- Test macro-F1: `0.9556`

### 6.2 Training Loss

```text
Epoch 10/120, Loss: 1.691921
Epoch 20/120, Loss: 1.525297
Epoch 30/120, Loss: 1.304164
Epoch 40/120, Loss: 1.053368
Epoch 50/120, Loss: 0.797748
Epoch 60/120, Loss: 0.590519
Epoch 70/120, Loss: 0.432337
Epoch 80/120, Loss: 0.340051
Epoch 90/120, Loss: 0.267961
Epoch 100/120, Loss: 0.222043
Epoch 110/120, Loss: 0.196057
Epoch 120/120, Loss: 0.169775
```

### 6.3 Classification Report

```text
                       precision    recall  f1-score   support

       app_or_account       0.91      0.97      0.94        30
         food_quality       1.00      0.93      0.97        30
        late_delivery       0.97      0.93      0.95        30
      payment_failure       0.97      1.00      0.98        30
        refund_status       0.93      0.93      0.93        30
wrong_or_missing_item       0.97      0.97      0.97        30

             accuracy                           0.96       180
            macro avg       0.96      0.96      0.96       180
         weighted avg       0.96      0.96      0.96       180
```

### 6.4 Confusion Matrix

```text
[[29  0  0  1  0  0]
 [ 1 28  0  0  1  0]
 [ 1  0 28  0  1  0]
 [ 0  0  0 30  0  0]
 [ 1  0  0  0 28  1]
 [ 0  0  1  0  0 29]]
```

## 7. Model Comparison

| Metric | TF-IDF + Logistic Regression | MiniLM + PyTorch MLP |
|---|---|---|
| Text representation | TF-IDF | 384-dimensional embeddings |
| Classifier | Logistic Regression | PyTorch MLP |
| Test accuracy | `0.9389` | `0.9556` |
| Test macro-F1 | `0.9388` | `0.9556` |
| Model artifact | `ticket_tfidf_v1.pkl` | `ticket_mlp_v1.pt` |

### Winning Classifier

The winning classifier was selected based on the higher test macro-F1 score.

**Selected model: MiniLM + PyTorch MLP**

**Selected macro-F1: 0.9556**

The selected model was integrated into the `classify_ticket()` routing function.

## 8. Misclassification Error Analysis

Based on the winning MiniLM + PyTorch MLP confusion matrix, 8 out of 180 test tickets were misclassified. Five representative misclassification pairs are summarized below:

| Ticket | Actual Category | Predicted Category | Possible Cause |
|---|---|---|---|
| *[Exact ticket text not in output logs — paste from error analysis script]* | `app_or_account` | `payment_failure` | Overlapping vocabulary involving account billing, app errors, or payment screens. |
| *[Exact ticket text not in output logs — paste from error analysis script]* | `food_quality` | `refund_status` | Customer likely requested a refund due to poor food quality, emphasizing refund terms. |
| *[Exact ticket text not in output logs — paste from error analysis script]* | `late_delivery` | `refund_status` | Delayed delivery complaint likely included a refund request, shifting semantic focus. |
| *[Exact ticket text not in output logs — paste from error analysis script]* | `refund_status` | `app_or_account` | Mentions of account balance or app status updates overlapping with account-issue phrasing. |
| *[Exact ticket text not in output logs — paste from error analysis script]* | `wrong_or_missing_item` | `late_delivery` | Delivery-related wording (e.g., "order delivered") overlapping with late-delivery tickets. |

Potential causes include overlapping complaint vocabulary, ambiguous wording, limited context, and class-specific expressions.

## 9. Routing Function Verification

The `classify_ticket(text)` function returns a predicted ticket category and a confidence score.

The required test sentence was:

`my order has not arrived and it is late`

The classifier returned:

- Predicted category: `late_delivery`
- Confidence: *[Not present in output logs — paste confidence from `classify_ticket()` output]*

The test verified that the routing function correctly classified the required late-delivery example.

## 10. Conclusion

The project implemented two complementary ticket classification approaches.

The TF-IDF classifier provides a lightweight and interpretable baseline (test macro-F1: `0.9388`), while the MiniLM-based MLP uses semantic sentence embeddings and achieved superior performance (test macro-F1: `0.9556`).

Both models were evaluated using the same stratified train-test split.

The final routing classifier (`MiniLM + PyTorch MLP`) was selected using test macro-F1 and integrated into the Swiggy Care Copilot prediction workflow.

The results provide a foundation for automated customer-support ticket categorization.