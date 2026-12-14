# Credit Card Fraud Detection Using Machine Learning

## Project Overview

This project focuses on detecting fraudulent credit card transactions
using machine learning. An XGBoost classification model was developed
to distinguish fraudulent transactions from legitimate transactions
using a dataset containing 1,000,000 records.

## Project Objectives

- Identify transaction characteristics associated with fraud.
- Detect unusual transaction patterns.
- Develop a machine learning pipeline for fraud classification.
- Evaluate model performance using multiple classification metrics.
- Interpret model predictions using SHAP values.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Jupyter Notebook

## Dataset Overview

| Description | Value |
|-------------|------:|
| Total Transactions | 1,000,000 |
| Legitimate Transactions | 912,597 |
| Fraudulent Transactions | 87,403 |
| Fraud Rate | 8.74% |
| Original Features | 7 |
| Engineered Features | 4 |
| Missing Values | 0 |
| Duplicate Records | 0 |

## Project Workflow

1. Data preprocessing and quality assessment
2. Outlier detection using IQR and Z-score
3. Feature engineering
4. Class imbalance analysis
5. Stratified train-test splitting
6. Preprocessing pipeline implementation
7. XGBoost model training
8. Model performance evaluation
9. Classification threshold analysis
10. Feature importance and SHAP analysis
11. ROC-AUC, Gini coefficient and KS analysis
12. Model serialization using Joblib

## Feature Engineering

Four additional features were created to capture transaction
patterns associated with fraudulent activity.

- Distance Ratio
- Distance Difference
- Total Distance
- Distance Purchase Interaction

## Model Performance

The dataset was divided into 70% training and 30% testing data.

| Evaluation Metric | Result |
|-------------------|------:|
| Accuracy | 99.85% |
| Precision | 99.36% |
| Recall | 98.89% |
| F1-Score | 99.12% |
| ROC-AUC | 99.9982% |
| Gini Coefficient | 99.9965% |
| KS Statistic | 99.76% |

## Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|--------------------|-----------:|------:|
| Legitimate | 273,612 | 167 |
| Fraud | 291 | 25,930 |

The model correctly classified 299,542 out of 300,000 test
transactions, with 458 misclassifications.

## Key Findings

- The ratio of transaction value to median purchase price was
  the most influential predictor of fraud.
- Online transactions and transaction distance contributed
  significantly to fraud classification.
- Unusually large transaction distances were retained as
  potentially valuable fraud indicators.
- All fraudulent transactions in the test dataset were captured
  within approximately the highest-ranked 9.03% of transactions.

## Model Explainability

XGBoost feature importance and SHAP values were used to identify
influential predictors and understand how individual features
contributed to fraud predictions.

## Conclusion

The XGBoost model demonstrated strong classification and ranking
performance, achieving an accuracy of 99.85% and a fraud detection
recall of 98.89%.

The project demonstrates the application of feature engineering,
machine learning pipelines, statistical model evaluation, and
explainable AI in financial fraud detection.

Further validation using independent, real-world transaction data
is required before production deployment.
