# Data Science Project 2 — Fraud Detection

## Project Overview

This project develops a supervised machine learning pipeline for detecting fraudulent credit card transactions.

The main objective is to build and compare machine learning models that can identify fraudulent transactions while handling the highly imbalanced nature of fraud detection data.

## Dataset

The project uses a credit card transaction dataset containing transaction information and a target variable called `Class`.

* `Class = 0` → Legitimate transaction
* `Class = 1` → Fraudulent transaction

The dataset is stored in:

`dataset/creditcard.csv`

## Project Workflow

The analysis follows these main steps:

1. Load the dataset
2. Explore the dataset
3. Check missing values and duplicate records
4. Analyze class imbalance
5. Visualize transaction distributions
6. Analyze feature correlations
7. Split the data into training and testing sets
8. Standardize numerical features
9. Apply SMOTE to balance the training data
10. Train Logistic Regression
11. Train Random Forest
12. Tune Random Forest hyperparameters using GridSearchCV
13. Compare model performance
14. Generate a confusion matrix
15. Compare ROC curves
16. Generate a classification report
17. Analyze Random Forest feature importance

## Machine Learning Models

### Logistic Regression

Logistic Regression is used as a baseline classification model for detecting fraudulent transactions.

### Random Forest

Random Forest is used as a more flexible classification algorithm capable of capturing nonlinear relationships between transaction features.

### Tuned Random Forest

GridSearchCV is used to identify a stronger Random Forest configuration by testing different:

* Number of estimators
* Maximum tree depth
* Minimum samples required for splitting

## Handling Class Imbalance

Fraudulent transactions represent a much smaller portion of the dataset than legitimate transactions.

To address this issue, **SMOTE (Synthetic Minority Over-sampling Technique)** is applied to the training data.

SMOTE creates synthetic examples of the minority fraud class to provide a more balanced training dataset.

## Evaluation Metrics

The models are evaluated using:

### Precision

Measures how many transactions predicted as fraudulent are actually fraudulent.

### Recall

Measures how many actual fraudulent transactions are correctly detected.

### ROC-AUC

Measures the model's ability to distinguish between legitimate and fraudulent transactions across different classification thresholds.

## Visualizations

The project includes:

* Transaction class distribution
* Transaction amount distribution
* Transaction amount boxplot
* Correlation heatmap
* Model performance comparison
* Confusion matrix
* ROC curve comparison
* Random Forest feature importance

## Project Files

```text
Data-Science-Project-2/
│
├── README.md
├── fraud_detection.ipynb
│
└── dataset/
    └── creditcard.csv
```

## Conclusion

This project demonstrates a complete supervised machine learning workflow for fraud detection.

SMOTE is used to address class imbalance, while Logistic Regression and Random Forest are compared using Precision, Recall, and ROC-AUC.

Random Forest hyperparameters are further optimized using GridSearchCV. The final evaluation provides a practical comparison of the models and helps identify an appropriate classifier for fraudulent transaction detection.
