# Fraud Detection Pipeline

## Data Science Project 2 — Supervised Learning

A machine learning project focused on detecting fraudulent financial transactions using supervised classification techniques. The project addresses the challenges of highly imbalanced transaction data through **SMOTE (Synthetic Minority Over-sampling Technique)** and compares multiple classification algorithms using evaluation metrics appropriate for fraud detection.

---

## Project Overview

Fraud detection is a highly imbalanced classification problem where legitimate transactions significantly outnumber fraudulent ones. Because of this imbalance, traditional accuracy-based evaluation can provide misleading results.

This project develops a supervised learning pipeline designed to identify fraudulent transactions while focusing on meaningful classification metrics such as:

* Precision
* Recall
* ROC-AUC

The implementation compares **Logistic Regression** and **Random Forest** classifiers using Scikit-learn.

---

## Objectives

* Build a supervised machine learning pipeline for fraud detection.
* Handle class imbalance using **SMOTE**.
* Train and compare multiple classification algorithms.
* Apply appropriate evaluation metrics for imbalanced classification.
* Perform hyperparameter tuning to improve model performance.
* Identify the model that provides the most suitable fraud detection performance.

---

## Machine Learning Models

### 1. Logistic Regression

Logistic Regression is used as a baseline classification model for predicting whether a transaction is fraudulent or legitimate.

### 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance and robustness.

---

## Handling Class Imbalance

Fraudulent transactions typically represent only a small portion of the complete dataset.

To address this problem, the project uses:

**SMOTE — Synthetic Minority Over-sampling Technique**

SMOTE generates synthetic samples for the minority class, helping the classification models learn patterns associated with fraudulent transactions more effectively.

SMOTE is applied to the training data to avoid data leakage into the test set.

---

## Evaluation Metrics

Accuracy is not used as the primary evaluation metric because it can be misleading for highly imbalanced datasets.

Instead, the models are evaluated using:

### Precision

Measures how many transactions predicted as fraudulent are actually fraudulent.

### Recall

Measures how many of the actual fraudulent transactions are successfully detected.

### ROC-AUC

Measures the model's ability to distinguish between fraudulent and legitimate transactions across different classification thresholds.

---

## Project Workflow

```text
Dataset
   │
   ▼
Data Preprocessing
   │
   ▼
Train / Test Split
   │
   ▼
SMOTE on Training Data
   │
   ├───────────────┐
   ▼               ▼
Logistic        Random
Regression      Forest
   │               │
   └───────┬───────┘
           ▼
   Model Evaluation
           │
           ▼
Precision | Recall | ROC-AUC
           │
           ▼
   Model Comparison
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Imbalanced-learn
* Matplotlib
* Seaborn
* Jupyter Notebook

---

## Project Structure

```text
Data-Science-Project-2/
│
├── fraud_detection.ipynb
├── README.md
├── requirements.txt
│
└── dataset/
    └── .gitkeep
```

---

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd Data-Science-Project-2
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Open the Jupyter Notebook:

```bash
jupyter notebook fraud_detection.ipynb
```

Run the notebook cells sequentially to execute the complete fraud detection pipeline.

---

## Key Learning Outcomes

This project demonstrates practical understanding of:

* Supervised classification
* Imbalanced dataset handling
* SMOTE-based oversampling
* Logistic Regression
* Random Forest classification
* Scikit-learn pipelines
* Hyperparameter tuning
* Precision and Recall analysis
* ROC-AUC evaluation
* Model comparison

---

## Conclusion

This project demonstrates how supervised machine learning can be applied to financial fraud detection while addressing the challenges associated with highly imbalanced datasets.

By using **SMOTE**, multiple classification algorithms, and evaluation metrics such as **Precision, Recall, and ROC-AUC**, the pipeline focuses on meaningful fraud detection performance rather than relying solely on accuracy.

---

## Project

**Data Science — Project 2**
**Focus:** Supervised Learning — Fraud Detection Pipeline

Built as part of the DecodeLabs Data Science Industrial Training Program.
