# 🛡️ CreditScout AI | Predictive Credit Scoring System

An end-to-end, professional-grade Machine Learning solution for predicting individual creditworthiness. This project covers synthetic financial data generation, advanced feature engineering, hyperparameter tuning of multiple classifiers, model evaluation, and an interactive dark-themed dashboard.

---

## 🎯 Project Objective
Predict an individual's creditworthiness (low risk vs. high risk) based on their financial and personal history. The project implements a robust machine learning engine and provides an interactive web-based dashboard for both data exploration and individual credit assessment.

---

## ⚙️ Architecture & File Structure

```text
Credit Scoring Model/
│
├── data/
│   ├── generate_data.py          # Data generator modeling standard credit risk
│   └── credit_data.csv           # Generated raw dataset (5,000 customers)
│
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py     # Custom robust preprocessing & feature pipeline
│   ├── model_training.py          # Hyperparameter tuning (GridSearchCV) & training
│   └── utils.py                  # Evaluation metrics & Plotly visualizers
│
├── app/
│   └── dashboard.py              # Sleek Streamlit interactive app
│
├── models/
│   ├── feature_pipeline.joblib    # Pre-fitted feature engineering pipeline
│   ├── logistic_regression.joblib# Tuned Logistic Regression model binary
│   ├── decision_tree.joblib      # Tuned Decision Tree model binary
│   ├── random_forest.joblib      # Tuned Random Forest model binary
│   └── model_performance_summary.json # Compiled comparative test metrics
│
├── requirements.txt              # Project packages
└── README.md                     # High-quality documentation
```

---

## 🚀 Execution & Setup Guide

### 1. Installation
Install all required libraries in your Python environment:
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
Run the data generator to construct a highly realistic synthetic financial dataset:
```bash
python data/generate_data.py
```
This generates a 5,000-record dataset inside `data/credit_data.csv` modeling realistic income distribution, credit limit, missed payments, savings, and ground-truth credit risk labels.

### 3. Run Preprocessing & Model Training
Execute the training pipeline to fit the feature engineering scaler, run Grid Search cross-validation across three classifiers (Logistic Regression, Decision Trees, and Random Forests), select optimal parameters, and save pre-trained models:
```bash
python src/model_training.py
```
This will compile validation metrics and serialize all model binaries to the `models/` directory.

### 4. Launch the AI Dashboard
Start the premium Streamlit interactive web application:
```bash
streamlit run app/dashboard.py
```

---

## 🧠 Machine Learning Details

### Feature Engineering Pipeline (`src/feature_engineering.py`)
Computes advanced predictive financial indicators:
- **Debt-to-Income (DTI) Ratio**: Ratio of outstanding debt to annual income.
- **Credit Card Utilization**: Active credit card balance relative to credit card limit.
- **Savings-to-Income Ratio**: Active liquid savings normalized by annual income.
- **Savings-to-Debt Ratio**: Mitigating assets compared to outstanding liabilities.
- **Payment Delinquency Ratio**: Weight of missed payments over the length of credit history.
- **Income per Age**: Affluence metric.

### Model Classifiers (`src/model_training.py`)
Compares three distinct classification models with optimized hyperparameters:
1. **Logistic Regression**: Linear baseline emphasizing high interpretability.
2. **Decision Tree Classifier**: Captures non-linear feature splits and is explainable.
3. **Random Forest Classifier**: Ensemble bootstrap aggregator achieving maximum robustness and accuracy.

---

## 🛡️ Interactive Dashboard Features
- **🎯 Credit Risk Calculator**: Inputs custom profile features (age, income, limit, savings, missed payments) and uses the pre-trained ML models to calculate real-time **Credit Scores (300-850)**, risk grades, and list **actionable financial recommendations** tailored to the input data.
- **📊 Business Data Explorer**: Dynamic distribution histograms, correlation matrices, and scatter plots using Plotly.
- **⚙️ Machine Learning Diagnostics**: ROC Curves, Confusion Matrices, feature importance charts, and quantitative benchmark tables.
