# Customer Churn Prediction & Retention Intelligence
<img width="1908" height="912" alt="churn1" src="https://github.com/user-attachments/assets/7e8de2f1-6e1c-478f-9702-f51c1dca2d23" />  <img width="1911" height="912" alt="churn4" src="https://github.com/user-attachments/assets/e9ddf403-6ee8-4c94-b211-3eb6b80acf35" />

## Overview

An end-to-end Data Science and Machine Learning project that predicts customer churn in the telecommunications industry.

The project uses machine learning to identify customers who are likely to discontinue their services. It also applies explainable AI techniques to understand the factors influencing churn predictions.

An interactive Streamlit application allows users to enter customer information and receive churn risk predictions.

## Objectives

- Explore and analyze customer behavior.
- Identify factors associated with customer churn.
- Develop and compare multiple machine learning classification models.
- Optimize model hyperparameters and classification thresholds.
- Evaluate model performance using appropriate classification metrics.
- Interpret model predictions using SHAP explainability.
- Develop an interactive application for customer churn prediction.

## Dataset

**IBM Telco Customer Churn Dataset**

- 7,043 customer records.
- 21 original columns.
- Customer demographics, services, contracts, billing information, and churn status.

Dataset source: [Kaggle – Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Exploratory Data Analysis

The analysis investigated:

- Overall customer churn distribution.
- Contract types and churn rates.
- Customer tenure and churn behavior.
- Monthly and total charges.
- Payment methods.
- Internet service types.
- Additional services, including online security and technical support.

Some important findings:

- Month-to-month customers had a churn rate of approximately 42.71%.
- Customers who churned had an average tenure of approximately 18 months.
- Electronic check customers had a churn rate of approximately 45.29%.
- Customers without online security or technical support showed higher churn rates.

## Data Preprocessing

- Investigated missing values and data quality.
- Converted `TotalCharges` into numeric format.
- Handled 11 blank `TotalCharges` entries.
- Removed non-predictive customer identifiers.
- Applied One-Hot Encoding to categorical features.
- Used preprocessing pipelines to reduce data leakage during model development.
- Applied stratified train-test splitting.

## Machine Learning Models

The following classification models were investigated:

- Logistic Regression
- Random Forest
- Decision Tree
- XGBoost

Hyperparameter tuning was performed using GridSearchCV and stratified cross-validation.

XGBoost achieved the strongest cross-validation ROC-AUC score among the compared models.

## Final Model Performance

**Selected model: Tuned XGBoost**

Classification threshold: **0.35**

| Metric | Final Test Result |
|---|---:|
| Accuracy | 78.07% |
| Precision | 57.02% |
| Recall | 70.59% |
| F1-score | 63.08% |
| ROC-AUC | 84.52% |

Confusion matrix:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 836 | 199 |
| Actual Churn | 110 | 264 |

The model correctly identified 264 out of 374 actual churn customers in the final evaluation.

**Evaluation note:** The final evaluation used an additional stratified split with a different random seed. However, the dataset had already been used during earlier model development, so this should not be interpreted as a completely untouched independent test set.

## Model Explainability

SHAP (SHapley Additive exPlanations) was used to interpret the final XGBoost model.

The analysis identified influential features including:

1. Contract type (month-to-month).
2. Customer tenure.
3. Internet service (fiber optic).
4. Monthly charges.
5. Online security.
6. Technical support.
7. Payment method.

Both global feature importance and individual customer explanations were explored.

These findings describe model associations, not causal relationships.

## Interactive Application

The project includes a Streamlit application with:

- Customer information input fields.
- Service and subscription details.
- Contract and billing information.
- Predicted churn probability.
- Churn / No Churn classification.
- Visual prediction results.

The application uses the saved XGBoost pipeline and the selected 0.35 classification threshold.

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Streamlit

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── customer_churn_model.ipynb
│
├── models/
│   └── customer_churn_pipeline.pkl
│
├── src/
│   └── app.py
│
├── reports/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run src/app.py
```

Ensure the dataset and saved model artifact are available in their expected locations.

## Project Status

- [x] Exploratory Data Analysis
- [x] Data cleaning and preprocessing
- [x] Feature encoding
- [x] Machine learning model development
- [x] Model comparison
- [x] Hyperparameter tuning
- [x] Classification threshold optimization
- [x] Final model evaluation
- [x] SHAP explainability
- [x] Model serialization and verification
- [x] Streamlit application development
- [x] Local application testing
- [ ] GitHub publication
- [ ] Public deployment


---

Developed as a Data Science portfolio project.
