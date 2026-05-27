# Credit Wise Loan System

> A supervised machine learning pipeline that predicts loan approval decisions based on applicant demographics, financial history, and credit behaviour — comparing Logistic Regression, KNN, and Naive Bayes classifiers.

---

## Overview

Credit Wise Loan System processes real-world loan application data to build a reliable binary classifier that predicts whether a loan should be approved or rejected. The project emphasises both model accuracy and financial risk awareness — evaluating models on Precision (avoiding bad loan approvals) and Recall (not missing creditworthy applicants).

---

## Project Pipeline

```
Raw Data → Cleaning → EDA → Encoding → Correlation Analysis → Train/Test Split → Scaling → Model Training → Evaluation → Feature Engineering → Re-evaluation
```

---

## Dataset

**File:** `loan_approval_data.csv`

- **Size:** ~1000 samples, 20 features + 1 target
- **Target column:** `Loan_Approved` (Yes / No)

Key features:

| Feature | Type | Description |
|---|---|---|
| `Applicant_Income` | Numerical | Primary applicant's income |
| `Coapplicant_Income` | Numerical | Co-applicant's income |
| `Credit_Score` | Numerical | Applicant's credit score |
| `DTI_Ratio` | Numerical | Debt-to-income ratio |
| `Loan_Amount` | Numerical | Requested loan amount |
| `Savings` | Numerical | Savings held by applicant |
| `Age` | Numerical | Applicant age |
| `Gender` | Categorical | Applicant gender |
| `Education_Level` | Categorical | Highest education level |
| `Employment_Status` | Categorical | Employment type |
| `Marital_Status` | Categorical | Marital status |
| `Loan_Purpose` | Categorical | Purpose of the loan |
| `Property_Area` | Categorical | Urban / Semi-urban / Rural |
| `Employer_Category` | Categorical | Type of employer |

---

## Steps

### 1. Data Cleaning — Handling Missing Values
- Identified numerical and categorical columns separately
- Filled missing **numerical** values using `SimpleImputer` with `mean` strategy
- Filled missing **categorical** values using `SimpleImputer` with `most_frequent` strategy
- Dropped irrelevant columns: `Applicant_ID` and `Unnamed: 0`

### 2. EDA — Exploratory Data Analysis
- **Class balance check** — Pie chart showing approved vs. rejected loan ratio
- **Categorical distributions** — Bar charts for Gender, Education Level, Employment Status, Marital Status, Loan Purpose, Property Area, and Employer Category
- **Income distributions** — Histograms for `Applicant_Income` and `Coapplicant_Income`
- **Outlier detection** — Box plots for key numerical features (`Income`, `Credit_Score`, `DTI_Ratio`, `Savings`, `Age`, `Loan_Amount`) split by loan approval outcome
- **Target relationship** — Histplot of `Credit_Score` and `Applicant_Income` vs. `Loan_Approved` (dodge layout)

### 3. Encoding
Two encoding strategies applied:

| Column | Encoding | Reason |
|---|---|---|
| `Education_Level` | Label Encoding | Ordinal relationship (UG < G < PG) |
| `Loan_Approved` | Label Encoding | Binary target column |
| `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category` | One-Hot Encoding (drop first) | Nominal categories |

### 4. Correlation Heatmap
- Computed correlation matrix for all numerical features
- Sorted feature correlations with `Loan_Approved` to identify the most influential predictors
- Key findings: `Credit_Score` shows strong positive correlation; `DTI_Ratio` shows strong negative correlation

### 5. Train-Test Split
- Split data 80/20 using `train_test_split` with `random_state=42`

### 6. Feature Scaling
- Applied `StandardScaler` on both train and test sets
- `fit_transform` on training data; `transform` only on test data (prevents data leakage)

### 7. Model Training & Evaluation
Three classifiers trained and evaluated:

#### Logistic Regression
- Baseline linear classifier
- Evaluated on Precision, Recall, F1 Score, Accuracy, and Confusion Matrix

#### K-Nearest Neighbours (KNN)
- `n_neighbors = 5`
- Performed below Logistic Regression due to feature sparsity at high dimensionality

#### Naive Bayes (Gaussian)
- Outperformed both other models on Precision and Recall
- **Selected as the best model** based on financial risk criteria

### 8. Feature Engineering (Model Improvement)
To amplify the impact of the two most correlated features:

```python
df["Credit_Score_sq"]  = df["Credit_Score"] ** 2
df["DTI_Ratio_sq"]     = df["DTI_Ratio"] ** 2
```

- Polynomial features added for `Credit_Score` and `DTI_Ratio`
- Original columns dropped to avoid multicollinearity
- All three models re-trained and re-evaluated with the enhanced feature set

---

## Evaluation Metrics

| Metric | What it Measures | Why it Matters Here |
|---|---|---|
| **Precision** | Of all approved loans, how many were truly safe? | Avoids approving bad loans (financial loss) |
| **Recall** | Of all eligible applicants, how many were approved? | Avoids rejecting good customers (missed revenue) |
| **F1 Score** | Balance between Precision and Recall | Overall model reliability |
| **Accuracy** | Overall correct predictions | General benchmark |

---

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## Usage

1. Place `loan_approval_data.csv` in the same directory as the notebook.
2. Open `Credit_wise_loan_system.ipynb` in Jupyter Notebook or JupyterLab.
3. Run all cells top to bottom.

---

## Results Summary

| Model | Notes |
|---|---|
| Logistic Regression | Solid baseline; good accuracy |
| KNN (k=5) | Underperforms due to high-dimensional sparse data |
| **Naive Bayes** | **Best performer** — highest Precision and Recall |

After feature engineering (polynomial Credit Score and DTI Ratio), Naive Bayes retained its lead as the most reliable model for loan approval prediction.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` / `numpy` | Data loading and manipulation |
| `matplotlib` / `seaborn` | EDA and visualisation |
| `scikit-learn` | Imputation, encoding, scaling, modelling, metrics |

---

## Author

Credit Wise Loan System — Loan Approval Prediction Project
