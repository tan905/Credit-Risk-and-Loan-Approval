# Credit-Risk-and-Loan-Approval
CREDORA FINANCE, Data and Analytics — Risk Engineering. Credora Finance is a retail lending business that offers personal, home, auto, education, business and gold loans across 20 cities in India. 

An end-to-end data engineering, machine learning, and business intelligence platform built for **Credora Finance** (Data & Analytics — Risk Engineering). This decision-support system unifies customer demographics, credit-bureau records, loan applications, and account transaction behavior into a governed relational database, predicts loan default probabilities prior to disbursal, assigns a standardized **0–100 risk score**, and surfaces portfolio health through an interactive BI dashboard.

---
## 1. Business Context & Problem Statement

Credora Finance operates a retail lending book offering **Personal, Home, Auto, Education, Business, and Gold loans** across **20 cities in 13 states** in India. Historically, underwriting decisions relied heavily on a single credit bureau score and manual officer judgment, creating four core operational bottlenecks:

* **Fragmented Data:** Customer demographics, bureau snapshots, application history, and transaction activity resided in disconnected silos with no unified borrower view at decision time.
* **Inconsistent Underwriting:** Reliance on a single score and manual judgment caused decision variance across underwriters with limited post-hoc auditability.
* **Lack of Forward-Looking Risk Quantification:** The business could track historical defaults but lacked an application-level **Probability of Default ($P(\text{default})$)** to price risk, set exposure limits, or triage borderline applicants prior to disbursal.
* **No Portfolio Early-Warning System:** Leadership lacked live visibility into approval trends, default concentrations, risk-mix shifts, and deteriorating borrower accounts.

This platform resolves all four gaps by consolidating the data foundation, scoring applicant risk reproducibly, explaining key drivers of default, and centralizing portfolio monitoring.

---

## 2. Key Portfolio Metrics

The platform is built on a retail lending dataset covering applications submitted between **July 2022 and June 2024**, paired with six months of recent account transaction history:

| Portfolio Metric | Value |
| :--- | :--- |
| **Total Customers** | 5,000 |
| **Credit-Bureau Records** | 5,000 (1:1 snapshot per customer) |
| **Total Loan Applications** | 7,500 (Jul 2022 – Jun 2024) |
| **Approved & Disbursed Loans** | 3,403 |
| **Approval Rate (Decided Apps)** | 46.4% |
| **Observed Default Rate (Disbursed)** | 23.4% |
| **Total Disbursed Value** | ≈ ₹441 Crore |
| **Account Transactions** | 40,079 (most recent 6 months) |
| **Geographic Footprint** | 20 cities across 13 Indian states |

---

## 3. Objectives & Scope

### Primary Objectives
1. **Governed Relational Foundation:** Consolidate `customers`, `credit_history`, `loan_applications`, and `transactions` into a normalized relational database with enforced primary keys, foreign keys, check constraints, and analytical indexes.
2. **Pre-Disbursal Default Prediction:** Train and evaluate binary classification models estimating $P(\text{default})$ for every loan application prior to disbursal.
3. **Standardized Risk Scoring Engine:** Convert model probabilities into an intuitive **0–100 Risk Score** and segment customers into **Low**, **Medium**, and **High** risk tiers.
4. **Interactive BI Dashboard:** Deliver an executive and operational dashboard tracking approval rates, default rates, risk distribution, credit score trends, geography, monthly volumes, and a filterable high-risk watchlist.

-- 

## 🔍 Overview

Credora Finance requires a scalable credit-risk assessment system capable of ingesting multi-source customer data, validating relational integrity, engineering behavioral features, and generating calibrated default risk scores (`0–100`).

### Key Capabilities
- **Normalized Relational Data Layer:** Enforces primary/foreign keys, `CHECK` constraints, and cascading integrity across customers, credit bureau histories, loan applications, and account transactions.
- **Automated Feature Engineering:** Aggregates customer-level transaction behavior and joins demographic, bureau, and application signals without data leakage.
- **Multi-Model Training & Selection:** Evaluates **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** using 5-fold stratified cross-validation.
- **Customer-Level Risk Scoring:** Translates application-level default probabilities into standardized `0–100` risk scores and risk tiers (`Low`, `Medium`, `High`).

---
## 🗄️ SQL Database Architecture & Analytics (`sql/credit_risk_platform.sql`)

The project includes a normalized relational database layer (`credora_risk`) designed to store customer demographics, credit bureau records, loan applications, account transactions, and downstream ML risk scores while enforcing strict data integrity.
--
<table>
  <tr>
    <td width="50%" align="center">
      <img width="1366" height="768" alt="Screenshot (123)" src="https://github.com/user-attachments/assets/74081732-b31f-4e34-ac6c-9da05cd92f4d" />
    </td>
    <td width="50%" align="center">
<img width="1366" height="768" alt="Screenshot (120)" src="https://github.com/user-attachments/assets/834ceead-b063-474c-ae53-ea0fcce68f3d" />

  </td>
  </tr>
--

### 1. Entity-Relationship (ER) Schema

The schema uses a single normalized parent-child structure with `customers` as the root entity:

```text
                        ┌──────────────────┐
                        │    customers     │  (PK: customer_id)
                        └────────┬─────────┘
             1:1 ┌───────────────┼────────────────┐ 1:N
  ┌──────────────▼─────┐  ┌──────▼───────────┐  ┌─▼──────────────────┐
  │   credit_history   │  │ loan_applications│  │    transactions    │
  │ PK: credit_id      │  │ PK: application_id│ │ PK: transaction_id │
  │ FK: customer_id    │  │ FK: customer_id  │  │ FK: customer_id    │
  └────────────────────┘  │ ★ loan_default   │  └────────────────────┘
                          └──────────────────┘  ★ = ML Target
```

## 📊 Business Intelligence & Risk Analytics Dashboard (`dashboard/`)

To translate raw portfolio data and machine learning predictions into executive insights, the platform connects directly to the normalized `credora_risk` database (and `outputs/scored_customers.csv`) to power an interactive **Credit Risk & Portfolio Analytics Dashboard**.

###  Dashboard Architecture & Data Model

The dashboard follows a **Star Schema** data model built on top of the relational database tables:
- **Core Dimension Table:** `customers` (`customer_id` as the central join key)
- **Fact & Enrichment Tables:** `loan_applications`, `credit_history`, `transactions`, and `scored_customers`
- **Custom Analytical Measures:** Dynamic calculations for portfolio default rate, approval conversion rate, risk tier concentration, and total credit exposure at risk.

---

###  Dashboard Pages & Visual Breakdown

| **1. Executive Portfolio Overview** | High-level lending health & credit exposure | Total Customers (`5,000`), Total Applications (`7,500`), Approval Rate, Overall Default Rate, Total Disbursed Volume, and Monthly Application Trends |
| **2. Credit Bureau & Borrower Profiling** | Demographic & creditworthiness distribution | Credit Score Band distribution (`300–900`), Credit Utilization Ratio vs. Default Rate, Income Bracket breakdown, and Employment/KYC status filters |
| **3. ML Risk Scoring & Segmentation** | Model risk tiers & probability calibration | Customer distribution across **Low Risk (`0–33`)**, **Medium Risk (`34–66`)**, and **High Risk (`67–100`)**, Risk Score histogram, and Champion Model (`Logistic Regression`) performance summary |
| **4. High-Risk Watchlist & Action Center** | Operational underwriting & intervention | Drill-down table of `High Risk` borrowers (`risk_score >= 67`), transaction outflow/inflow behavior, and top empirical default drivers |

---

### Key Interactive Features
- **Cross-Filtering & Slicers:** Filter any page dynamically by **Risk Category** (`Low`, `Medium`, `High`), **Approval Status** (`Approved`, `Rejected`, `Under Review`), **Employment Type**, **City/State**, and **Application Date**.
- **Risk Watchlist Drill-Through:** Select any risk segment or credit score band to inspect individual applicant records, transaction activity, and predicted `default_probability`.
- **Automated Refresh Ready:** Designed to update seamlessly whenever `src/risk_score.py` refreshes `outputs/scored_customers.csv` or the `scored_customers` SQL table.

<table>
  <tr>
    <td width="50%" align="center">
      <b>Page 1: Filters </b><br/>
      <img width="1366" height="768" alt="Screenshot (115)" src="https://github.com/user-attachments/assets/e2a9ce30-bfaa-4ef6-b7b0-2e9d1707caec" />
    </td>
    <td width="50%" align="center">
      <b>Page 2: Executive Summary </b><br/>
<img width="1366" height="768" alt="Screenshot (116)" src="https://github.com/user-attachments/assets/383bc1a0-5b12-4195-9a4f-e9c07f23ab2f" />

  </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>Page 3: Executive Summary </b><br/>
<img width="1366" height="768" alt="Screenshot (117)" src="https://github.com/user-attachments/assets/af186ae1-0c4b-4ee1-959c-dd0cbb9ce280" />
    </td>
    <td width="50%" align="center">
      <b>Page 4: ID's under high risk </b><br/>
      <img width="1366" height="768" alt="Screenshot (118)" src="https://github.com/user-attachments/assets/75a28f2e-73ac-44fd-a20f-ff0c4eb4609a" />
    </td>
  </tr>
--

## 🗂️ Project Folder Structure

```text
credit-risk-loan-analytics/
├── datasets/                      # Raw input CSV datasets
│   ├── customers.csv
│   ├── credit_history.csv
│   ├── loan_applications.csv
│   └── transactions.csv
├── sql/
│   └── credit_risk_platform.sql   # Normalized DDL schema, constraints, indexes, CSV loaders & 10 analytical queries
├── notebooks/                     # Interactive exploration, prototyping & validation notebooks
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_risk_scoring.ipynb
├── src/                           # Modular production Python pipeline
│   ├── data_load.py               # CSV ingestion, PK/FK integrity checks & database loading
│   ├── features.py                # Demographic, bureau, application & customer-level transaction aggregations
│   ├── train.py                   # Stratified split, 5-fold CV, hyperparameter tuning & model serialization
│   └── risk_score.py              # Batch probability inference, 0–100 risk scoring & risk tier categorization
├── models/                        # Trained model artifacts & governance documentation
│   ├── default_model.pkl          # Serialized champion classification model (Logistic Regression)
│   └── model_card.md              # Model architecture, benchmark metrics, limitations & usage notes
├── dashboard/                     # Interactive Business Intelligence & risk monitoring layer
│   └── credit_risk_dashboard.pbix # Portfolio KPIs, credit bureau profiling & high-risk watchlist
├── documentation/                 # Project specifications & metadata reference
│   ├── PRD.docx                   # Product Requirements Document
│   └── data_dictionary.md         # Table-by-table schema & column definitions
├── outputs/                       # Generated inference deliverables
│   └── scored_customers.csv       # Final customer-level risk predictions (3,904 applicants)
├── requirements.txt               # Python package dependencies
└── README.md                      # Project overview, setup & execution guide
```
## 📊 Results & Key Findings

The **Credora Finance Credit Risk & Loan Default Prediction Platform** was evaluated across data engineering, relational database governance, machine learning modeling, customer-level risk scoring, and business intelligence reporting.

### 1. Data Engineering & Scoring Execution Summary

| Pipeline Stage | Deliverable | Actual Outcome | Status |
| :--- | :--- | :--- | :---: |
| **Relational Schema & Integrity** | `sql/credit_risk_platform.sql` | Normalized 5-table schema (`customers` parent + 4 child tables) with `CHECK` constraints, `ON DELETE CASCADE`, B-Tree indexes, and `0` orphan keys | Completed |
| **Feature Engineering** | `src/features.py` | Leak-free customer-level aggregation of `transactions` joined with `customers`, `credit_history`, and `loan_applications` | Completed |
| **Application-Level Scoring** | `src/risk_score.py` | `7,500 / 7,500` historical loan applications scored with calibrated default probabilities | Completed |
| **Customer-Level Risk Output** | `outputs/scored_customers.csv` & SQL table | `3,904` unique loan applicants scored (`0` duplicate IDs) into `Low` (`0–33`), `Medium` (`34–66`), and `High` (`67–100`) risk tiers | Completed |
| **SQL & BI Analytics** | 10 SQL Queries + `dashboard/credit_risk_dashboard.pbix` | Portfolio default rates, approval trends, credit bureau profiling, and interactive high-risk borrower watchlist | Completed |

### 2. Machine Learning Benchmark Results

Four candidate classifiers (**Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost**) were evaluated using a stratified train/test split and 5-fold cross-validation.
