# Airtel Care and Retention Desk
### Build and Evaluate a Churn Model and a Grounded Care Assistant

## 1. Project Overview

The Airtel Care and Retention Desk is an end-to-end data analytics and machine learning capstone project focused on understanding customer churn and improving customer retention.

The project uses synthetic subscriber records, six months of data usage and customer support tickets to build a complete workflow covering data ingestion, data cleaning, relational database management, statistical analysis, churn prediction and a grounded customer-care assistant.

The central objective is to build and evaluate a working solution with measurable outcomes and documented trade-offs.

All data used in this project is synthetic. The project runs offline using the provided mock API and mock language-model stand-ins.

### Project Objectives

- Ingest and validate customer support ticket data.
- Clean and prepare subscriber, ticket and monthly usage datasets.
- Build a relational SQLite database and answer business questions using SQL.
- Perform statistical analysis to evaluate customer-care performance.
- Develop and evaluate a machine learning model for churn prediction.
- Build a grounded customer-care assistant with extraction validation, retrieval and guard rails.
- Develop a risk-aware priority queue to support customer retention decisions.

## 2. Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Database:** SQLite, DuckDB
- **Statistical Analysis:** SciPy
- **Machine Learning:** Scikit-learn, Imbalanced-learn
- **Data Visualization:** Matplotlib, Seaborn
- **Application:** Streamlit
- **Testing:** Pytest
- **Version Control:** Git and GitHub

## 3. Repository Structure

```text
airtel-care-retention-desk/
│
├── README.md
├── requirements.txt
├── .gitignore
├── pytest.ini
│
├── generate_data.py
├── mock_api.py
├── mock_llm.py
├── run_queries.py
│
├── part_a_ingest.py
├── schema_check.py
├── part_a_clean.py
│
├── schema.sql
├── build_db.py
├── queries.sql
├── part_b_reconcile.py
│
├── part_c_stats.py
├── charts.py
├── tests/
│   ├── test_charts.py
│   └── test_app.py
│
├── part_d_model.py
│
├── contract.py
├── part_e_extract.py
├── rag.py
├── guards.py
├── app.py
├── part_e_queue.py
│
├── data/
│   ├── raw_subscribers.csv
│   ├── plans.csv
│   ├── agents.csv
│   ├── monthly_usage.csv
│   ├── ticket_store.json
│   ├── kb_articles.csv
│   ├── kb_questions.csv
│   ├── guard_tests.csv
│   └── clean/
│       ├── subscribers.csv
│       ├── tickets.csv
│       └── monthly_usage.csv
│
└── outputs/
```

## 4. How to Run

The project is designed to run offline from the repository root.

### Environment Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Part A — Ingestion, Validation and Cleaning

```powershell
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
```

The data generator creates the synthetic input files. The ingestion script retrieves ticket data through the mock API. The cleaning script audits, validates and prepares the subscriber, ticket and monthly usage datasets.

### Part B — Relational Database and SQL Analysis

```powershell
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

The database script creates and populates the SQLite database, tests its constraints and records database counts. The query script executes the nine named SQL queries. The reconciliation script compares SQL results with pandas and DuckDB and records engine execution times.

### Part C — Statistical Analysis and Visualization

```powershell
python part_c_stats.py
pytest -q tests/test_charts.py
```

The statistical analysis script generates descriptive statistics, outlier reports, sampling comparisons, CLT results, hypothesis tests, confidence intervals and simulated error rates.

The chart module generates three visualizations: city-wise resolution time, resolution-time distribution and subscriber feature correlations. Automated tests verify the chart requirements.

### Part D — Churn Model and Threshold Optimization

```powershell
python part_d_model.py
```

The modelling script performs the train-test split, leakage detection, model comparison, imbalance handling, threshold optimization, coefficient analysis and out-of-fold churn scoring. It saves the results in the `outputs/` directory.

## 5. Part A — Ingest, Validate and Clean

### A-1. Audit Findings

Three audit findings could significantly distort the churn model if left unaddressed. First, 90 subscriber records have missing tenure values, which could weaken the model's ability to learn how customer lifetime relates to churn. Second, 60 records have missing monthly charges and another 8 have non-positive charges, potentially distorting the relationship between customer spending and churn. Third, 90 records have inconsistent total billing compared with tenure multiplied by monthly charges, which could introduce misleading financial information. These findings demonstrate why data validation, cleaning and explicit quality flags are necessary before modelling.

### A-2. Trade-off — Monthly Charges Imputation

I compared global mean, global median and plan-wise median imputation using a reproducible experiment on 200 hidden monthly charge values selected using `random.Random(7)`.

| Imputation Strategy | Mean Absolute Error (INR) |
|---|---:|
| Global Mean | 194.38 |
| Global Median | 187.15 |
| Plan-wise Median | 50.25 |

I selected plan-wise median imputation for `monthly_charges_inr` because it produced the lowest MAE of INR 50.25. Choosing global mean instead would increase the error by INR 144.13 per subscriber, while choosing global median would increase it by INR 136.90 per subscriber. Global imputation could be a better choice if plan categories were unavailable or individual plans had too few records to calculate reliable group-level medians.

## 6. Part B — Relational Layer and SQL Analysis

### B-1. Trade-off — Choosing an Engine for Large-Scale Queries

I compared SQLite, pandas and DuckDB using the measured execution times for Q07 (top subscribers per city) and Q08 (monthly usage trend).

| Query | SQLite (seconds) | pandas (seconds) | DuckDB (seconds) |
|---|---:|---:|---:|
| Q07 — Top per city | 0.031901 | 0.024449 | 0.031092 |
| Q08 — Usage trend | 0.092955 | 1.791776 | 0.089399 |

For Q07, pandas was fastest at 0.024449 seconds, while DuckDB took 0.031092 seconds. For Q08, DuckDB was fastest at 0.089399 seconds, compared with 0.092955 seconds for SQLite and 1.791776 seconds for pandas.

For a nightly analytical