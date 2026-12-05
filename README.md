# Customer Churn Intelligence Platform

An end-to-end Data Science and Machine Learning platform for historical customer analytics, purchase inactivity risk prediction, explainable AI, and customer retention prioritization.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--learn-orange)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Testing](https://img.shields.io/badge/Testing-Pytest-blue)

> **Project status:** Core machine learning, research evaluation, explainability, prediction API, interactive dashboard, and automated tests are implemented. Deployment and release preparation are ongoing.

## 1. Project Overview

Customer retention is an important business challenge. This project investigates whether historical purchasing behavior can identify customers at higher risk of future purchase inactivity.

The platform combines:

- Reproducible data preprocessing and feature engineering.
- Baseline and advanced machine learning experiments.
- Chronological model validation and held-out evaluation.
- Customer risk ranking under a fixed contact budget.
- SHAP-based model explainability.
- A FastAPI prediction service.
- An interactive Streamlit analytics dashboard.
- Automated software and machine learning tests.

**Target definition:** A customer is labeled inactive when no purchase is recorded during the following 90 days.

This is an inactivity proxy, not proof of permanent customer churn.

## 2. Dataset

The project uses the [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii).

The dataset contains historical transactions from a UK-based online retailer between December 2009 and December 2011.

### Historical Analytics

| Metric | Value |
| --- | ---: |
| Cleaned purchase lines | 805,549 |
| Unique purchasing customers | 5,878 |
| Historical revenue | 17,743,429.18 |
| Country and region entries | 41 |
| Observation start | 2009-12-01 |
| Observation end | 2011-12-09 |

Revenue is reported in the source dataset's currency units.

December 2011 is excluded from complete-month trend analysis because the observation period ends before the month is complete.

Raw and generated datasets are not distributed with the repository.

## 3. System Architecture

```mermaid
flowchart TD
    A[UCI Online Retail II Dataset] --> B[Data Cleaning]
    B --> C[Historical Analytics]
    B --> D[Customer Feature Engineering]
    D --> E[Chronological Dataset Splitting]
    E --> F[Model Training and Validation]
    F --> G[Frozen Random Forest Configuration]
    G --> H[Final Held-Out Evaluation]
    H --> I[Frozen Model Export]
    I --> J[FastAPI Prediction Service]
    I --> K[SHAP Explainability]
    C --> L[Streamlit Dashboard]
    J --> L
    K --> L
```

## 4. Technology Stack

| Component | Technology |
| --- | --- |
| Programming | Python 3.12 |
| Data Processing | Pandas, NumPy, OpenPyXL |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Plotly |
| Backend API | FastAPI, Uvicorn |
| Interactive Dashboard | Streamlit |
| Model Serialization | Joblib |
| Automated Testing | Pytest, HTTPX |
| Version Control | Git, GitHub |

## 5. Research Methodology

The project uses chronological customer snapshots rather than a random train-test split.

### Dataset Splitting

| Dataset | Snapshot dates |
| --- | --- |
| Training | June 2010, September 2010, December 2010, March 2011 |
| Validation | June 2011 |
| Final held-out test | September 2011 |

- Historical feature window: 180 days.
- Prediction horizon: 90 days.
- Number of model features: 15.
- Final training snapshots: 14,987.
- Held-out test snapshots: 2,772.

Customer identifiers, snapshot dates, and dataset split labels are excluded from model predictors.

Model selection and hyperparameter tuning were completed before the final held-out evaluation.

### Feature Engineering

The model uses historical behavioral features covering:

- Purchase frequency and monetary value.
- Purchase quantity and active purchasing days.
- Product diversity.
- Customer recency and observed tenure.
- Average order value.
- Recent 30-day and 90-day purchasing behavior.
- Recent spending share.
- Repeat purchasing behavior and purchase intervals.

The complete feature specification is available in the [frozen model configuration](configs/final_model.json).

## 6. Final Machine Learning Model

The selected model is a tuned Random Forest classifier.

| Parameter | Value |
| --- | --- |
| Estimator | RandomForestClassifier |
| Number of trees | 200 |
| Maximum depth | 6 |
| Minimum samples per leaf | 5 |
| Maximum features | sqrt |
| Random state | 42 |
| Parallel jobs | 4 |
| Classification threshold | 0.5 |
| Probability calibration | Disabled |

Sigmoid calibration was evaluated during validation but did not improve probability quality. The uncalibrated model was retained before final testing.

Model outputs should therefore be interpreted as uncalibrated inactivity risk scores rather than verified individual probabilities.

## 7. Final Held-Out Performance

The frozen model was evaluated on the September 2011 customer snapshot.

| Metric | Result |
| --- | ---: |
| ROC-AUC | 0.7361 |
| Average Precision | 0.5956 |
| Precision | 0.5365 |
| Recall | 0.8163 |
| F1-score | 0.6475 |
| Balanced Accuracy | 0.6800 |
| Brier Score | 0.2173 |

Held-out inactivity prevalence: **39.29%**.

### Confusion Matrix

| Actual / Predicted | Active | Inactive |
| --- | ---: | ---: |
| Actually Active | 915 | 768 |
| Actually Inactive | 200 | 889 |

The model demonstrates moderate discrimination and relatively high recall, with a substantial number of false-positive predictions.

See the [final held-out evaluation report](docs/final_test_results.md) for the complete research findings.

## 8. Business-Oriented Retention Ranking

The project evaluates customer prioritization under a fixed contact budget of 500 customers.

| Metric | Random Forest | Recency Baseline |
| --- | ---: | ---: |
| Captured inactive customers | 312 | 311 |
| Precision@500 | 0.6240 | 0.6220 |
| Recall@500 | 0.2865 | 0.2856 |
| Lift@500 | 1.5884 | 1.5833 |

Random Forest identified only one additional inactive customer compared with the recency baseline.

The held-out results do not demonstrate a meaningful operational ranking advantage over simple recency-based prioritization.

Risk ranking does not establish the causal effectiveness of retention campaigns.

## 9. Explainable AI

SHAP is used to investigate global feature importance and individual model predictions.

### Global Feature Importance

![SHAP Global Feature Importance](docs/figures/shap_global_importance.png)

Important historical behavioral features include:

- Active purchasing days.
- Purchase frequency.
- Average repeat purchase intervals.
- Repeat purchasing behavior.
- Monetary value.

### Local Prediction Explanation

![SHAP Local Prediction Explanation](docs/figures/shap_local_waterfall.png)

SHAP explanations describe contributions to model predictions. They do not establish causal relationships.

See the [SHAP research report](docs/shap_results.md) for additional details.

## 10. Interactive Dashboard

The Streamlit dashboard provides four main sections.

### Overview

- Project introduction.
- Model and research context.
- Platform navigation.

### Historical Analytics

- Historical revenue, customer, and purchase-line KPIs.
- Interactive monthly date-range selection.
- Selected-period revenue, invoices, purchase lines, and units.
- Monthly revenue trends.
- Monthly unique purchasing customers.
- Average invoice revenue analysis.
- Month-over-month revenue growth.
- Country-level revenue comparisons.
- Optional United Kingdom exclusion.
- Downloadable monthly and country-level CSV reports.

### Customer Risk Prediction

- Historical customer feature inputs.
- FastAPI-backed model inference.
- Inactivity risk score and classification output.

### Explainable AI

- Global SHAP feature importance.
- Local prediction explanations.
- Model interpretation and research limitations.

## 11. Prediction API

The FastAPI service exposes the following endpoints.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Service health information |
| GET | /model-info | Frozen model information |
| POST | /predict | Customer inactivity risk prediction |
| GET | /docs | Interactive Swagger API documentation |

Prediction inputs are validated before inference.

The prediction endpoint expects the 15 historical customer features defined by the frozen model configuration.

## 12. Repository Structure

```text
customer-churn-platform/
|-- app/
|   `-- dashboard.py
|-- configs/
|   `-- final_model.json
|-- data/
|   |-- raw/
|   `-- processed/
|-- docs/
|   `-- figures/
|-- models/
|-- scripts/
|-- src/
|   `-- churn_platform/
|       `-- api.py
|-- tests/
|-- .gitignore
|-- requirements.txt
`-- README.md
```

The data directories and serialized model are generated or supplied locally. They are not included in a normal repository clone.

## 13. Installation and Setup

The following instructions target Windows PowerShell and Python 3.12.

### Clone the Repository

```powershell
git clone https://github.com/balakrishnanpremnath/customer-churn-platform.git
cd customer-churn-platform
```

### Create the Python Environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Using the virtual environment's Python executable directly avoids requiring PowerShell activation-policy changes.

### Prepare the Dataset

Create the local data directories.

```powershell
New-Item -ItemType Directory -Force data/raw,data/processed
```

Download the Online Retail II dataset from the UCI Machine Learning Repository and place the original Excel workbook at:

```text
data/raw/online_retail_II.xlsx
```

### Generate Processed Data

Run the following commands from the repository root.

```powershell
.\.venv\Scripts\python.exe -m scripts.clean_data
.\.venv\Scripts\python.exe -m scripts.build_churn_dataset
.\.venv\Scripts\python.exe -m scripts.build_analytics
```

These scripts generate the cleaned purchase records, customer snapshot dataset, and historical analytics reports.

Stop and investigate if any command fails.

## 14. Frozen Model Reproducibility

The original model configuration, evaluation findings, and model metadata are retained in the repository.

- Configuration: `configs/final_model.json`
- Evaluation report: `docs/final_test_results.md`
- Model metadata: `models/final_random_forest_metadata.json`

The generated model and machine-readable final evaluation record are local artifacts.

### Restore Existing Research Artifacts

When an original trusted artifact backup is available, restore the following files:

```text
models/final_random_forest.joblib
data/processed/final_test_results.json
```

The model artifact must correspond to the frozen configuration and metadata.

Only load trusted Joblib artifacts.

### Regenerate the Frozen Model

Model regeneration requires the processed customer dataset and a matching machine-readable final evaluation record.

The export script verifies the dataset SHA-256 hash against the evaluation record and excludes held-out test rows from model training.

For independent research reproduction, use a separate clean working copy. Inspect the final evaluation command-line options with:

```powershell
.\.venv\Scripts\python.exe -m scripts.final_heldout_evaluation --help
```

For independent reproduction, first run the pre-evaluation checks:

```powershell
.\.venv\Scripts\python.exe -m scripts.final_heldout_evaluation --mode check
```

Only when the original machine-readable evaluation record is unavailable and independent verification is required, reproduce the frozen evaluation in the separate working copy:

```powershell
.\.venv\Scripts\python.exe -m scripts.final_heldout_evaluation --mode evaluate
```

Do not overwrite existing evaluation records or use held-out results for additional model selection or tuning.

The export script deliberately refuses to overwrite existing model or metadata files. A fresh clone already contains the tracked reference metadata.

In a separate reproduction copy with no existing model, preserve the reference metadata before exporting:

```powershell
Rename-Item models/final_random_forest_metadata.json final_random_forest_metadata.reference.json -ErrorAction Stop
```

Once the matching final evaluation record is available, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_frozen_model
```

Retain the reference metadata for comparison. Do not commit regenerated artifacts or replace the original research metadata without review.

Exact artifact hashes may depend on the software environment and serialization behavior.

Clean-environment reproducibility was verified on 2026-12-05 using a separate repository clone and virtual environment on Windows with Python 3.12.10.

- All eight SHA-256 artifact comparisons matched exactly.
- Seven artifacts were independently regenerated.
- FastAPI and all four Streamlit dashboard pages were operational.
- All 61 automated tests passed, with zero failures, zero skips, and two dependency deprecation warnings.
- Dependency integrity checks reported no broken requirements.

The original raw workbook was copied and verified, and the original held-out evaluation record was reused. The held-out evaluation was not repeated.

Cross-platform reproducibility has not yet been established.

See [Clean Environment Reproducibility Results](docs/reproducibility_results.md) for the complete verification report and limitations.

### Generate SHAP Explanations

```powershell
.\.venv\Scripts\python.exe -m scripts.explain_model
```

Expected explanation output:

```text
data/processed/shap_explanations.json
```

## 15. Run the Application

### Start FastAPI

Open a PowerShell terminal in the repository root.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.churn_platform.api:app --host 127.0.0.1 --port 8000
```

API endpoints:

- API: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- Health endpoint: http://127.0.0.1:8000/health

### Start Streamlit

Keep the API running and open a second PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Dashboard: http://localhost:8501

## 16. Automated Testing

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run individual application test suites:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py -q
```

The automated tests cover data cleaning, feature engineering, dataset construction, model experiments, calibration, uncertainty estimation, retention ranking, model freezing, SHAP, analytics, API validation, and dashboard behavior.

The most recent recorded full local regression run completed with **61 passing tests and one dependency deprecation warning**.

Some tests require locally generated datasets or model artifacts and may be skipped when these files are unavailable.

## 17. Research Limitations

- Purchase inactivity is a proxy for churn, not a permanent churn label.
- The final evaluation covers one historical test period.
- Customers can appear in multiple chronological snapshots.
- Model performance may change under temporal distribution shifts.
- The final risk scores are not calibrated probabilities.
- Random Forest provides almost identical Top-500 ranking performance to the recency baseline.
- SHAP explanations are not causal explanations.
- Retention intervention effectiveness has not been experimentally evaluated.
- Historical research results do not establish production performance.

The platform is intended for research, education, and portfolio demonstration.

## 18. Research Documentation

| Document | Description |
| --- | --- |
| [Project Charter](docs/project_charter.md) | Project objectives and research scope |
| [Baseline Results](docs/baseline_results.md) | Baseline model evaluation |
| [Advanced Model Results](docs/advanced_model_results.md) | Advanced model comparison |
| [Random Forest Tuning](docs/rf_tuning_results.md) | Hyperparameter optimization |
| [Bootstrap Results](docs/bootstrap_results.md) | Validation uncertainty analysis |
| [Calibration Results](docs/calibration_results.md) | Probability calibration experiment |
| [Retention Results](docs/retention_results.md) | Customer prioritization experiments |
| [Model Freeze Protocol](docs/model_freeze.md) | Frozen configuration and evaluation policy |
| [Final Test Results](docs/final_test_results.md) | Held-out performance and limitations |
| [SHAP Results](docs/shap_results.md) | Model explainability analysis |

## 19. Development Roadmap

- [x] Repository and development environment setup
- [x] Dataset inspection and cleaning
- [x] Exploratory data analysis
- [x] Customer feature engineering
- [x] Chronological dataset construction
- [x] Baseline and advanced model comparison
- [x] Hyperparameter optimization
- [x] Calibration and uncertainty analysis
- [x] Business-oriented retention evaluation
- [x] Final model freeze and held-out evaluation
- [x] Model export and SHAP explainability
- [x] FastAPI prediction service
- [x] Interactive Streamlit dashboard
- [x] Automated testing
- [x] Clean-environment reproducibility verification
- [ ] Deployment and release preparation

## 20. Data Privacy and Responsible Use

Raw customer transaction data, generated datasets, local environments, credentials, and serialized model artifacts should not be committed to the repository.

The project uses historical research data and should not be interpreted as a validated production customer retention system.

Users must comply with the original dataset's usage and attribution requirements.

## 21. Project Ownership

Developed by **Balakrishnan Premnath** as a hands-on Data Science, Machine Learning, and academic research portfolio project.

The project emphasizes reproducible experimentation, transparent evaluation, responsible model interpretation, and practical software engineering.
