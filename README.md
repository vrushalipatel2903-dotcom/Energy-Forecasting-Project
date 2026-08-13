# Household Appliance Energy Forecasting: A Comparative Analysis

**Author:** Vrushali Patel
**Program:** MSc Data Science, University of Hertfordshire  

## Project Overview
This project conducts a comparative analysis of time-series forecasting methodologies to predict household appliance energy consumption over a 24-hour horizon. Utilizing the Appliances Energy Prediction dataset from the UCI Machine Learning Repository, the study evaluates the performance of increasingly complex modeling techniques against standard baseline heuristics.

The models evaluated in this pipeline include:
* **Classical Statistical Modeling:** SARIMA (Seasonal Autoregressive Integrated Moving Average)
* **Feature-Based Machine Learning:** XGBoost (Gradient Boosted Trees)
* **Zero-Shot Foundation Model:** Amazon Chronos (Chronos-T5-Tiny)

## Repository Structure
```text
Energy_Forecasting_Project/
├── .pytest_cache/
├── .venv/
├── data/
│   └── processed/
│       ├── energydata_features.csv
│       ├── energydata_hourly.csv
│       └── model_comparison_benchmarks.csv
├── notebooks/
│   ├── 02_Benchmark_Models.ipynb
│   ├── 03_eda_and_sarima.py
│   ├── 04_feature_engineering.py
│   ├── 05_xgboost_model.py
│   └── 06_chronos_model.py
├── outputs/
│   ├── figures/
│   ├── forecasts/
│   │   └── all_forecasts.csv
│   └── metrics/
│       └── model_comparison.csv
├── scripts/
│   └── run_pipeline.py
├── tests/
│   ├── __pycache__/
│   │   ├── test_evaluation.cpython-312-pyte...
│   │   └── test_features.cpython-312-pytest...
│   ├── test_evaluation.py
│   └── test_features.py
├── README.md
└── requirements.txt

Setup and Installation
Ensure Python 3.9+ is installed.
Create and activate a virtual environment.
Install the required dependencies:
pip install -r requirements.txt

Execution
The project is divided into modular scripts located in the notebooks/ directory. Run them in the following order to replicate the study:

Data Preprocessing: Cleans, resamples, and engineers temporal/lag features. python notebooks/01_data_preprocessing.py

Foundation Model Evaluation: Generates zero-shot predictions using Chronos. python notebooks/02_chronos_model.py

Statistical & ML Evaluation: Executes EDA, stationarity testing, SARIMA grid search, and final metric generation. python notebooks/03_eda_and_sarima.py

Key Findings
The SARIMA model proved to be the most effective methodology for this specific 24-hour forecasting task, achieving the lowest overall error (RMSE: 200.27 Wh) and the best scaled performance (MASE: 0.627). It successfully captured the inherent 24-hour human behavioral seasonality without the severe under-prediction bias exhibited by the Chronos foundation model, and avoided the conditional forecasting data leakage limitations associated with the XGBoost exogenous feature set.SS