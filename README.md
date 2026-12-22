# Telecom customer churn

The Streamlit app scores a single telecom plan using the saved gradient boosting classifier and preprocessing pipeline. No retraining is required.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_app
python -m streamlit run app.py
```

## Streamlit Community Cloud

After pushing the app branch, select Keerthivardhan1507/Telecustomer-churn-prediction, the branch containing these changes, and app.py. Choose Python 3.12 in advanced settings. Keep artifacts/model.pkl and artifacts/preprocessor.pkl together. Only load trusted pickle files.

## How to read the results

Scores above 50% predict churn. The training code uses SMOTE to rebalance classes. Treat scores as model outputs, not calibrated probabilities. The saved classifier correctly classified 1,040 of 1,409 rows in artifacts/test.csv (73.8%). Always predicting stay would correctly classify 1,036 (73.5%). The trainer uses this split to select the winner, so validate on fresh data before making retention decisions.

The saved selector keeps ten indicators. Contract, payment method, internet service, online security and tech support determine all ten. For other add-ons only the absence of internet matters. The form fills unused fields to satisfy the original transformer. test_app.py compares the simplified form against full records across the saved test split and exercises the Streamlit controls.

## Optional training

In a separate working copy install requirements-training.txt with pip and run `python -m src.components.data_ingestion` from the repository root. This runs a large grid search and overwrites the saved data, preprocessor and model. Keep the original pair backed up. After retraining, review selected features, update the form and regression expectations, and add any new classifier dependency to requirements.txt before deploying.
