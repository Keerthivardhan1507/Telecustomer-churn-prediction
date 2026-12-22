# Telecom customer churn prediction

**[Try the live Streamlit app](https://keerthi-telecom-churn.streamlit.app/)**

Enter a customer's tenure, monthly charges, billing details and services to estimate churn risk. Change the outreach priority to see how the decision threshold affects the prediction while the score stays the same.

## Model performance

The default **Balanced** setting flagged 265 of the 373 customers who churned in the [1,409-customer test split](artifacts/test.csv). Of the 430 customers flagged, 165 stayed. The churn-class F1 score was **66.00%**.

| Outreach priority | Threshold | Accuracy | Precision | Recall | False alarms | Missed churners |
|---|---:|---:|---:|---:|---:|---:|
| **Balanced (default)** | **38%** | **80.62%** | **61.63%** | **71.05%** | **165** | **108** |
| Catch more churners | 30% | 77.93% | 55.92% | 78.55% | 231 | 80 |
| Fewer false alarms | 50% | 81.41% | 68.32% | 55.50% | 96 | 166 |

Precision measures how many flagged customers churned. Recall measures how many actual churners the model flagged. Compared with the original gradient boosting model, the default setting raised accuracy from 73.81% and precision from 50.34%, while recall fell from 80.43%.

These models were evaluated on the same historical split. Validate on fresh customer data before using the scores for outreach. Probability calibration has not been independently verified.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit Community Cloud serves [app.py](app.py) from the `codex/streamlit-app` branch. The app reads the fitted logistic regression coefficients and preprocessing parameters from [artifacts/churn.json](artifacts/churn.json). No retraining is required.

## Retrain

For training and tests use Python 3.12 and install requirements-training.txt. Run `python -m src.pipeline.train_pipeline` from the repository root to replace artifacts/churn.pkl and artifacts/churn.json. Run `python -m unittest -v test_app` to verify score parity. Restart Streamlit after retraining. Update regression expectations if you change the data or modeling choices.

The script uses five stratified folds of artifacts/train.csv to compare logistic regression with and without log(1 + tenure). Each fold fits its own scaling and encoding. The extra tenure term improved out-of-fold average precision from 64.46% to 66.18%. The script selects by average precision, then chooses the highest whole-percent cutoff achieving at least 66% out-of-fold churn recall. This floor is a design choice. The selected model uses 14 inputs, excluding customer ID, demographic fields and total charges. It fits the original class distribution without oversampling. The script evaluates artifacts/test.csv only after saving the selected model.

The older modules under src/components and the separate model.pkl and preprocessor.pkl are retained for reference. requirements-training.txt includes additional packages for those legacy experiments.
