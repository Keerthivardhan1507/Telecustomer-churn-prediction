# Telecom customer churn

The Streamlit app scores a single telecom plan using the saved logistic regression pipeline. No retraining is required.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_app
python -m streamlit run app.py
```

## Streamlit Community Cloud

After pushing the app branch, select Keerthivardhan1507/Telecustomer-churn-prediction, the branch containing these changes, and app.py. Choose Python 3.12 in advanced settings. The app loads artifacts/churn.pkl, which includes preprocessing and the selected threshold. Only load trusted model files.

## Results on the saved test split

Of 1,409 customers, 373 churned. Precision measures how often a churn flag was correct. Recall measures how many churners were flagged.

| Setting | Threshold | Accuracy | Precision | Recall | False alarms | Missed churners |
|---|---:|---:|---:|---:|---:|---:|
| Original gradient boosting | 50% | 73.8% | 50.3% | 80.4% | 296 | 73 |
| Balanced (default) | 39% | 79.8% | 60.3% | 68.9% | 169 | 116 |
| Catch more churners | 30% | 77.8% | 55.7% | 78.6% | 233 | 80 |
| Fewer false alarms | 50% | 82.1% | 68.7% | 59.5% | 101 | 151 |

These results use the same historical split used to evaluate earlier models. Validate on fresh customers before making business decisions. Scores are estimates and calibration has not been independently validated.

## Retrain

Run `python -m src.pipeline.train_pipeline` from the repository root to replace artifacts/churn.pkl. Restart Streamlit after retraining. Update regression expectations if you change the data or modeling choices.

The script uses five stratified folds of artifacts/train.csv to compare two feature sets and three regularization strengths. Each fold fits its own scaling and one-hot encoding. The default maximizes the sum of accuracy and churn precision subject to at least 65% out-of-fold recall. This recall floor is a design choice. The selected model uses 14 inputs, excluding customer ID, demographic fields and total charges. It fits the original class distribution without oversampling. The script evaluates artifacts/test.csv only after saving the selected model.

The older modules under src/components and the separate model.pkl and preprocessor.pkl are retained for reference. requirements-training.txt includes additional packages for those legacy experiments.
