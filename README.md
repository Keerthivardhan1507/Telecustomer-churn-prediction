# Telecom customer churn

The Streamlit app scores a single telecom plan using the saved logistic regression pipeline. No retraining is required.

## Run locally

Use Python 3.12 in a virtual environment. From the repository root run

```sh
python -m pip install -r requirements.txt

python -m streamlit run app.py
```

## Streamlit Community Cloud

After pushing the app branch, select Keerthivardhan1507/Telecustomer-churn-prediction, the branch containing these changes, and app.py. The app uses artifacts/churn.json for portable inference with no training libraries.

## Results on the saved test split

Of 1,409 customers, 373 churned. Precision measures how often a churn flag was correct. Recall measures how many churners were flagged.

| Setting | Threshold | Accuracy | Precision | Recall | False alarms | Missed churners |
|---|---:|---:|---:|---:|---:|---:|
| Original gradient boosting | 50% | 73.8% | 50.3% | 80.4% | 296 | 73 |
| Previous logistic regression | 39% | 79.8% | 60.3% | 68.9% | 169 | 116 |
| Balanced (default) | 38% | 80.6% | 61.6% | 71.0% | 165 | 108 |
| Catch more churners | 30% | 77.9% | 55.9% | 78.6% | 231 | 80 |
| Fewer false alarms | 50% | 81.4% | 68.3% | 55.5% | 96 | 166 |

These results use the same historical split used to evaluate earlier models. Validate on fresh customers before making business decisions. Scores are estimates and calibration has not been independently validated.

## Retrain

For training and tests use Python 3.12 and install requirements-training.txt. Run `python -m src.pipeline.train_pipeline` from the repository root to replace artifacts/churn.pkl and artifacts/churn.json. Run `python -m unittest -v test_app` to verify score parity. Restart Streamlit after retraining. Update regression expectations if you change the data or modeling choices.

The script uses five stratified folds of artifacts/train.csv to compare logistic regression with and without log(1 + tenure). Each fold fits its own scaling and encoding. The extra tenure term improved out-of-fold average precision from 64.46% to 66.18%. The script selects by average precision, then chooses the highest whole-percent cutoff achieving at least 66% out-of-fold churn recall. This floor is a design choice. The selected model uses 14 inputs, excluding customer ID, demographic fields and total charges. It fits the original class distribution without oversampling. The script evaluates artifacts/test.csv only after saving the selected model.

The older modules under src/components and the separate model.pkl and preprocessor.pkl are retained for reference. requirements-training.txt includes additional packages for those legacy experiments.
