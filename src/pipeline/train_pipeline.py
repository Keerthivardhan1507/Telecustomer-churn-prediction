from pathlib import Path

import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Contract", "InternetService", "OnlineSecurity", "TechSupport",
               "PaymentMethod", "PaperlessBilling", "PhoneService", "MultipleLines",
               "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]


def candidate(log_tenure):
    transform = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    if log_tenure:
        transform.transformers.append(("early_months", FunctionTransformer(np.log1p), ["tenure"]))
    return make_pipeline(transform, LogisticRegression(C=0.1, max_iter=1000))


def select_model(data):
    y = data.Churn.eq("Yes").astype(int)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    best = None
    for log_tenure in (False, True):
        model = candidate(log_tenure)
        scores = cross_val_predict(model, data, y, cv=folds, method="predict_proba")[:, 1]
        ap = average_precision_score(y, scores)
        print("Log tenure:", log_tenure, "Out-of-fold average precision:", ap)
        if best is None or ap > best[0]:
            best = ap, model, scores

    _, model, scores = best
    # Use the highest whole-percent cutoff retaining at least 66% of churners.
    positive_scores = scores[y == 1]
    threshold = max(p / 100 for p in range(101)
                    if np.mean(positive_scores >= p / 100) >= 0.66)
    return model.fit(data, y), threshold

def export_weights(pipeline, threshold, folder):
    import json

    transform, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    scaler = transform.named_transformers_["numbers"]
    encoder = transform.named_transformers_["categories"]
    weights = iter(classifier.coef_[0].tolist())
    numbers = {key: [mean, scale, next(weights)]
               for key, mean, scale in zip(NUMERIC, scaler.mean_, scaler.scale_)}
    categories = {key: {value: next(weights) for value in values}
                  for key, values in zip(CATEGORICAL, encoder.categories_)}
    params = dict(threshold=threshold, intercept=float(classifier.intercept_[0]),
                  numbers=numbers, categories=categories, log_tenure=next(weights, 0.0))
    (folder / "churn.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf8")

if __name__ == "__main__":
    folder = ROOT / "artifacts"
    pipeline, threshold = select_model(pd.read_csv(folder / "train.csv"))
    export_weights(pipeline, threshold, folder)
    bundle = {"pipeline": pipeline, "threshold": threshold}
    with (folder / "churn.tmp").open("wb") as stream:
        pickle.dump(bundle, stream)
    (folder / "churn.tmp").replace(folder / "churn.pkl")
    test = pd.read_csv(folder / "test.csv")
    scores = pipeline.predict_proba(test)[:, 1]

    for cutoff in (threshold, 0.30, 0.50):
        print(cutoff, confusion_matrix(test.Churn.eq("Yes"), scores >= cutoff))
