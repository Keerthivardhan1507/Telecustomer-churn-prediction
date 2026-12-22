from pathlib import Path

import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Contract", "InternetService", "OnlineSecurity", "TechSupport",
               "PaymentMethod", "PaperlessBilling", "PhoneService", "MultipleLines",
               "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]


def candidate(columns, strength):
    transform = ColumnTransformer([
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), columns),
    ])
    return make_pipeline(transform, LogisticRegression(C=strength, max_iter=1000))


def select_model(data):
    y = data.Churn.eq("Yes").astype(int)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    best = None
    for count in (6, 12):
        for strength in (0.1, 1, 10):
            model = candidate(CATEGORICAL[:count], strength)
            scores = cross_val_predict(model, data, y, cv=folds, method="predict_proba")[:, 1]
            for percent in range(20, 61):
                labels = scores >= percent / 100
                recall = recall_score(y, labels)
                if recall < 0.65:
                    continue
                accuracy = accuracy_score(y, labels)
                precision = precision_score(y, labels)
                rank = (accuracy + precision, recall)
                if best is None or rank > best[0]:
                    best = rank, model, percent / 100, (accuracy, precision, recall)
    print("CV accuracy, precision, recall", best[3])
    return best[1].fit(data, y), best[2]


if __name__ == "__main__":
    folder = ROOT / "artifacts"
    pipeline, threshold = select_model(pd.read_csv(folder / "train.csv"))
    print(pipeline, threshold)
    bundle = {"pipeline": pipeline, "threshold": threshold}
    with (folder / "churn.tmp").open("wb") as stream:
        pickle.dump(bundle, stream)
    (folder / "churn.tmp").replace(folder / "churn.pkl")
    test = pd.read_csv(folder / "test.csv")
    scores = pipeline.predict_proba(test)[:, 1]
    from sklearn.metrics import confusion_matrix
    for cutoff in (threshold, 0.30, 0.50):
        print(cutoff, confusion_matrix(test.Churn.eq("Yes"), scores >= cutoff))
