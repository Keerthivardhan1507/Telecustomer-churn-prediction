import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


class PredictPipeline:
    def __init__(self):
        with (ARTIFACTS / "churn.pkl").open("rb") as stream:
            bundle = pickle.load(stream)
        self.model = bundle["pipeline"]
        self.threshold = bundle["threshold"]

    def churn_scores(self, features):
        return self.model.predict_proba(features)[:, 1]

    def predict(self, features):
        scores = self.churn_scores(features)
        labels = scores >= self.threshold
        return labels.astype(int), np.where(labels, scores, 1 - scores)

class CustomData:
    def __init__(
        self,
        gender: str,
        Partner: str,
        Dependents: str,
        PhoneService: str,
        MultipleLines: str,
        InternetService: str,
        OnlineSecurity: str,
        OnlineBackup: str,
        DeviceProtection: str,
        TechSupport: str,
        StreamingTV: str,
        StreamingMovies: str,

        Contract: str,
        PaperlessBilling: str,
        PaymentMethod: str,
        tenure: int,
        MonthlyCharges: float,
        TotalCharges: float
    ):
        self.gender = gender
        self.Partner = Partner
        self.Dependents = Dependents
        self.PhoneService = PhoneService
        self.MultipleLines = MultipleLines
        self.InternetService = InternetService
        self.OnlineSecurity = OnlineSecurity
        self.OnlineBackup = OnlineBackup
        self.DeviceProtection = DeviceProtection
        self.TechSupport = TechSupport
        self.StreamingTV = StreamingTV
        self.StreamingMovies = StreamingMovies
        self.Contract = Contract
        self.PaperlessBilling = PaperlessBilling
        self.PaymentMethod = PaymentMethod
        self.tenure = tenure
        self.MonthlyCharges = MonthlyCharges
        self.TotalCharges = TotalCharges

    def get_data_as_data_frame(self):
        return pd.DataFrame([vars(self)])

