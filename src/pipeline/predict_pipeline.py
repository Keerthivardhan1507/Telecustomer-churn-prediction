from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_object

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


class PredictPipeline:
    def __init__(self):
        self.model = load_object(ARTIFACTS / "model.pkl")
        self.preprocessor = load_object(ARTIFACTS / "preprocessor.pkl")

    def churn_scores(self, features):
        features = features.copy()
        features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
        transformed = self.preprocessor.transform(features)
        positive = list(self.model.classes_).index(1)
        return self.model.predict_proba(transformed)[:, positive]

    def predict(self, features):
        scores = self.churn_scores(features)
        return (scores > 0.5).astype(int), np.maximum(scores, 1 - scores)


def customer_profile(contract, payment, internet, security, support):
    # Only the absence of internet is selected for the other add-ons.
    addon = "No"
    if internet == "No":
        security = support = addon = "No internet service"
    return CustomData(
        gender="Female", Partner="No", Dependents="No", PhoneService="Yes",
        MultipleLines="No", InternetService=internet, OnlineSecurity=security,
        OnlineBackup=addon, DeviceProtection=addon, TechSupport=support,
        StreamingTV=addon, StreamingMovies=addon, Contract=contract,
        PaperlessBilling="Yes", PaymentMethod=payment, tenure=0,
        MonthlyCharges=0.0, TotalCharges=0.0,
    ).get_data_as_data_frame()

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
