import unittest

import pandas as pd
from sklearn.metrics import confusion_matrix
from streamlit.testing.v1 import AppTest

from src.pipeline.predict_pipeline import ARTIFACTS, PredictPipeline


class ChurnTests(unittest.TestCase):
    def test_saved_split(self):
        data = pd.read_csv(ARTIFACTS / "test.csv")
        pipeline = PredictPipeline()
        predictions, _ = pipeline.predict(data.drop(columns=["Churn", "customerID"]))
        matrix = confusion_matrix(data.Churn.eq("Yes"), predictions)
        self.assertEqual(matrix.tolist(), [[867, 169], [116, 257]])

    def test_app(self):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Churn")
        score = app.metric[1].value
        app.radio[0].set_value("Catch more churners").run()
        self.assertEqual(app.metric[1].value, score)
        app.selectbox[2].select("No").run()
        self.assertTrue(app.checkbox[1].disabled)
        app.selectbox[0].select("Two year").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Stay")
