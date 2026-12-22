import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.pipeline.predict_pipeline import ARTIFACTS, PredictPipeline, customer_profile


class ChurnTests(unittest.TestCase):
    def test_form_preserves_scores(self):
        data = pd.read_csv(ARTIFACTS / "test.csv")
        pipeline = PredictPipeline()
        profiles = pd.concat([
            customer_profile(r.Contract, r.PaymentMethod, r.InternetService,
                             r.OnlineSecurity, r.TechSupport)
            for r in data.itertuples()
        ], ignore_index=True)
        scores = pipeline.churn_scores(data)
        np.testing.assert_allclose(scores, pipeline.churn_scores(profiles))
        np.testing.assert_allclose(scores[:3], [0.735485, 0.402288, 0.026702], atol=1e-6)

    def test_app(self):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Churn")
        app.checkbox[0].check().run()
        app.radio[0].set_value("No").run()
        self.assertTrue(app.checkbox[0].disabled)
        app.selectbox[0].select("Two year").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "Stay")
