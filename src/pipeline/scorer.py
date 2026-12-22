import json
import math
from pathlib import Path


class ChurnScorer:
    """Score one plan using the exported logistic regression coefficients."""

    def __init__(self):
        path = Path(__file__).resolve().parents[2] / "artifacts" / "churn.json"
        self.params = json.loads(path.read_text(encoding="utf8"))
        self.threshold = self.params["threshold"]

    def score(self, row):
        value = self.params["intercept"]
        for key, (mean, scale, weight) in self.params["numbers"].items():
            value += (row[key] - mean) / scale * weight
        for key, weights in self.params["categories"].items():
            value += weights.get(row[key], 0.0)
        value += self.params["log_tenure"] * math.log1p(row["tenure"])
        return 1 / (1 + math.exp(-value))
