import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from unittest.mock import patch
from traning_model.random_forest_model import RandomForestChained
from traning_model.logistic_regression_model import LogisticRegressionChained
from data_preprocessing import load_and_preprocess_data


def _make_dummy_data(n=50):
    """Return minimal X, y splits for unit testing without disk I/O."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((n, 4)), columns=list("ABCD"))
    y2 = pd.Series(rng.integers(0, 3, n))
    y3 = pd.Series(rng.integers(0, 3, n))
    y4 = pd.Series(rng.integers(0, 3, n))
    split = n // 5
    return (
        X.iloc[split:], X.iloc[:split],
        y2.iloc[split:], y2.iloc[:split],
        y3.iloc[split:], y3.iloc[:split],
        y4.iloc[split:], y4.iloc[:split],
    )


class TestRandomForestChained:
    def test_fit_predict_evaluate(self):
        x_train, x_test, y2_tr, y2_te, y3_tr, y3_te, y4_tr, y4_te = _make_dummy_data()
        model = RandomForestChained()
        model.fit(x_train, y2_tr, y3_tr, y4_tr)
        results = model.predict(x_test, y2_te, y3_te, y4_te)
        assert len(results) == 7, "predict() must return 7-tuple"
        y2_pred, y3_pred, y4_pred, mask, mask2, y3_correct, y4_correct = results
        acc = model.evaluate(y2_te, y2_pred, y3_correct, y3_pred, y4_correct, y4_pred, mask, mask2)
        assert 0.0 <= acc <= 1.0, f"Accuracy must be in [0, 1], got {acc}"

    def test_chained_accuracy_uses_full_test_set(self):
        """Chained accuracy must score ALL n samples, not just the filtered subset."""
        x_train, x_test, y2_tr, y2_te, y3_tr, y3_te, y4_tr, y4_te = _make_dummy_data(n=100)
        model = RandomForestChained()
        model.fit(x_train, y2_tr, y3_tr, y4_tr)
        y2_pred, y3_pred, y4_pred, mask, mask2, y3_correct, y4_correct = model.predict(x_test, y2_te, y3_te, y4_te)
        acc = model.evaluate(y2_te, y2_pred, y3_correct, y3_pred, y4_correct, y4_pred, mask, mask2)
        # If any y2 prediction is wrong the accuracy must be < 1.0
        if not mask.all():
            assert acc < 1.0, "Accuracy should not be 1.0 when some y2 predictions are wrong"


class TestLogisticRegressionChained:
    def test_fit_predict_evaluate(self):
        x_train, x_test, y2_tr, y2_te, y3_tr, y3_te, y4_tr, y4_te = _make_dummy_data()
        model = LogisticRegressionChained()
        model.fit(x_train, y2_tr, y3_tr, y4_tr)
        results = model.predict(x_test, y2_te, y3_te, y4_te)
        assert len(results) == 7
        y2_pred, y3_pred, y4_pred, mask, mask2, y3_correct, y4_correct = results
        acc = model.evaluate(y2_te, y2_pred, y3_correct, y3_pred, y4_correct, y4_pred, mask, mask2)
        assert 0.0 <= acc <= 1.0


class TestDataPreprocessing:
    def test_load_app_gallery(self):
        (x_train, x_test, *_), encoders = load_and_preprocess_data("data/AppGallery.csv")
        assert x_train.shape[0] > 0
        assert x_test.shape[0] > 0
        assert "Type 2" in encoders

    def test_load_purchasing(self):
        (x_train, x_test, *_), encoders = load_and_preprocess_data("data/Purchasing.csv")
        assert x_train.shape[0] > 0
        assert x_test.shape[0] > 0
