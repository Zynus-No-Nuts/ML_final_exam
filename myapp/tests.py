import os
import sys
import json
import unittest
import numpy as np

# Cho phép chạy file trực tiếp bằng: python myapp/tests.py hoặc bấm nút Run trong VS Code
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "DuDoanChatLuongRuouVang.settings")
try:
    import django
    django.setup()
    from django.test import TestCase, Client
except Exception:
    from unittest import TestCase
    Client = None

from ml_algorithms import (
    LinearRegressionScratch,
    KNNRegressorScratch,
    StandardScalerScratch,
    train_test_split_scratch,
    r2_scratch,
    classify_wine_quality_tier,
)


class PureMLAndWineWebTests(TestCase):
    def setUp(self):
        if Client is not None:
            self.client = Client()

    def test_linear_and_knn_from_scratch(self):
        rng = np.random.RandomState(42)
        X = rng.uniform(-2, 2, size=(150, 4))
        y = 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] + 6.0

        X_tr, X_te, y_tr, y_te = train_test_split_scratch(X, y, test_size=0.2, random_state=42)
        scaler = StandardScalerScratch()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        lr = LinearRegressionScratch(learning_rate=0.05, n_iterations=600)
        lr.fit(X_tr_s, y_tr)
        preds_lr = lr.predict(X_te_s)
        self.assertGreater(r2_scratch(y_te, preds_lr), 0.95)
        self.assertTrue(lr.loss_history[-1] < lr.loss_history[0])

        knn = KNNRegressorScratch(k=5, weights="distance")
        knn.fit(X_tr_s, y_tr)
        preds_knn = knn.predict(X_te_s)
        self.assertGreater(r2_scratch(y_te, preds_knn), 0.80)

    def test_quality_tier_classification(self):
        self.assertEqual(classify_wine_quality_tier(5.1)["tier"], "Chất lượng thấp")
        self.assertEqual(classify_wine_quality_tier(6.0)["tier"], "Trung bình (Tiêu chuẩn)")
        self.assertEqual(classify_wine_quality_tier(7.1)["tier"], "Chất lượng cao / Rượu ngon")

    def test_home_page_and_api_prediction(self):
        if not hasattr(self, "client") or self.client is None:
            return

        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

        payload = {
            "fixed acidity": 6.8,
            "volatile acidity": 0.28,
            "citric acid": 0.33,
            "residual sugar": 5.9,
            "chlorides": 0.046,
            "free sulfur dioxide": 35.0,
            "total sulfur dioxide": 137.0,
            "density": 0.9940,
            "pH": 3.19,
            "sulphates": 0.49,
            "alcohol": 10.6,
        }
        api_resp = self.client.post(
            "/submit",
            data=json.dumps(payload),
            content_type="application/json",
        )
        self.assertEqual(api_resp.status_code, 200)
        body = api_resp.json()
        self.assertEqual(body["status"], "Success")
        self.assertIn("predicted_quality", body["data"])
        self.assertTrue(3.0 <= body["data"]["predicted_quality"] <= 9.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

