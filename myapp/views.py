import os
import pickle
import numpy as np
from django.http import JsonResponse
from django.shortcuts import render
from rest_framework import views

from DuDoanChatLuongRuouVang.helpers import custom_response, parse_request
from ml_algorithms import WINE_FEATURE_COLUMNS, classify_wine_quality_tier
from train_compare import run_training_and_comparison

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PKL_PATH = os.path.join(BASE_DIR, "best_model.pkl")

# Cấu hình nhãn tiếng Việt, đơn vị, khoảng hợp lệ và giá trị mặc định cho 11 chỉ số hóa lý
FEATURE_METADATA = [
    {"key": "fixed acidity", "id": "fixed_acidity", "label": "Độ axit cố định (Fixed Acidity)", "unit": "g/dm³", "min": 3.0, "max": 16.0, "step": 0.1, "default": 6.8},
    {"key": "volatile acidity", "id": "volatile_acidity", "label": "Độ axit bay hơi (Volatile Acidity)", "unit": "g/dm³", "min": 0.05, "max": 1.5, "step": 0.01, "default": 0.28},
    {"key": "citric acid", "id": "citric_acid", "label": "Axit Citric (Citric Acid)", "unit": "g/dm³", "min": 0.0, "max": 2.0, "step": 0.01, "default": 0.33},
    {"key": "residual sugar", "id": "residual_sugar", "label": "Đường dư (Residual Sugar)", "unit": "g/dm³", "min": 0.5, "max": 70.0, "step": 0.1, "default": 5.9},
    {"key": "chlorides", "id": "chlorides", "label": "Muối Chlorides", "unit": "g/dm³", "min": 0.005, "max": 0.5, "step": 0.001, "default": 0.046},
    {"key": "free sulfur dioxide", "id": "free_sulfur_dioxide", "label": "SO₂ tự do (Free Sulfur Dioxide)", "unit": "mg/dm³", "min": 1.0, "max": 300.0, "step": 1.0, "default": 35.0},
    {"key": "total sulfur dioxide", "id": "total_sulfur_dioxide", "label": "Tổng SO₂ (Total Sulfur Dioxide)", "unit": "mg/dm³", "min": 5.0, "max": 450.0, "step": 1.0, "default": 137.0},
    {"key": "density", "id": "density", "label": "Khối lượng riêng (Density)", "unit": "g/cm³", "min": 0.980, "max": 1.040, "step": 0.0001, "default": 0.9940},
    {"key": "pH", "id": "pH", "label": "Độ pH", "unit": "pH", "min": 2.5, "max": 4.5, "step": 0.01, "default": 3.19},
    {"key": "sulphates", "id": "sulphates", "label": "Muối Sulphates", "unit": "g/dm³", "min": 0.1, "max": 2.0, "step": 0.01, "default": 0.49},
    {"key": "alcohol", "id": "alcohol", "label": "Nồng độ cồn (Alcohol)", "unit": "% vol", "min": 7.5, "max": 16.0, "step": 0.1, "default": 10.6},
]


def load_or_train_model_bundle():
    """Nạp gói mô hình tốt nhất (best_model.pkl) khi khởi chạy ứng dụng Django."""
    if not os.path.exists(MODEL_PKL_PATH):
        return run_training_and_comparison()
    with open(MODEL_PKL_PATH, "rb") as f:
        return pickle.load(f)


MODEL_BUNDLE = load_or_train_model_bundle()


def validate_and_parse_wine_input(data):
    """Kiểm tra tính hợp lệ của 11 chỉ số hóa lý rượu vang trắng."""
    if not isinstance(data, dict):
        return None, "Dữ liệu đầu vào không đúng định dạng JSON/Form."

    clean_input = {}
    for meta in FEATURE_METADATA:
        col_name = meta["key"]
        alt_id = meta["id"]
        raw_val = data.get(col_name, data.get(alt_id, None))
        if raw_val is None or str(raw_val).strip() == "":
            return None, f"Vui lòng nhập giá trị cho trường '{meta['label']}'."
        try:
            val = float(raw_val)
        except (ValueError, TypeError):
            return None, f"Trường '{meta['label']}' phải là một số thực hợp lệ."

        if val < meta["min"] or val > meta["max"]:
            return (
                None,
                f"Trường '{meta['label']}' phải nằm trong khoảng từ {meta['min']} đến {meta['max']} ({meta['unit']}).",
            )
        clean_input[col_name] = val

    return clean_input, None


def predict_wine_quality_detail(clean_input):
    """Dự đoán điểm chất lượng rượu vang trắng bằng mô hình tốt nhất và phân hạng trực quan."""
    preprocessor = MODEL_BUNDLE["preprocessor"]
    scaler = MODEL_BUNDLE["scaler"]

    X_single = preprocessor.transform_single_input(clean_input)
    X_single_scaled = scaler.transform(X_single)

    best_model = MODEL_BUNDLE["best_model"]
    linear_model = MODEL_BUNDLE["linear_model"]
    best_knn_model = MODEL_BUNDLE["best_knn_model"]

    pred_best = float(np.clip(best_model.predict(X_single_scaled)[0], 3.0, 9.0))
    pred_linear = float(np.clip(linear_model.predict(X_single_scaled)[0], 3.0, 9.0))
    pred_knn = float(np.clip(best_knn_model.predict(X_single_scaled)[0], 3.0, 9.0))

    tier_info = classify_wine_quality_tier(pred_best)

    return {
        "predicted_quality": round(pred_best, 2),
        "predicted_quality_rounded": int(round(pred_best)),
        "quality_tier": tier_info["tier"],
        "tier_badge_class": tier_info["badge_class"],
        "tier_description": tier_info["description"],
        "best_model_name": MODEL_BUNDLE["best_model_name"],
        "best_model_metrics": MODEL_BUNDLE["best_model_metrics"],
        "linear_prediction": round(pred_linear, 2),
        "knn_prediction": round(pred_knn, 2),
    }


class WineQualityAPIView(views.APIView):
    """REST API View xử lý POST request dự đoán chất lượng rượu vang trắng."""

    def post(self, request):
        data = parse_request(request)
        if not isinstance(data, dict):
            return data

        clean_input, error_msg = validate_and_parse_wine_input(data)
        if error_msg:
            return custom_response(error_msg, "Error", {"detail": error_msg}, 400)

        result = predict_wine_quality_detail(clean_input)
        return custom_response("Dự đoán chất lượng rượu vang thành công!", "Success", result, 200)


def submit_form(request):
    if request.method == "POST":
        data = request.POST.dict()
        clean_input, error_msg = validate_and_parse_wine_input(data)
        if error_msg:
            return JsonResponse({"status": "Error", "message": error_msg}, status=400)
        result = predict_wine_quality_detail(clean_input)
        return JsonResponse({"status": "Success", "data": result})
    return JsonResponse({"error": "Only POST requests are allowed"}, status=405)


def home(request):
    context = {
        "feature_metadata": FEATURE_METADATA,
        "best_model_name": MODEL_BUNDLE["best_model_name"],
        "best_model_metrics": MODEL_BUNDLE["best_model_metrics"],
        "comparison_results": MODEL_BUNDLE["comparison_results"],
        "prep_stats": MODEL_BUNDLE["preprocessing_stats"],
    }
    return render(request, "home.html", context)
