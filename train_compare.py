r"""
Script huấn luyện, đánh giá và so sánh 2 thuật toán Hồi quy viết từ đầu trên dữ liệu thực tế
winequality-white.csv (4.898 dòng gốc -> lọc 937 dòng trùng lặp -> 3.961 mẫu sạch):
1. Hồi quy tuyến tính (LinearRegressionScratch - Gradient Descent)
2. K-NN Hồi quy (KNNRegressorScratch - Vectorized Euclidean Distance, weights='distance')
   với nhiều mức k = 3, 5, 7, 10, 15.

Tự động chọn mô hình tốt nhất trên tập Test (RMSE thấp nhất / R^2 cao nhất)
và đóng gói thành file best_model.pkl để ứng dụng Web Django sử dụng trực tiếp.
"""

import os
import shutil
import pickle

from ml_algorithms import (
    WineDataPreprocessorScratch,
    StandardScalerScratch,
    LinearRegressionScratch,
    KNNRegressorScratch,
    train_test_split_scratch,
    evaluate_regression_scratch,
)


def resolve_csv_path(base_dir):
    """Đảm bảo file winequality-white.csv luôn có sẵn trong thư mục dự án."""
    local_csv = os.path.join(base_dir, "winequality-white.csv")
    external_csv = r"D:\ML\winequality-white.csv"
    fallback_csv = r"D:\ML\project\data\winequality-white.csv"

    if os.path.exists(local_csv):
        return local_csv
    if os.path.exists(external_csv):
        shutil.copyfile(external_csv, local_csv)
        return local_csv
    if os.path.exists(fallback_csv):
        shutil.copyfile(fallback_csv, local_csv)
        return local_csv
    raise FileNotFoundError("Không tìm thấy file dữ liệu winequality-white.csv!")


def run_training_and_comparison():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = resolve_csv_path(base_dir)

    print("=" * 94)
    print(f" BƯỚC 1: NẠP DỮ LIỆU ({csv_path}) & LÀM SẠCH TRÙNG LẶP")
    print("=" * 94)

    preprocessor = WineDataPreprocessorScratch()
    X_raw, y, clean_df, prep_stats = preprocessor.load_and_clean(csv_path)

    print(f"- Số dòng dữ liệu gốc               : {prep_stats['n_initial']} mẫu")
    print(f"- Số dòng trùng lặp đã lọc (Dedup)  : {prep_stats['n_duplicates_removed']} dòng")
    print(f"- Số mẫu sạch sau drop_duplicates() : {prep_stats['n_clean_samples']} mẫu")
    print(f"- Số cột đặc trưng hóa lý           : {prep_stats['n_features']} đặc trưng")
    print(f"- Thang điểm chất lượng (quality)   : {prep_stats['quality_min']} -> {prep_stats['quality_max']}")

    # Chia tập Train/Test (80/20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split_scratch(
        X_raw, y, test_size=0.2, random_state=42
    )
    print(f"- Tập Huấn luyện (Train 80%)        : {X_train.shape[0]} mẫu")
    print(f"- Tập Kiểm thử (Test 20%)           : {X_test.shape[0]} mẫu")

    # Chuẩn hóa Z-score bằng StandardScalerScratch (chỉ fit trên tập Train)
    scaler = StandardScalerScratch()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n" + "=" * 94)
    print(" BƯỚC 2: HUẤN LUYỆN & SO SÁNH LINEAR REGRESSION VS K-NN REGRESSOR (FROM SCRATCH)")
    print("=" * 94)

    candidate_models = []

    # 1. Hồi quy tuyến tính (Gradient Descent)
    lr_model = LinearRegressionScratch(learning_rate=0.05, n_iterations=2500, l2_penalty=1e-4)
    lr_model.fit(X_train_scaled, y_train)
    lr_train_pred = lr_model.predict(X_train_scaled)
    lr_test_pred = lr_model.predict(X_test_scaled)
    lr_train_metrics = evaluate_regression_scratch(y_train, lr_train_pred)
    lr_test_metrics = evaluate_regression_scratch(y_test, lr_test_pred)

    candidate_models.append({
        "key": "linear_regression",
        "name": "Linear Regression (Gradient Descent)",
        "algorithm_family": "LinearRegressionScratch",
        "params_desc": "lr=0.05, epochs=2500",
        "model": lr_model,
        "train_metrics": lr_train_metrics,
        "test_metrics": lr_test_metrics,
    })

    # 2. K-NN Hồi quy (KNNRegressorScratch) với k = 3, 5, 7, 10, 15
    k_values = [3, 5, 7, 10, 15]
    for k in k_values:
        knn_model = KNNRegressorScratch(k=k, weights="distance")
        knn_model.fit(X_train_scaled, y_train)

        knn_train_pred = knn_model.predict(X_train_scaled)
        knn_test_pred = knn_model.predict(X_test_scaled)

        knn_train_metrics = evaluate_regression_scratch(y_train, knn_train_pred)
        knn_test_metrics = evaluate_regression_scratch(y_test, knn_test_pred)

        candidate_models.append({
            "key": f"knn_k{k}",
            "name": f"K-NN Regressor (k={k}, weights='distance')",
            "algorithm_family": "KNNRegressorScratch",
            "params_desc": f"k={k}, Euclidean, weights='distance'",
            "model": knn_model,
            "train_metrics": knn_train_metrics,
            "test_metrics": knn_test_metrics,
        })

    header = (
        f"{'Mô hình / Thuật toán':<42} | {'Train MAE':>9} | {'Test MAE':>8} | "
        f"{'Train RMSE':>10} | {'Test RMSE':>9} | {'Train R2':>8} | {'Test R2':>8}"
    )
    print(header)
    print("-" * len(header))
    for item in candidate_models:
        tr = item["train_metrics"]
        te = item["test_metrics"]
        print(
            f"{item['name']:<42} | {tr['MAE']:>9.4f} | {te['MAE']:>8.4f} | "
            f"{tr['RMSE']:>10.4f} | {te['RMSE']:>9.4f} | {tr['R2']:>8.4f} | {te['R2']:>8.4f}"
        )

    # Tự động chọn mô hình tốt nhất dựa trên tập Test (Test RMSE thấp nhất / Test R2 cao nhất)
    best_entry = min(
        candidate_models,
        key=lambda m: (m["test_metrics"]["RMSE"], -m["test_metrics"]["R2"]),
    )

    knn_candidates = [m for m in candidate_models if m["algorithm_family"] == "KNNRegressorScratch"]
    best_knn_entry = min(knn_candidates, key=lambda m: m["test_metrics"]["RMSE"])
    lr_entry = candidate_models[0]

    print("\n" + "=" * 94)
    print(f" => MÔ HÌNH TỐT NHẤT ĐƯỢC CHỌN: {best_entry['name']}")
    print(
        f"    Test RMSE = {best_entry['test_metrics']['RMSE']:.4f} | "
        f"Test MAE = {best_entry['test_metrics']['MAE']:.4f} | "
        f"Test R2 = {best_entry['test_metrics']['R2']:.4f} ({best_entry['test_metrics']['R2']*100:.2f}%)"
    )
    print("=" * 94)

    comparison_results = []
    for item in candidate_models:
        comparison_results.append({
            "key": item["key"],
            "name": item["name"],
            "algorithm_family": item["algorithm_family"],
            "params_desc": item["params_desc"],
            "train_mae": item["train_metrics"]["MAE"],
            "train_rmse": item["train_metrics"]["RMSE"],
            "train_r2": item["train_metrics"]["R2"],
            "test_mae": item["test_metrics"]["MAE"],
            "test_rmse": item["test_metrics"]["RMSE"],
            "test_r2": item["test_metrics"]["R2"],
            "is_best": item["key"] == best_entry["key"],
        })

    artifact_bundle = {
        "best_model": best_entry["model"],
        "best_model_name": best_entry["name"],
        "best_model_key": best_entry["key"],
        "best_model_metrics": best_entry["test_metrics"],
        "linear_model": lr_entry["model"],
        "linear_model_name": lr_entry["name"],
        "linear_model_metrics": lr_entry["test_metrics"],
        "best_knn_model": best_knn_entry["model"],
        "best_knn_name": best_knn_entry["name"],
        "best_knn_metrics": best_knn_entry["test_metrics"],
        "scaler": scaler,
        "preprocessor": preprocessor,
        "feature_names": preprocessor.feature_names_,
        "feature_ranges": preprocessor.feature_ranges_,
        "preprocessing_stats": prep_stats,
        "comparison_results": comparison_results,
    }

    pkl_path = os.path.join(base_dir, "best_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(artifact_bundle, f)

    print(f"[SAVED] Đã đóng gói mô hình tốt nhất và bộ chuẩn hóa tại: {pkl_path}")
    return artifact_bundle


if __name__ == "__main__":
    run_training_and_comparison()
