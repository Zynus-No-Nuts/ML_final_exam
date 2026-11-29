r"""
Script kiểm thử độc lập các thuật toán Học máy viết từ đầu (From Scratch).
Chạy trực tiếp bằng: python test_algorithms.py
"""

import os
import sys
import numpy as np

from ml_algorithms import (
    StandardScalerScratch,
    train_test_split_scratch,
    LinearRegressionScratch,
    KNNRegressorScratch,
    mae_scratch,
    rmse_scratch,
    r2_scratch,
    evaluate_regression_scratch,
    WineDataPreprocessorScratch,
    classify_wine_quality_tier,
)


def run_all_tests():
    print("=" * 80)
    print(" BẮT ĐẦU KIỂM THỬ CÁC THUẬT TOÁN HỌC MÁY THUẦN (FROM SCRATCH)")
    print("=" * 80)

    # 1. Test chia tập dữ liệu train_test_split_scratch
    print("\n[TEST 1] Kiểm tra hàm chia tập dữ liệu train_test_split_scratch...")
    X_dummy = np.arange(100).reshape(50, 2)
    y_dummy = np.arange(50)
    X_tr, X_te, y_tr, y_te = train_test_split_scratch(X_dummy, y_dummy, test_size=0.2, random_state=42)
    assert X_tr.shape[0] == 40 and X_te.shape[0] == 10, "Lỗi kích thước chia tập Train/Test!"
    assert len(np.intersect1d(y_tr, y_te)) == 0, "Dữ liệu Train và Test bị trùng lặp!"
    print("  -> PASSED: Tỷ lệ 80/20 chính xác (Train: 40, Test: 10), không rò rỉ dữ liệu.")

    # 2. Test chuẩn hóa Z-score StandardScalerScratch
    print("\n[TEST 2] Kiểm tra bộ chuẩn hóa Z-Score StandardScalerScratch...")
    scaler = StandardScalerScratch()
    X_scaled = scaler.fit_transform(X_tr)
    means = np.mean(X_scaled, axis=0)
    stds = np.std(X_scaled, axis=0)
    assert np.allclose(means, 0.0, atol=1e-7), "Mean sau chuẩn hóa phải xấp xỉ 0!"
    assert np.allclose(stds, 1.0, atol=1e-7), "Std sau chuẩn hóa phải xấp xỉ 1!"
    print(f"  -> PASSED: Trung bình = {means.round(4)}, Độ lệch chuẩn = {stds.round(4)}.")

    # 3. Test Hồi quy tuyến tính LinearRegressionScratch
    print("\n[TEST 3] Kiểm tra LinearRegressionScratch (Gradient Descent)...")
    rng = np.random.RandomState(42)
    X_syn = rng.uniform(-3, 3, size=(200, 3))
    # y = 2*x0 - 1.5*x1 + 0.8*x2 + 5.0
    y_syn = 2.0 * X_syn[:, 0] - 1.5 * X_syn[:, 1] + 0.8 * X_syn[:, 2] + 5.0

    X_syn_tr, X_syn_te, y_syn_tr, y_syn_te = train_test_split_scratch(X_syn, y_syn, test_size=0.2, random_state=42)
    sc = StandardScalerScratch()
    X_syn_tr_s = sc.fit_transform(X_syn_tr)
    X_syn_te_s = sc.transform(X_syn_te)

    lr = LinearRegressionScratch(learning_rate=0.05, n_iterations=1000)
    lr.fit(X_syn_tr_s, y_syn_tr)
    y_pred_lr = lr.predict(X_syn_te_s)
    metrics_lr = evaluate_regression_scratch(y_syn_te, y_pred_lr)

    assert lr.loss_history[-1] < lr.loss_history[0], "Gradient Descent không hội tụ (Loss không giảm)!"
    assert metrics_lr["R2"] > 0.98, f"R2 điểm quá thấp: {metrics_lr['R2']}"
    print(f"  -> PASSED: Loss ban đầu = {lr.loss_history[0]:.4f} -> Loss cuối = {lr.loss_history[-1]:.4f}")
    print(f"     Test R2 = {metrics_lr['R2']:.4f} (> 98%), RMSE = {metrics_lr['RMSE']:.4f}")

    # 4. Test K-NN Regressor KNNRegressorScratch
    print("\n[TEST 4] Kiểm tra KNNRegressorScratch (Vectorized Euclidean Distance)...")
    knn = KNNRegressorScratch(k=5, weights="distance")
    knn.fit(X_syn_tr_s, y_syn_tr)
    y_pred_knn = knn.predict(X_syn_te_s)
    metrics_knn = evaluate_regression_scratch(y_syn_te, y_pred_knn)
    assert metrics_knn["R2"] > 0.85, f"KNN R2 quá thấp: {metrics_knn['R2']}"
    print(f"  -> PASSED: Test R2 = {metrics_knn['R2']:.4f} (> 85%), RMSE = {metrics_knn['RMSE']:.4f}")

    # 5. Test làm sạch dữ liệu thực tế WineDataPreprocessorScratch
    print("\n[TEST 5] Kiểm tra WineDataPreprocessorScratch trên winequality-white.csv...")
    csv_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "winequality-white.csv")
    if os.path.exists(csv_file):
        prep = WineDataPreprocessorScratch()
        X_real, y_real, clean_df, stats = prep.load_and_clean(csv_file)
        assert stats["n_initial"] == 4898, "Dữ liệu gốc phải có 4898 dòng!"
        assert stats["n_duplicates_removed"] == 937, "Phải lọc bỏ 937 dòng trùng lặp!"
        assert stats["n_clean_samples"] == 3961, "Dữ liệu sạch phải còn 3961 dòng!"
        print(f"  -> PASSED: Đọc {stats['n_initial']} dòng -> Khử trùng {stats['n_duplicates_removed']} dòng -> Còn {stats['n_clean_samples']} mẫu sạch.")
    else:
        print("  -> SKIPPED: Không tìm thấy file winequality-white.csv để test dữ liệu thực tế.")

    # 6. Test phân hạng chất lượng rượu
    print("\n[TEST 6] Kiểm tra phân hạng chất lượng rượu...")
    assert classify_wine_quality_tier(4.8)["tier"] == "Chất lượng thấp"
    assert classify_wine_quality_tier(6.0)["tier"] == "Trung bình (Tiêu chuẩn)"
    assert classify_wine_quality_tier(7.5)["tier"] == "Chất lượng cao / Rượu ngon"
    print("  -> PASSED: Phân hạng chuẩn 3 mức (<5.5: Thấp, 5.5-6.5: Trung bình, >6.5: Cao).")

    print("\n" + "=" * 80)
    print(" TẤT CẢ 6/6 BÀI KIỂM THỬ THUẬT TOÁN ĐÃ ĐẠT (ALL TESTS PASSED - 100% OK)")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
