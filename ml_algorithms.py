r"""
Module cài đặt từ đầu (From Scratch 100% bằng NumPy & Pandas) toàn bộ thuật toán Học máy,
Tiền xử lý dữ liệu và Đánh giá mô hình cho dự án DuDoanChatLuongRuouVang
trên bộ dữ liệu thực tế winequality-white.csv.
Tuyệt đối KHÔNG sử dụng scikit-learn hay bất kỳ thư viện ML cài sẵn nào.
"""

import numpy as np
import pandas as pd

WINE_FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

TARGET_COLUMN = "quality"


# =====================================================================
# 1. CÁC HÀM ĐÁNH GIÁ MÔ HÌNH HỒI QUY VIẾT TỪ ĐẦU (METRICS FROM SCRATCH)
# =====================================================================

def mae_scratch(y_true, y_pred):
    """Mean Absolute Error (Sai số tuyệt đối trung bình): MAE = (1/n) * sum(|y_true - y_pred|)"""
    y_t = np.asarray(y_true, dtype=np.float64).flatten()
    y_p = np.asarray(y_pred, dtype=np.float64).flatten()
    return float(np.mean(np.abs(y_t - y_p)))


def rmse_scratch(y_true, y_pred):
    """Root Mean Squared Error (Căn bậc hai sai số bình phương trung bình)"""
    y_t = np.asarray(y_true, dtype=np.float64).flatten()
    y_p = np.asarray(y_pred, dtype=np.float64).flatten()
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def r2_scratch(y_true, y_pred):
    """Hệ số xác định R^2 Score: R^2 = 1 - (SS_res / SS_tot)"""
    y_t = np.asarray(y_true, dtype=np.float64).flatten()
    y_p = np.asarray(y_pred, dtype=np.float64).flatten()
    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def evaluate_regression_scratch(y_true, y_pred):
    """Trả về dictionary chứa MAE, RMSE, R2."""
    return {
        "MAE": round(mae_scratch(y_true, y_pred), 4),
        "RMSE": round(rmse_scratch(y_true, y_pred), 4),
        "R2": round(r2_scratch(y_true, y_pred), 4),
    }


# =====================================================================
# 2. TIỀN XỬ LÝ, CHIA TẬP TRAIN/TEST & CHUẨN HÓA DỮ LIỆU TỪ ĐẦU
# =====================================================================

def train_test_split_scratch(X, y, test_size=0.2, random_state=42):
    """
    Chia dữ liệu thành tập Huấn luyện (Train) và Kiểm thử (Test) theo tỷ lệ 80/20.
    Sử dụng bộ sinh số ngẫu nhiên cố định random_state để tái lập kết quả.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).flatten()
    n_samples = X_arr.shape[0]

    rng = np.random.RandomState(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    n_test = int(round(n_samples * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X_arr[train_idx], X_arr[test_idx], y_arr[train_idx], y_arr[test_idx]


class StandardScalerScratch:
    """
    Chuẩn hóa Z-score từ đầu: z = (x - mean) / std
    Chỉ fit trên tập Train để tránh rò rỉ dữ liệu (Data Leakage).
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0)
        self.std_ = np.std(X_arr, axis=0)
        self.std_ = np.where(self.std_ < 1e-8, 1.0, self.std_)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class WineDataPreprocessorScratch:
    """
    Quản lý quy trình đọc và làm sạch dữ liệu rượu vang trắng (winequality-white.csv):
    1. Đọc CSV phân cách bằng dấu chấm phẩy sep=';'.
    2. Chuẩn hóa tên cột, xử lý giá trị khuyết (nếu có) bằng trung vị (Median).
    3. Bắt buộc lọc bỏ các dòng trùng lặp bằng drop_duplicates() để chống rò rỉ dữ liệu.
    4. Trích xuất 11 đặc trưng hóa lý và biến mục tiêu quality.
    """

    def __init__(self):
        self.feature_names_ = list(WINE_FEATURE_COLUMNS)
        self.target_name_ = TARGET_COLUMN
        self.medians_ = {}
        self.feature_ranges_ = {}

    def load_and_clean(self, csv_path):
        raw_df = pd.read_csv(csv_path, sep=";")
        raw_df.columns = [c.strip().strip('"').strip("'") for c in raw_df.columns]

        n_initial = len(raw_df)
        n_missing = int(raw_df.isna().sum().sum())

        # Bắt buộc lọc bỏ các bản ghi trùng lặp trước khi chia Train/Test
        dedup_df = raw_df.drop_duplicates().reset_index(drop=True)
        n_duplicates_removed = n_initial - len(dedup_df)

        for col in self.feature_names_:
            dedup_df[col] = pd.to_numeric(dedup_df[col], errors="coerce")
            med = float(np.median(dedup_df[col].dropna().values))
            self.medians_[col] = round(med, 4)
            dedup_df[col] = dedup_df[col].fillna(med)
            self.feature_ranges_[col] = {
                "min": round(float(dedup_df[col].min()), 4),
                "max": round(float(dedup_df[col].max()), 4),
                "mean": round(float(dedup_df[col].mean()), 4),
                "median": round(med, 4),
            }

        dedup_df[self.target_name_] = pd.to_numeric(dedup_df[self.target_name_], errors="coerce")
        dedup_df = dedup_df.dropna(subset=[self.target_name_]).reset_index(drop=True)

        X = dedup_df[self.feature_names_].values.astype(np.float64)
        y = dedup_df[self.target_name_].values.astype(np.float64)

        stats = {
            "n_initial": n_initial,
            "n_duplicates_removed": n_duplicates_removed,
            "n_missing_filled": n_missing,
            "n_clean_samples": len(dedup_df),
            "n_features": len(self.feature_names_),
            "quality_min": int(np.min(y)),
            "quality_max": int(np.max(y)),
        }
        return X, y, dedup_df, stats

    def transform_single_input(self, input_dict):
        """Biến đổi 1 mẫu rượu vang từ dict người dùng nhập sang mảng 2D (1, 11)."""
        row = [float(input_dict[col]) for col in self.feature_names_]
        return np.array([row], dtype=np.float64)


# =====================================================================
# 3. THUẬT TOÁN 1: HỒI QUY TUYẾN TÍNH (LINEAR REGRESSION - GRADIENT DESCENT)
# =====================================================================

class LinearRegressionScratch:
    """
    Hồi quy tuyến tính cài đặt từ đầu bằng thuật toán Gradient Descent tối ưu hàm mất mát MSE:
        L(w, b) = (1 / N) * sum((y_pred - y)^2) + l2_penalty * ||w||^2
        dw = (2 / N) * X^T * (y_pred - y) + 2 * l2_penalty * w
        db = (2 / N) * sum(y_pred - y)
    Lưu lại lịch sử hàm mất mát trong self.loss_history.
    """

    def __init__(self, learning_rate=0.05, n_iterations=2500, l2_penalty=1e-4):
        self.learning_rate = float(learning_rate)
        self.n_iterations = int(n_iterations)
        self.l2_penalty = float(l2_penalty)
        self.weights = None
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).flatten()
        n_samples, n_features = X_arr.shape

        self.weights = np.zeros(n_features, dtype=np.float64)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            y_pred = np.dot(X_arr, self.weights) + self.bias
            errors = y_pred - y_arr

            mse_loss = float(np.mean(errors ** 2))
            self.loss_history.append(mse_loss)

            dw = (2.0 / n_samples) * np.dot(X_arr.T, errors) + 2.0 * self.l2_penalty * self.weights
            db = (2.0 / n_samples) * float(np.sum(errors))

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return np.dot(X_arr, self.weights) + self.bias


# =====================================================================
# 4. THUẬT TOÁN 2: K-NEAREST NEIGHBORS HỒI QUY (KNN REGRESSOR FROM SCRATCH)
# =====================================================================

class KNNRegressorScratch:
    """
    Thuật toán K-Nearest Neighbors Hồi quy (K-NN Regressor) cài đặt 100% từ đầu bằng NumPy:
    - Tính ma trận khoảng cách Euclidean hoàn toàn bằng phép nhân ma trận vector hóa:
        ||A - B||^2 = ||A||^2 + ||B||^2 - 2 * A * B^T
      giúp tốc độ dự đoán nhanh gấp hàng trăm lần so với vòng lặp for lồng nhau.
    - Hỗ trợ tham số k và trọng số theo nghịch đảo khoảng cách (weights='distance' hoặc 'uniform').
    """

    def __init__(self, k=10, weights="distance"):
        self.k = int(k)
        self.weights = str(weights)
        self.X_train_ = None
        self.y_train_ = None
        self.train_sq_norms_ = None

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y, dtype=np.float64).flatten()
        self.train_sq_norms_ = np.sum(self.X_train_ ** 2, axis=1)
        return self

    def _compute_distance_matrix(self, X_query):
        """Tính ma trận khoảng cách Euclidean (n_query, n_train) bằng đại số tuyến tính vector hóa."""
        query_sq_norms = np.sum(X_query ** 2, axis=1, keepdims=True)
        sq_dists = query_sq_norms + self.train_sq_norms_[np.newaxis, :] - 2.0 * np.dot(X_query, self.X_train_.T)
        sq_dists = np.maximum(sq_dists, 0.0)
        return np.sqrt(sq_dists)

    def predict(self, X):
        X_query = np.asarray(X, dtype=np.float64)
        if X_query.ndim == 1:
            X_query = X_query.reshape(1, -1)

        dist_matrix = self._compute_distance_matrix(X_query)
        k_eff = min(self.k, len(self.y_train_))

        # Lấy chỉ số của k láng giềng gần nhất cho từng điểm truy vấn
        knn_indices = np.argpartition(dist_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_idx = np.arange(X_query.shape[0])[:, np.newaxis]
        knn_dists = dist_matrix[row_idx, knn_indices]
        knn_targets = self.y_train_[knn_indices]

        if self.weights == "uniform":
            return np.mean(knn_targets, axis=1)

        # Trọng số nghịch đảo khoảng cách: w_i = 1 / (d_i + epsilon)
        inv_weights = 1.0 / (knn_dists + 1e-8)
        weighted_sum = np.sum(inv_weights * knn_targets, axis=1)
        total_weight = np.sum(inv_weights, axis=1)
        return weighted_sum / total_weight


def classify_wine_quality_tier(score):
    """
    Phân hạng trực quan chất lượng rượu vang theo điểm số dự đoán:
    - < 5.5       : Chất lượng thấp
    - 5.5 - 6.5   : Trung bình
    - > 6.5       : Chất lượng cao / Rượu ngon
    """
    val = float(score)
    if val < 5.5:
        return {
            "tier": "Chất lượng thấp",
            "badge_class": "tier-low",
            "description": "Rượu có độ cân bằng hóa lý thấp, vị chua hoặc nồng độ lưu huỳnh chưa tối ưu.",
        }
    if val <= 6.5:
        return {
            "tier": "Trung bình (Tiêu chuẩn)",
            "badge_class": "tier-medium",
            "description": "Rượu vang trắng đạt chuẩn phổ thông, hương vị hài hòa, phù hợp sử dụng hàng ngày.",
        }
    return {
        "tier": "Chất lượng cao / Rượu ngon",
        "badge_class": "tier-high",
        "description": "Rượu vang trắng thượng hạng, độ cồn và độ axit cân bằng tuyệt hảo.",
    }
