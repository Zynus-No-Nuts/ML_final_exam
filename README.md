# Dự Án Dự Đoán Chất Lượng Rượu Vang Trắng (DuDoanChatLuongRuouVang)

Hệ thống Web Django dự đoán chất lượng rượu vang trắng dựa trên tập dữ liệu chuẩn UCI `winequality-white.csv` (4.898 mẫu gốc). Toàn bộ khâu **Tiền xử lý dữ liệu (`drop_duplicates`, `StandardScalerScratch`)**, **Chia tập dữ liệu (`train_test_split_scratch`)**, **Huấn luyện mô hình (`LinearRegressionScratch` & `KNNRegressorScratch`)** và **Đánh giá chỉ số (`MAE`, `RMSE`, `R²`)** đều được cài đặt **100% từ đầu (From Scratch)** bằng `numpy` và `pandas` (tuyệt đối không sử dụng `scikit-learn`).

---

## 1. Cấu trúc tất cả các file trong dự án

```text
D:\ML\DuDoanChatLuongRuouVang\
├── manage.py                       # Công cụ dòng lệnh quản trị & chạy server Django
├── train_compare.py                # [HUẤN LUYỆN] Huấn luyện, so sánh K-NN vs Linear & xuất best_model.pkl
├── test_algorithms.py              # [KIỂM THỬ THUẬT TOÁN] Kiểm thử độc lập 6/6 bài test ML From Scratch
├── ml_algorithms.py                # [THUẬT TOÁN] Cài đặt từ đầu: Tiền xử lý, Scaler, Linear, K-NN, Metrics
├── best_model.pkl                  # [MÔ HÌNH] File lưu mô hình tốt nhất + Scaler + Bảng so sánh
├── winequality-white.csv           # [DỮ LIỆU] Tập dữ liệu thực tế rượu vang trắng (sep=';')
├── db.sqlite3                      # Cơ sở dữ liệu SQLite mặc định của Django
├── README.md                       # Tài liệu hướng dẫn sử dụng & chú thích dự án
│
├── DuDoanChatLuongRuouVang\        # Thư mục cấu hình trung tâm dự án Django
│   ├── __init__.py                 # Đánh dấu gói Python
│   ├── settings.py                 # Cấu hình ứng dụng, static, templates, ngôn ngữ
│   ├── urls.py                     # Định tuyến URL gốc
│   ├── helpers.py                  # Hàm tiện ích API (parse_request, custom_response)
│   ├── wsgi.py                     # Cấu hình WSGI
│   └── asgi.py                     # Cấu hình ASGI
│
└── myapp\                          # Thư mục ứng dụng Web chính
    ├── __init__.py
    ├── admin.py
    ├── apps.py
    ├── models.py
    ├── urls.py                     # Định tuyến trang chủ ('') và API dự đoán ('submit')
    ├── views.py                    # Nạp best_model.pkl, kiểm tra 11 chỉ số hóa lý & dự đoán chất lượng
    ├── tests.py                    # Unit tests kiểm thử thuật toán thuần & API Web
    ├── migrations\
    │   └── __init__.py
    ├── templates\
    │   └── home.html               # Giao diện Web nhập 11 chỉ số rượu vang & hiển thị kết quả + bảng so sánh
    └── static\
        ├── css\
        │   └── app.css             # Giao diện CSS tối giản chủ đề rượu vang trắng
        └── img\
            ├── logo.svg            # Logo & Favicon hình ly rượu vang trắng (SVG)
            └── hero.svg            # Ảnh nền banner đầu trang chủ đề rượu vang (SVG)
```

---

## 2. Chú thích chi tiết các file trọng tâm

| File | Vai trò | Chú thích chi tiết |
| :--- | :--- | :--- |
| **`train_compare.py`** | **File huấn luyện & so sánh mô hình** | Đọc `winequality-white.csv` (`sep=';'`), lọc bỏ **937 dòng trùng lặp** bằng `drop_duplicates()` (còn **3.961 mẫu sạch**), chia 80% Train / 20% Test, chuẩn hóa bằng `StandardScalerScratch`, huấn luyện `LinearRegressionScratch` và `KNNRegressorScratch` với `k = 3, 5, 7, 10, 15`, in bảng so sánh **MAE, RMSE, R²** và lưu mô hình tốt nhất vào **`best_model.pkl`**. |
| **`ml_algorithms.py`** | **File thuật toán Học máy thuần (From Scratch)** | Cài đặt từ đầu:<br>- `WineDataPreprocessorScratch`: Đọc CSV `sep=';'`, `drop_duplicates()`, trích xuất 11 đặc trưng hóa lý.<br>- `StandardScalerScratch` & `train_test_split_scratch` (80/20, `random_state=42`).<br>- `LinearRegressionScratch`: Gradient Descent tối ưu hàm mất mát MSE, lưu `loss_history`.<br>- `KNNRegressorScratch`: Tính khoảng cách Euclidean bằng phép nhân ma trận vector hóa NumPy, trọng số nghịch đảo khoảng cách (`weights='distance'`).<br>- `mae_scratch`, `rmse_scratch`, `r2_scratch`: Bộ chỉ số đánh giá hồi quy thuần. |
| **`best_model.pkl`** | **File mô hình đã huấn luyện** | Lưu gói `(best_model, scaler, feature_names, comparison_results)` để Django nạp trực tiếp khi khởi chạy. |
| **`myapp/views.py`** | **Xử lý logic Web & API dự đoán** | Kiểm tra miền giá trị hợp lệ của 11 chỉ số hóa lý, dự đoán điểm chất lượng (thang 3–9) và phân hạng trực quan (`< 5.5`: Chất lượng thấp, `5.5 – 6.5`: Trung bình, `> 6.5`: Chất lượng cao / Rượu ngon). |
| **`myapp/templates/home.html`** | **Giao diện người dùng** | Form nhập 11 chỉ số hóa lý (có sẵn giá trị mặc định và 3 nút chọn nhanh mẫu thử), hiển thị điểm dự đoán, phân hạng chất lượng và bảng so sánh K-NN vs Hồi quy tuyến tính. |

---

## 3. Hướng dẫn chạy dự án từng bước

### Bước 1: Di chuyển vào thư mục dự án
```powershell
cd D:\ML\DuDoanChatLuongRuouVang
```

### Bước 2: Chạy huấn luyện và so sánh 2 thuật toán
```powershell
py train_compare.py
```

### Bước 3: Khởi tạo cơ sở dữ liệu mặc định & Kiểm thử tự động
```powershell
py manage.py migrate
py manage.py check
py manage.py test -v 2
```

### Bước 4: Khởi chạy ứng dụng Web Django
```powershell
py manage.py runserver
```
Sau đó mở trình duyệt truy cập: **`http://127.0.0.1:8000/`**
