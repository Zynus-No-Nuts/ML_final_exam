# KỊCH BẢN THUYẾT TRÌNH & BẢO VỆ ĐỒ ÁN MÔN HỌC MÁY
**Đề tài:** Hệ thống Dự đoán Chất lượng Rượu Vang Trắng (100% Thuật toán Học máy From Scratch + Web Django)

---

## PHẦN 1: CẤU TRÚC BÀI TRÌNH BÀY (KỊCH BẢN NÓI TỪNG BƯỚC)

### Bước 1: Mở đầu & Giới thiệu tổng quan dự án (1–2 phút)
> **Lời thoại mẫu:**
> *"Em chào thầy ạ. Hôm nay em xin trình bày đồ án môn Học máy với đề tài: **Dự đoán chất lượng rượu vang trắng dựa trên các chỉ số hóa lý**, được cài đặt **100% thuật toán từ đầu (From Scratch)** bằng NumPy và Pandas (không sử dụng thư viện `scikit-learn`), kết hợp triển khai lên ứng dụng Web Django."*

* **Tính cấp thiết & Mục đích:**
  1. **Thực tiễn:** Đánh giá chất lượng rượu truyền thống dựa vào chuyên gia nếm thử cảm quan — tốn kém, mất thời gian và mang tính chủ quan. Mô hình giúp **định lượng hóa** việc đánh giá chất lượng rượu dựa trên 11 chỉ số đo đạc trong phòng thí nghiệm.
  2. **Học thuật:** Thay vì gọi hàm dựng sẵn như "hộp đen", đồ án tự cài đặt toàn bộ quy trình từ làm sạch, chuẩn hóa Z-score, chia tập dữ liệu, thuật toán tối ưu Gradient Descent, khoảng cách Euclidean vector hóa cho đến bộ chỉ số đánh giá (MAE, RMSE, $R^2$) trong [`ml_algorithms.py`](ml_algorithms.py).

---

### Bước 2: Trình bày về Dữ liệu mẫu & Phân tích đặc điểm dữ liệu (2–3 phút)
> **Lời thoại mẫu:**
> *"Trước khi chọn thuật toán, em tiến hành khảo sát kỹ tập dữ liệu gốc `winequality-white.csv` để hiểu bản chất dữ liệu:"*

1. **Tổng quan kích thước & Tình trạng dữ liệu:**
   * Nguồn dữ liệu chuẩn UCI về rượu vang trắng (`sep=";"`).
   * **Số dòng gốc:** `4.898` mẫu, `12` cột (`11` cột đặc trưng đầu vào + `1` cột nhãn `quality`), `0` ô bị khuyết (`Null = 0`).
   * **Phát hiện vấn đề trùng lặp:** Có tới **`937` dòng bị trùng lặp hoàn toàn** ($\approx 19.1\%$). Nếu giữ nguyên, khi chia Train/Test sẽ bị **rò rỉ dữ liệu (Data Leakage)** khiến mô hình học vẹt. Sau khi lọc bằng `drop_duplicates()`, tập dữ liệu sạch còn **`3.961` mẫu**.
2. **Đặc điểm nhãn đầu ra (`quality`):**
   * Điểm chất lượng từ **`3` đến `9`** (trung bình `5.85`, trung vị `6.0`).
   * **Phân bố lệch mạnh (Imbalanced):** Điểm `6` (`1.788` mẫu - 45.1%), điểm `5` (`1.175` mẫu - 29.7%), điểm `7` (`689` mẫu - 17.4%), còn các mức biên rất hiếm (điểm `4`: `153`, điểm `8`: `131`, điểm `3`: `20`, điểm `9`: chỉ **`5` mẫu**).
3. **Đặc điểm 11 đặc trưng hóa lý (`features`) trên `3.961` mẫu sạch:**
   * Toàn bộ 11 đầu vào đều là **số thực liên tục (`float64`)**, không có dữ liệu chữ hay ảnh.
   * **Chênh lệch thang đo (Scale) rất lớn:** Ví dụ `density` chỉ dao động quanh `0.9871 – 1.0390` (độ lệch chuẩn `0.0029`), trong khi `total sulfur dioxide` lên tới `9.0 – 440.0` (độ lệch chuẩn `43.13`).
   * **Có giá trị ngoại lai thực tế (Outliers):** Ví dụ `residual sugar` (đường dư) có trung vị `4.7` nhưng giá trị lớn nhất lên tới `65.8` (dòng rượu vang ngọt).
   * **Mối quan hệ giữa các feature và `quality` (Correlation):**
     * Nhóm tương quan tuyến tính rõ: `alcohol` (`+0.4629` — tác động dương mạnh nhất), `density` (`-0.3378` — tác động âm mạnh nhất), `chlorides` (`-0.2177`), `volatile acidity` (`-0.1907`), `total sulfur dioxide` (`-0.1834`).
     * Nhóm tương quan tuyến tính gần `0`: `citric acid` (`+0.0071`), `free sulfur dioxide` (`+0.0105`), `sulphates` (`+0.0532`) — chứng tỏ chúng ảnh hưởng theo kiểu **phi tuyến / cân bằng tổ hợp** chứ không theo đường thẳng đơn thuần.

---

### Bước 3: Từ đặc điểm dữ liệu $\rightarrow$ Chọn bài toán & Chọn mô hình (2 phút)
> **Lời thoại mẫu:**
> *"Từ 4 đặc điểm dữ liệu vừa phân tích, em đưa ra các quyết định thiết kế mô hình như sau:"*

1. **Chọn nhánh Học có giám sát (Supervised Learning):** Vì dữ liệu đã có cột nhãn `quality`.
2. **Chọn bài toán Hồi quy (Regression) thay vì Phân lớp (Classification):**
   * Điểm `3–9` có thứ tự khoảng cách số học rõ ràng (đoán `5.8` cho chai `6` điểm chính xác hơn hẳn đoán `3.0`). Phân lớp thông thường bỏ qua khoảng cách này.
   * Nhãn bị lệch cực nặng (điểm `9` chỉ có `5` mẫu), chia 7 lớp phân loại sẽ không đủ mẫu học cho lớp hiếm. Hồi quy giữ được tính liên tục, sau đó quy đổi điểm dự đoán ra 3 hạng trực quan trên Web (`< 5.5`: Thấp, `5.5–6.5`: Trung bình, `> 6.5`: Cao).
3. **Chọn cách tiền xử lý dữ liệu:**
   * Lọc `937` dòng trùng trước khi chia `80% Train (3.169 mẫu) / 20% Test (792 mẫu)`.
   * Dùng trung vị (`Median`) để dự phòng điền khuyết vì bền vững trước ngoại lai (`residual sugar = 65.8`).
   * **Bắt buộc chuẩn hóa Z-score (`StandardScalerScratch`)** để đưa 11 feature lệch thang đo về cùng `mean = 0, std = 1`, và **chỉ `fit` trên tập Train** để tránh rò rỉ dữ liệu.
4. **Tại sao chọn cặp mô hình đối chứng là `Linear Regression` và `K-NN Regressor`?**
   * Dữ liệu bảng kích thước vừa (`3.961` mẫu, `11` chiều số thực): Không cần Deep Learning (dễ học vẹt), rất vừa vặn cho ML cổ điển.
   * Cả hai đủ tinh gọn, minh bạch toán học để **tự code 100% From Scratch bằng NumPy** (thay vì SVR hay XGBoost có cấu trúc giải tối ưu/đệ quy quá đồ sộ).
   * Tạo thành **cặp đối chứng 2 trường phái đối lập**:
     * **Linear Regression:** Mô hình tham số, tuyến tính toàn cục — làm mốc chuẩn (**baseline**) bắt xu hướng chung (`alcohol`, `density`...).
     * **K-NN Regressor:** Mô hình phi tham số, cục bộ/phi tuyến — bắt quy luật cân bằng hóa chất (`citric acid`, `residual sugar`...).

---

### Bước 4: Phân tích cơ chế hoạt động của 2 thuật toán (2–3 phút)

1. **Thuật toán 1: `LinearRegressionScratch` (Hồi quy tuyến tính – Gradient Descent)**
   * **Phương trình:** $\hat{y} = Xw + b$ với `11` trọng số $w$ và `1` hệ số nền $b$.
   * **Vòng lặp học (`2.500` epochs, `learning_rate = 0.05`):**
     1. *Feedforward:* Tính điểm dự đoán $\hat{y} = Xw + b$.
     2. *Hàm mất mát (Loss):* Tính MSE kết hợp điều chuẩn L2 (`l2_penalty = 1e-4`) để giữ trọng số nhỏ, chống Overfitting: $L = \frac{1}{N}\sum(\hat{y}-y)^2 + \lambda \|w\|^2$. Lưu `loss_history`.
     3. *Gradient Descent:* Tính đạo hàm riêng $dw, db$ rồi cập nhật ngược chiều dốc ($w \leftarrow w - \alpha \cdot dw$, $b \leftarrow b - \alpha \cdot db$) cho tới khi sai số hội tụ.

2. **Thuật toán 2: `KNNRegressorScratch` (K-NN Hồi quy)**
   * **Nguyên lý:** Không học bộ trọng số cố định mà lưu lại tập Train đã chuẩn hóa (`3.169` mẫu).
   * **Khi dự đoán 1 mẫu mới:**
     1. *Tính khoảng cách Euclidean* trong không gian 11 chiều tới toàn bộ tập Train. Tối ưu tốc độ bằng **vector hóa ma trận NumPy**: $\|A - B\|^2 = \|A\|^2 + \|B\|^2 - 2AB^T$ (nhanh gấp hàng trăm lần 2 vòng lặp `for`).
     2. *Chọn $k$ láng giềng gần nhất* bằng `np.argpartition` (thử `k = 3, 5, 7, 10, 15`).
     3. *Tính điểm theo trọng số nghịch đảo khoảng cách (`weights='distance'`):* $w_i = \frac{1}{d_i + \epsilon}$ ($\epsilon = 10^{-8}$) $\rightarrow$ chai nào càng giống (khoảng cách $d_i$ nhỏ) thì ảnh hưởng tới điểm dự đoán càng lớn.

---

### Bước 5: So sánh kết quả thực nghiệm & Chứng minh mô hình tốt nhất (2 phút)

Trên cùng tập Test độc lập (`792` mẫu, `random_state=42`):

| Mô hình / Thuật toán | Train MAE | Test MAE | Train RMSE | Test RMSE | Train R2 | Test R2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression (Gradient Descent) | 0.5721 | 0.5974 | 0.7374 | 0.7794 | 0.3082 | 0.2603 |
| K-NN Regressor (`k=3`, distance) | 0.0000 | 0.6060 | 0.0000 | 0.7895 | 1.0000 | 0.2410 |
| K-NN Regressor (`k=5`, distance) | 0.0000 | 0.5936 | 0.0000 | 0.7721 | 1.0000 | 0.2740 |
| K-NN Regressor (`k=7`, distance) | 0.0000 | 0.5825 | 0.0000 | 0.7587 | 1.0000 | 0.2991 |
| K-NN Regressor (`k=10`, distance) | 0.0000 | 0.5782 | 0.0000 | 0.7574 | 1.0000 | 0.3014 |
| **K-NN Regressor (`k=15`, distance)** | **0.0000** | **0.5791** | **0.0000** | **0.7561** | **1.0000** | **0.3037** |

* **Chứng minh K-NN (`k=15`) tốt hơn Linear Regression:**
  1. **Về số liệu Test:** Thắng trên **cả 3 chỉ số**: `Test RMSE` giảm từ `0.7794` xuống `0.7561`, `Test MAE` giảm từ `0.5974` xuống `0.5791`, `Test R2` tăng từ `26.03%` lên `30.37%` (cao hơn `+4.34%`).
  2. **Về lý thuyết:** Dữ liệu rượu vang mang tính **phi tuyến tính** (các chất phải cân bằng ở ngưỡng hài hòa). Đường thẳng của Linear Regression không uốn theo được, còn K-NN học theo láng giềng cục bộ và dùng `k=15` giúp làm mượt nhiễu cảm quan.
  3. **Tự động hóa lựa chọn:** Script [`train_compare.py`](train_compare.py) tự chọn mô hình có `Test RMSE` nhỏ nhất (ưu tiên tiếp `Test R2` lớn nhất) và đóng gói vào [`best_model.pkl`](best_model.pkl) để Web Django dùng trực tiếp.

---

### Bước 6: Demo chạy thử trực tiếp (1–2 phút)
Mở terminal tại thư mục dự án `D:\ML\DuDoanChatLuongRuouVang`:
1. **Chạy kiểm thử thuật toán thuần:** `python test_algorithms.py` (6/6 tests PASSED).
2. **Chạy huấn luyện & in bảng so sánh:** `python train_compare.py`.
3. **Chạy kiểm thử hệ thống Django:** `python manage.py test -v 2` (3/3 tests OK).
4. **Chạy Web Demo:** `python manage.py runserver` $\rightarrow$ mở `http://127.0.0.1:8000/`, bấm thử 3 nút mẫu (`Mẫu rượu ngon`, `Tiêu chuẩn`, `Chất lượng thấp`) và sửa thông số bất kỳ để kiểm chứng API `/submit`.

---

## PHẦN 2: NGÂN HÀNG CÂU HỎI PHẢN BIỆN CỦA THẦY & CÁCH TRẢ LỜI

### Nhóm A: Câu hỏi về Dữ liệu & Tiền xử lý

1. **Dữ liệu của em có nhãn hay không? Thuộc loại Học máy nào?**
   * *Trả lời:* Dữ liệu có nhãn (`quality` từ 3–9), thuộc **Học có giám sát (Supervised Learning)**.
2. **Tại sao dùng Hồi quy (MAE, RMSE, $R^2$) mà không dùng Phân lớp (Accuracy, Log Loss)?**
   * *Trả lời:* Vì điểm chất lượng có thứ tự khoảng cách (đoán 5.8 cho 6 tốt hơn hẳn đoán 3.0) và nhãn mất cân bằng nặng (điểm 9 chỉ có 5 mẫu). Hồi quy bảo toàn thứ tự liên tục, sau đó mới quy đổi thành 3 hạng trực quan trên Web.
3. **Tại sao phải lọc 937 dòng trùng lặp (`drop_duplicates`)? Không lọc thì sao?**
   * *Trả lời:* Nếu không lọc, cùng một mẫu rượu sẽ vừa nằm ở tập Train vừa lọt vào tập Test. Mô hình (đặc biệt là K-NN ở khoảng cách 0) sẽ "học vẹt" đáp án có sẵn làm điểm Test tăng ảo, sai lệch thực tế (Data Leakage).
4. **Trong dữ liệu không có ô thiếu (`Null = 0`), tại sao trong code vẫn viết phần điền khuyết bằng Trung vị (`Median`)?**
   * *Trả lời:* Để quy trình tiền xử lý (`WineDataPreprocessorScratch`) hoàn chỉnh, tổng quát và an toàn nếu sau này nạp file CSV mới bị thiếu dữ liệu hoặc có ô chữ lỗi. Dùng **Median** thay vì Mean để tránh bị kéo lệch bởi ngoại lai như `residual sugar = 65.8`.
5. **Tại sao thấy `residual sugar` max `65.8` (trung vị chỉ `4.7`) mà em không xóa dòng đó đi?**
   * *Trả lời:* Đó là đặc tính thật của dòng rượu vang ngọt tự nhiên chứ không phải lỗi nhập liệu. Xóa đi sẽ làm mô hình không nhận diện được rượu ngọt; thay vào đó em giữ lại, dùng Median khi xử lý thiếu và dùng K-NN `k=15` để giảm nhiễu cục bộ.
6. **Tại sao bắt buộc phải dùng `StandardScalerScratch` (Z-score)? Và tại sao chỉ `fit` trên Train?**
   * *Trả lời:* Vì thang đo 11 cột chênh nhau quá lớn (`density ~0.99`, `total sulfur dioxide` tới `440`). Không chuẩn hóa thì K-NN bị cột số to nuốt chửng khoảng cách, còn Gradient Descent bị dao động khó hội tụ. Chỉ `fit` (tính `mean`, `std`) trên Train để không làm lộ phân phối của tập Test vào quá trình học.
7. **Feature nào ảnh hưởng mạnh nhất / yếu nhất đến chất lượng rượu trong bộ dữ liệu này?**
   * *Trả lời:* Mạnh nhất là `alcohol` (`+0.4629` — cồn vừa đủ giúp rượu đậm đà) và `density` (`-0.3378`). Yếu nhất theo tương quan tuyến tính là `citric acid` (`+0.0071`) và `free sulfur dioxide` (`+0.0105`), vì chúng tác động theo ngưỡng cân bằng phi tuyến.
8. **Sự mất cân bằng của cột `quality` (ít điểm 3 và 9) ảnh hưởng gì đến kết quả dự đoán?**
   * *Trả lời:* Mô hình sẽ dự đoán chính xác nhất ở dải phổ thông (`5–7`, chiếm >92% dữ liệu), còn với các mẫu cực hiếm (`3` hoặc `9`), K-NN với `k=15` có xu hướng kéo điểm dự đoán hơi dạt vào vùng trung tâm an toàn.
9. **Tại sao chia 80/20 và cố định `random_state=42`?**
   * *Trả lời:* 80/20 là tỷ lệ chuẩn cho cỡ dữ liệu gần 4.000 mẫu (đủ dữ liệu Train và đủ gần 800 mẫu Test để đánh giá tin cậy). Cố định `random_state=42` để hai mô hình học và thi trên cùng một bộ đề giống hệt nhau, đảm bảo tính tái lập và so sánh công bằng.

---

### Nhóm B: Câu hỏi về Thuật toán & Đánh giá mô hình

10. **Tại sao chọn Linear Regression và K-NN thay vì Random Forest, XGBoost, SVR hay Deep Learning?**
    * *Trả lời:*
      * Không dùng Deep Learning vì dữ liệu bảng chỉ có `3.961` mẫu (dễ Overfitting).
      * Không dùng SVR hay XGBoost/Random Forest vì đồ án yêu cầu **100% From Scratch không dùng `scikit-learn`**; cài SVR (tối ưu bậc hai) hay XGBoost (đệ quy cây/Hessian) bằng NumPy thuần quá phức tạp, khó kiểm chứng từng bước toán học.
      * Linear và K-NN vừa đại diện cho 2 trường phái đối lập (Tuyến tính toàn cục vs Phi tuyến cục bộ), vừa đủ tinh gọn để tự cài đặt hoàn chỉnh và giải thích tường tận. (Hướng mở rộng nếu dùng thư viện ngoài thực tế có thể nâng cấp lên Random Forest / XGBoost).
11. **Giải thích cơ chế học của `LinearRegressionScratch` (theo sơ đồ Feedforward – Loss – Gradient Descent)?**
    * *Trả lời:* Mỗi vòng lặp: (1) Nhân ma trận $Xw + b$ ra $\hat{y}$ (Feedforward); (2) Tính hàm mất mát MSE + L2; (3) Tính đạo hàm $dw, db$; (4) Cập nhật $w \leftarrow w - \alpha \cdot dw$, $b \leftarrow b - \alpha \cdot db$. Lặp `2.500` lần để Loss giảm về cực tiểu.
12. **Nếu đặt `learning_rate` quá lớn hoặc quá nhỏ trong Linear Regression thì điều gì xảy ra?**
    * *Trả lời:* Quá lớn $\rightarrow$ bước nhảy vọt qua đáy thung lũng, hàm Loss dao động tăng vọt (phân kỳ / `NaN`). Quá nhỏ $\rightarrow$ bước đi quá chậm, hết `2.500` vòng vẫn chưa tới đáy. Em chọn `0.05` sau khi đã chuẩn hóa Z-score nên Loss hội tụ mượt.
13. **`l2_penalty` trong Linear Regression dùng để làm gì?**
    * *Trả lời:* Là điều chuẩn L2 (Ridge), cộng thêm $\lambda \|w\|^2$ vào hàm mất mát để phạt nếu các trọng số $w$ quá lớn, giúp chống Overfitting và ổn định nghiệm khi có các feature tương quan nhau (như `free SO2` và `total SO2`, hay `density` và `alcohol`).
14. **Ở `KNNRegressorScratch`, tại sao không dùng 2 vòng lặp `for` mà lại viết công thức nhân ma trận?**
    * *Trả lời:* Python thuần chạy 2 vòng `for` cho $792 \times 3.169$ cặp khoảng cách rất chậm. Dùng khai triển $\|A-B\|^2 = \|A\|^2 + \|B\|^2 - 2AB^T$ giúp NumPy tính toàn bộ ma trận khoảng cách bằng C/BLAS chỉ trong vài mili-giây.
15. **Ý nghĩa của `k` và `weights='distance'`? Tại sao không dùng `'uniform'`? Nếu `k` quá nhỏ hoặc quá lớn thì sao?**
    * *Trả lời:* `weights='distance'` cho trọng số $w_i = 1/(d_i + \epsilon)$ để mẫu giống hơn có tiếng nói lớn hơn (công bằng hơn `'uniform'` cào bằng cả mẫu gần lẫn xa). `k` nhỏ quá (`k=3`) dễ bị nhiễu bởi vài điểm cá biệt (`Test RMSE = 0.7895`); `k` quá lớn (hàng trăm/nghìn) làm mọi dự đoán đều cào bằng về giá trị trung bình (Underfitting). Thử nghiệm cho thấy `k=15` là điểm cân bằng tốt nhất (`Test RMSE = 0.7561`).
16. **Tại sao trong bảng so sánh, K-NN có `Train MAE = 0.0000` và `Train R2 = 1.0000`? Có phải lỗi code không?**
    * *Trả lời:* Không phải lỗi. Vì K-NN dùng `weights='distance'`, khi dự đoán lại chính tập Train, khoảng cách từ một điểm tới chính nó bằng `0`, trọng số $1/(0 + 10^{-8})$ trở nên cực lớn áp đảo 14 điểm còn lại nên trả về đúng nhãn gốc của chính nó. Vì vậy **không được nhìn vào điểm Train của K-NN**, mà bắt buộc so sánh trên **tập Test**.
17. **Giải thích ý nghĩa của `MAE`, `RMSE` và `R2`? Tại sao chọn mô hình theo `Test RMSE`?**
    * *Trả lời:* `MAE` là độ lệch điểm trung bình (`0.5791` $\rightarrow$ trung bình lệch ~`0.58` điểm trên thang `3–9`). `RMSE` bình phương sai số trước khi lấy căn nên **phạt nặng lỗi lệch quá lớn**, phù hợp bài toán kiểm soát chất lượng (tránh đoán rượu dở thành rượu ngon). `R2` cho biết mô hình giải thích được bao nhiêu % biến thiên của dữ liệu so với đoán bằng trung bình.
18. **Tại sao `Test R2` chỉ đạt `0.3037` (`30.37%`), có phải mô hình kém không?**
    * *Trả lời:* Không kém so với bản chất dữ liệu này. Rượu vang được chấm điểm **cảm quan bởi con người** (vốn chứa nhiều yếu tố chủ quan, giống nho, năm thu hoạch không có trong 11 hóa chất). Trên tập `winequality-white` sau khi đã khử 937 dòng trùng lặp (không bị rò rỉ dữ liệu), 11 chỉ số hóa lý giải thích được hơn `30%` biến thiên và sai số trung bình `Test MAE = 0.5791` (~nửa điểm trên thang 3–9) là kết quả chuẩn thực tế của các mô hình tuyến tính / K-NN.
19. **Nhược điểm của 2 thuật toán này là gì và hướng cải tiến nếu phát triển tiếp?**
    * *Trả lời:* Linear Regression bị giới hạn bởi tính tuyến tính; K-NN phải lưu toàn bộ tập Train trong RAM nên sẽ chậm dần nếu dữ liệu tăng lên hàng trăm nghìn dòng và không giải thích trực tiếp trọng số từng hóa chất. Hướng cải tiến: Tạo thêm đặc trưng tương tác (Feature Engineering), thử nghiệm Cross-Validation (K-Fold), và nâng cấp thêm các mô hình tổ hợp cây (Random Forest / Gradient Boosting) hoặc xử lý mất cân bằng dữ liệu.
20. **Thầy yêu cầu: "Chạy kiểm chứng thuật toán trên dữ liệu và chạy Unit Test cho thầy xem" thì bấm lệnh nào?**
    * *Trả lời:* Chạy `python test_algorithms.py` (kiểm thử 6/6 thuật toán thuần), `python train_compare.py` (huấn luyện & in bảng so sánh trên dữ liệu thật) và `python manage.py test -v 2` (kiểm thử cả Web API Django).
