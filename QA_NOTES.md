# Nhật ký Hỏi - Đáp (Q&A Notes)

## 1. Trung vị trong làm sạch dữ liệu là gì?
- **Ngày:** 2026-11-28
- **Trả lời:**
  - **Trung vị (Median)** là giá trị nằm **chính giữa** của một dãy số sau khi sắp xếp tăng dần hoặc giảm dần (nếu số phần tử lẻ thì lấy phần tử giữa; nếu chẵn thì lấy trung bình cộng 2 phần tử giữa).
  - **Vai trò trong làm sạch dữ liệu:**
    1. **Điền giá trị khuyết (Missing Value Imputation):** Thay thế các ô bị thiếu (`NaN`/`Null`) bằng trung vị của cột đó thay vì xóa dòng dữ liệu.
    2. **Chống lệch dữ liệu và ngoại lai (Outliers):** Trung vị ít bị kéo lệch bởi các giá trị cực lớn hoặc cực nhỏ.
  - **Liên hệ trong dự án (`ml_algorithms.py`):** Trong `WineDataPreprocessorScratch.load_and_clean`, từng cột đặc trưng được ép kiểu số (`pd.to_numeric(..., errors="coerce")`), tính trung vị bằng `np.median(dedup_df[col].dropna().values)` và điền giá trị thiếu bằng `fillna(med)`.

## 2. Thầy bảo hiểu rõ các feature trong dữ liệu là hiểu về cái gì?
- **Ngày:** 2026-11-28
- **Trả lời:**
  Hiểu rõ các feature (đặc trưng) gồm **4 khía cạnh**:
  1. **Ý nghĩa thực tế & đơn vị đo:** Mỗi cột đo đại lượng gì, đơn vị là gì và ảnh hưởng thế nào tới đầu ra `quality`. Trong dự án (`ml_algorithms.py` và `myapp/views.py`), 11 chỉ số hóa lý gồm:
     - `fixed acidity` (`g/dm³`): độ axit cố định.
     - `volatile acidity` (`g/dm³`): độ axit bay hơi (quá cao dễ gây mùi chua gắt như giấm).
     - `citric acid` (`g/dm³`): axit citric (tạo vị tươi mát).
     - `residual sugar` (`g/dm³`): đường dư (độ ngọt).
     - `chlorides` (`g/dm³`): muối khoáng.
     - `free sulfur dioxide` (`mg/dm³`): $\text{SO}_2$ tự do (chống oxy hóa, vi khuẩn).
     - `total sulfur dioxide` (`mg/dm³`): tổng $\text{SO}_2$.
     - `density` (`g/cm³`): khối lượng riêng.
     - `pH`: độ pH (tính axit/bazơ).
     - `sulphates` (`g/dm³`): muối sunfat.
     - `alcohol` (`% vol`): nồng độ cồn.
  2. **Kiểu dữ liệu, miền giá trị hợp lệ & ngoại lai:** Biết khoảng giá trị bình thường (được cấu hình trong `FEATURE_METADATA` ở `myapp/views.py`, ví dụ `pH` từ `2.5`–`4.5`, `density` từ `0.980`–`1.040`) để phát hiện dữ liệu nhiễu/nhập sai.
  3. **Phân bố & thang đo (Scale):** Biết cột có bị lệch không để chọn điền thiếu bằng median/mean, và nhận ra sự chênh lệch đơn vị giữa các cột (ví dụ `total sulfur dioxide` hàng trăm còn `chlorides` ~`0.046`) để chuẩn hóa bằng `StandardScalerScratch`.
  4. **Mối quan hệ với mục tiêu và giữa các feature:** Biết feature nào tác động mạnh tới `quality` và feature nào liên quan chặt với nhau (ví dụ `free sulfur dioxide` là một phần của `total sulfur dioxide`, `density` liên quan đến `residual sugar` và `alcohol`).

## 3. Tại sao lại dùng trung vị thay vì trung bình?
- **Ngày:** 2026-11-28
- **Trả lời:**
  - **Trung bình (Mean)** cộng toàn bộ giá trị rồi chia đều nên rất dễ bị kéo lệch bởi một vài giá trị ngoại lai quá lớn hoặc quá nhỏ (ví dụ `[2, 3, 4, 5, 60]` có Mean = `14.8` không đại diện cho số đông, còn Median = `4`).
  - **Trung vị (Median)** chỉ phụ thuộc vào vị trí chính giữa sau khi sắp xếp nên **bền vững trước outlier và dữ liệu phân bố lệch (skewed)**.
  - **Khi nào dùng:** Dùng **Mean** khi dữ liệu đối xứng (gần phân bố chuẩn) và không có outlier; dùng **Median** khi dữ liệu bị lệch hoặc có outlier (an toàn hơn khi làm sạch dữ liệu thực tế như trong `WineDataPreprocessorScratch` ở `ml_algorithms.py`).

## 4. Z-score là gì?
- **Ngày:** 2026-11-28
- **Trả lời:**
  - **Z-score** (Standard Score) đo khoảng cách từ một giá trị $x$ đến giá trị trung bình $\mu$, tính theo đơn vị độ lệch chuẩn $\sigma$:
    $$z = \frac{x - \mu}{\sigma}$$
  - **Ý nghĩa:** $z = 0$ là đúng bằng trung bình; $z > 0$ là lớn hơn trung bình; $z < 0$ là nhỏ hơn trung bình. Sau chuẩn hóa, dữ liệu có trung bình $\approx 0$ và độ lệch chuẩn $= 1$.
  - **Vai trò:** Đưa các feature khác đơn vị về cùng thang đo (tránh cột số lớn lấn át cột số nhỏ), giúp Gradient Descent hội tụ nhanh/ổn định và KNN tính khoảng cách công bằng.
  - **Liên hệ trong dự án (`ml_algorithms.py`):** Cài đặt trong lớp `StandardScalerScratch` (`fit` tính `mean_` và `std_`, thay `std < 1e-8` thành `1.0` để tránh chia cho 0; `transform` tính `(X - mean_) / std_`). Chỉ `fit` trên tập Train để tránh rò rỉ dữ liệu (*Data Leakage*).

## 5. Khi thầy hỏi tại sao em lại chọn 2 thuật toán này để áp dụng cho dự án này thì trả lời như thế nào?
- **Ngày:** 2026-11-28 (Bổ sung: 2026-11-29)
- **Trả lời:**
  Hai thuật toán được chọn trong `ml_algorithms.py` và `train_compare.py` là **Linear Regression (Gradient Descent)** (`LinearRegressionScratch`) và **K-NN Regressor** (`KNNRegressorScratch`, `weights='distance'`, thử `k = 3, 5, 7, 10, 15`):
  1. **Đúng bản chất bài toán Hồi quy & yêu cầu From Scratch:** Đầu vào là 11 chỉ số số thực, đầu ra là điểm `quality` liên tục; kích thước dữ liệu vừa phải (3.961 mẫu sạch), cả 2 thuật toán có nền tảng toán học rõ ràng để tự cài đặt 100% bằng NumPy.
  2. **Đối chứng 2 trường phái đối lập:**
     - **Linear Regression** là mô hình tham số, tuyến tính toàn cục, đóng vai trò **baseline** nhẹ và dễ giải thích trọng số.
     - **K-NN Regressor** là mô hình phi tham số, cục bộ/phi tuyến, dự đoán theo các mẫu rượu có thành phần hóa lý tương đồng nhất.
  3. **Hưởng lợi trực tiếp từ chuẩn hóa Z-score:** Cả Gradient Descent và khoảng cách Euclidean của KNN đều hoạt động hiệu quả hơn sau khi chuẩn hóa bằng `StandardScalerScratch`.
  - **Giải thích cụ thể vì sao 2 thuật toán này hợp lý với dữ liệu và bài toán rượu vang:**
    1. *Hợp với loại bài toán (Hồi quy thay vì Phân loại hay Gom cụm):* Dữ liệu đã có nhãn điểm `quality` từ `3` đến `9` mang tính thứ tự liên tục (đoán `5.8` cho mẫu `6` tốt hơn hẳn đoán `3`), đồng thời nhãn bị lệch rất nặng (điểm `6` có `1.788` mẫu, điểm `9` chỉ có `5` mẫu), nên Hồi quy xử lý hợp lý hơn chia 7 lớp phân loại.
    2. *Hợp với hình dạng dữ liệu (`11` cột số thực, `3.961` mẫu sạch):* Toàn bộ 11 cột đều là số thực liên tục (không có văn bản hay ảnh), rất khớp để nhân trọng số ở Linear Regression và tính khoảng cách hình học ở K-NN. Số chiều ít (`11` chiều) giúp K-NN không bị thưa dữ liệu, còn cỡ mẫu Train (`3.169` mẫu) đủ gọn để K-NN vector hóa NumPy dự đoán tức thời trên Web và không quá nhỏ như khi ép dùng Deep Learning.
    3. *Phản ánh đúng 2 cách đánh giá rượu trong thực tế:*
       - **Linear Regression** đại diện cho kiểu "cộng trừ theo công thức chung" (cồn cao hơn thường kéo điểm lên, axit bay hơi hay muối cao thường kéo điểm xuống) — dùng làm thước đo chuẩn ban đầu (baseline).
       - **K-NN** đại diện cho kiểu "so sánh với những chai rượu có công thức hóa học giống nhất" — bắt được sự cân bằng/phối hợp phi tuyến giữa các chất (chẳng hạn độ ngọt và độ chua phải cân bằng nhau mới ngon) mà công thức cộng trừ thẳng của Linear không bắt được. Thực tế `K-NN (k=15)` đạt `Test RMSE = 0.7561`, tốt hơn `Linear` (`0.7794`).
    4. *Hợp với yêu cầu tự cài đặt & triển khai Web:* Cả 2 đều đủ gọn để tự viết 100% toán học bằng NumPy (không dùng `scikit-learn`) và đóng gói nhẹ vào `best_model.pkl` (~350 KB) cho Django phục vụ nhanh.
  - **Nhược điểm cần biết khi thầy hỏi thêm:** Linear Regression yếu với quan hệ phi tuyến; K-NN phải lưu toàn bộ tập Train khi dự đoán (tốn bộ nhớ/thời gian nếu dữ liệu cực lớn) và nhạy cảm với thang đo nếu chưa chuẩn hóa.

## 6. Mô hình tuyến tính và mô hình phi tuyến/cục bộ là gì?
- **Ngày:** 2026-11-28
- **Trả lời:**
  - **Mô hình tuyến tính (Linear Model — ví dụ `LinearRegressionScratch`):** Giả định đầu ra là tổ hợp bậc nhất của các đầu vào ($\hat{y} = w_1 x_1 + \dots + w_n x_n + b$, tức đường thẳng/mặt phẳng/siêu phẳng). Có tính **toàn cục**: dùng chung 1 bộ trọng số $(w, b)$ cho toàn bộ dữ liệu.
  - **Mô hình phi tuyến (Nonlinear Model):** Biểu diễn được các quan hệ cong, gấp khúc hoặc theo ngưỡng (ví dụ các chất hóa học ở mức vừa phải thì ngon, quá thấp hoặc quá cao đều làm giảm chất lượng).
  - **Mô hình cục bộ (Local Model — ví dụ `KNNRegressorScratch`):** Không học công thức chung cho toàn bộ tập dữ liệu, mà khi dự đoán cho 1 điểm chỉ xét **$k$ láng giềng gần nhất xung quanh điểm đó**. Nhờ thay đổi linh hoạt theo từng vùng dữ liệu, K-NN xử lý được các quy luật phi tuyến cục bộ.

## 7. Nếu thầy hỏi tại sao em lại chọn 2 thuật toán này cho dữ liệu mẫu này thì sao?
- **Ngày:** 2026-11-28
- **Trả lời:**
  Bám thẳng vào đặc điểm thực tế của file `winequality-white.csv` và kết quả trong `best_model.pkl`:
  1. **Cấu trúc dữ liệu phù hợp:** Bộ dữ liệu có 4.898 dòng, lọc 937 dòng trùng lặp còn **3.961 mẫu sạch** (0 giá trị thiếu), gồm **11 đặc trưng đều là số thực liên tục (`float64`)**. Số chiều nhỏ (11 chiều) và cỡ mẫu vừa giúp K-NN tính khoảng cách Euclidean chính xác, nhanh và không bị thưa dữ liệu, đồng thời Linear Regression tối ưu rất gọn.
  2. **Phân bố nhãn `quality` (3–9) lệch/mất cân bằng nặng:** Trong 3.961 mẫu sạch, điểm tập trung chủ yếu ở `5` (1.175), `6` (1.788), `7` (689), còn mức `3` chỉ có 20 mẫu và mức `9` chỉ có 5 mẫu. Chọn bài toán **Hồi quy** giữ được tính thứ tự liên tục thay vì chia 7 lớp phân loại mất cân bằng.
  3. **Dữ liệu kết hợp cả quan hệ tuyến tính và phi tuyến:**
     - Một số feature có tương quan tuyến tính khá rõ với `quality` như `alcohol` (`+0.463`), `density` (`-0.338`), `chlorides` (`-0.218`), `volatile acidity` (`-0.191`) $\rightarrow$ **Linear Regression** bắt tốt xu hướng chung.
     - Nhiều feature khác có tương quan tuyến tính rất thấp như `citric acid` (`0.007`), `free sulfur dioxide` (`0.011`), `sulphates` (`0.053`) do tác động theo ngưỡng phi tuyến/tương tác $\rightarrow$ **K-NN** tìm tổ hợp 11 chất giống nhau để xử lý phần phi tuyến này.
  4. **Bằng chứng thực nghiệm trên tập Test (`best_model.pkl`):**
     - `Linear Regression (Gradient Descent)`: `Test RMSE = 0.7794`, `Test MAE = 0.5974`, `Test R2 = 0.2603`.
     - `K-NN Regressor (k=15, weights='distance')`: `Test RMSE = 0.7561`, `Test MAE = 0.5791`, `Test R2 = 0.3037` (vượt trội hơn trên cả 3 chỉ số, xác nhận dữ liệu có quy luật phi tuyến/cục bộ).

## 8. Giải thích các thuật ngữ: mô hình tham số, phi tham số, tuyến tính toàn cục, cục bộ/phi tuyến, baseline, giải thích trọng số
- **Ngày:** 2026-11-29
- **Trả lời:**
  1. **Mô hình tham số (Parametric — `LinearRegressionScratch`):**
     - Toàn bộ kiến thức sau khi học được nén gọn vào **số lượng tham số cố định** (trong dự án là đúng `12` con số: `11` trọng số `weights` + `1` `bias`). Học xong chỉ cần giữ `12` số này để dự đoán, kích thước mô hình không phình to khi thêm dữ liệu.
  2. **Mô hình phi tham số (Non-parametric — `KNNRegressorScratch`):**
     - Không nén dữ liệu thành một công thức có số trọng số cố định (vẫn có siêu tham số `k`, nhưng không cố định bộ trọng số `w`), mà **lưu toàn bộ tập Train** (`X_train_`, `y_train_` gồm `3.169` mẫu trong `ml_algorithms.py`) để tra cứu khi dự đoán. Dữ liệu tăng thì bộ nhớ lưu trữ tăng theo.
  3. **Tuyến tính toàn cục (Global Linear):**
     - *Tuyến tính:* Công thức bậc nhất ($\hat{y} = Xw + b$), giả định tăng/giảm một chất luôn làm điểm thay đổi đều tăm tắp.
     - *Toàn cục:* Áp dụng **duy nhất một công thức chung** cho mọi chai rượu trên toàn bộ dữ liệu (từ rượu ngọt đến rượu chua).
  4. **Cục bộ / Phi tuyến (Local / Non-linear):**
     - *Cục bộ:* Khi dự đoán 1 mẫu, K-NN chỉ nhìn vào **vùng láng giềng gần nhất** ($k$ mẫu giống nhất xung quanh điểm đó) chứ không dùng quy luật chung của cả tập dữ liệu.
     - *Phi tuyến:* Nhờ thay đổi linh hoạt theo từng vùng cục bộ, K-NN mô tả được các quan hệ cong hoặc theo ngưỡng (vừa phải thì ngon, quá ít hay quá nhiều đều dở).
  5. **Baseline (Mô hình chuẩn cơ sở):**
     - Là **mốc so sánh tối thiểu ban đầu**. Thường chạy một mô hình đơn giản, nhanh nhất (`Linear Regression` đạt `Test RMSE = 0.7794`, `Test R2 = 26.03%`) làm thước đo, rồi kiểm chứng xem mô hình phức tạp/linh hoạt hơn (`K-NN k=15` đạt `Test RMSE = 0.7561`, `Test R2 = 30.37%`) có vượt qua được mốc này hay không.
  6. **Dễ giải thích trọng số (Interpretable Weights):**
     - Ở `LinearRegressionScratch`, nhìn trực tiếp vào dấu (`+`/`-`) và độ lớn của `self.weights` biết ngay từng chất kéo điểm rượu lên hay xuống (ví dụ `alcohol` kéo lên, `volatile acidity` kéo xuống); còn `K-NN` chỉ suy đoán theo các mẫu giống nhất nên không cho ra trọng số từng chất.

## 9. Khi so sánh 2 thuật toán với nhau, so sánh điểm nào, lấy cơ sở và làm thế nào để biết thuật toán nào tốt hơn?
- **Ngày:** 2026-11-29
- **Trả lời:**
  1. **Cơ sở để so sánh công bằng ("cùng sân chơi"):**
     - Cùng dữ liệu sạch (`3.961` mẫu sau `drop_duplicates()`), cùng tập chia `80% Train / 20% Test` với `random_state=42`, cùng bộ chuẩn hóa `StandardScalerScratch` (`fit` trên Train), và **chỉ lấy kết quả trên tập Test** để chấm điểm (không dùng điểm Train vì `KNN weights='distance'` có `Train MAE = 0`, `Train R2 = 1.0` do tự khớp chính nó).
  2. **Các điểm đem ra so sánh:**
     - **Nhóm chỉ số độ chính xác hồi quy trên tập Test (quan trọng nhất):**
       - `Test RMSE` *(nhỏ hơn là tốt hơn — phạt nặng sai số lớn)*.
       - `Test MAE` *(nhỏ hơn là tốt hơn — sai số tuyệt đối trung bình)*.
       - `Test R2` *(lớn hơn là tốt hơn — % biến thiên dữ liệu mô hình giải thích được)*.
     - **Nhóm chi phí & tính thực tiễn:** tốc độ huấn luyện vs tốc độ dự đoán (Linear dự đoán rất nhanh; KNN cần tập Train nhưng đã vector hóa ma trận nên vẫn nhanh trên Web), dung lượng lưu trữ (`best_model.pkl` ~355 KB), khả năng giải thích hệ số (`weights` của Linear vs không có trọng số ở KNN) và mức độ chống Overfitting (thử nhiều `k = 3, 5, 7, 10, 15` cho KNN).
  3. **Cách quyết định thuật toán nào tốt hơn trong `train_compare.py`:**
     - Dùng hàm chọn tự động: `min(candidate_models, key=lambda m: (m["test_metrics"]["RMSE"], -m["test_metrics"]["R2"]))` (ưu tiên `Test RMSE` thấp nhất, nếu bằng nhau thì lấy `Test R2` cao nhất).
     - Kết quả thực nghiệm cho thấy `K-NN (k=15)` (`Test RMSE = 0.7561`, `Test MAE = 0.5791`, `Test R2 = 0.3037`) vượt trội hơn `Linear Regression` (`Test RMSE = 0.7794`, `Test MAE = 0.5974`, `Test R2 = 0.2603`) trên cả 3 chỉ số nên được chọn làm mô hình tốt nhất.

## 10. Giải thích các thuật ngữ trong 2 thuật toán và các đại lượng dùng để so sánh thuật toán
- **Ngày:** 2026-11-29
- **Trả lời:**
  1. **Thuật ngữ trong `LinearRegressionScratch` (`ml_algorithms.py`):**
     - `weights` ($w$) & `bias` ($b$): `weights` gồm `11` trọng số cho biết mỗi chỉ số hóa lý kéo điểm rượu lên (`+`) hay xuống (`-`); `bias` là hệ số nền tự do.
     - `learning_rate` ($\alpha = 0.05$): Tốc độ học (độ lớn bước nhảy mỗi lần cập nhật $w, b$; quá lớn sẽ văng khỏi đáy, quá nhỏ sẽ hội tụ chậm).
     - `n_iterations` / `epochs` (`2500`): Số vòng lặp huấn luyện trên tập Train.
     - `MSE` (`mse_loss`) & `loss_history`: Sai số bình phương trung bình $\frac{1}{N}\sum(\hat{y}-y)^2$ đo độ lệch mỗi vòng; `loss_history` lưu toàn bộ chuỗi MSE qua `2500` vòng để kiểm tra hội tụ.
     - `l2_penalty` ($\lambda = 10^{-4}$): Phạt độ lớn trọng số ($\lambda\|w\|^2$) để tránh `weights` quá lớn gây Overfitting.
     - `Gradient Descent` (`dw`, `db`): Tính đạo hàm độ dốc rồi bước ngược chiều dốc để tối thiểu hóa hàm mất mát.
  2. **Thuật ngữ trong `KNNRegressorScratch` (`ml_algorithms.py`):**
     - `k` (`3, 5, 7, 10, 15`): Số láng giềng gần nhất tham gia suy đoán điểm. `k` nhỏ dễ nhiễu, `k` lớn vừa phải (`15`) giúp làm mượt nhiễu.
     - `Euclidean Distance`: Khoảng cách đường thẳng giữa 2 mẫu rượu trong không gian `11` chiều (tính nhanh bằng khai triển ma trận vector hóa $\|A-B\|^2 = \|A\|^2 + \|B\|^2 - 2AB^T$).
     - `weights='distance'` vs `'uniform'`: `'uniform'` chia trung bình đều; `'distance'` lấy trọng số nghịch đảo khoảng cách $w_i = 1/(d_i + \epsilon)$ (mẫu càng giống/gần thì ảnh hưởng càng lớn; $\epsilon = 10^{-8}$ tránh chia cho `0`).
     - `Overfitting` / `Underfitting`: *Overfitting* là khớp quá sát dữ liệu Train nhưng sai khi gặp Test (ví dụ KNN `k=3` đạt `Train R2 = 1.0` nhưng `Test RMSE = 0.7895`); *Underfitting* là mô hình quá đơn giản, cả Train lẫn Test đều kém.
  3. **Các đại lượng so sánh thuật toán (`train_compare.py`):**
     - `Train` vs `Test`: `Train` (3.169 mẫu) chỉ phản ánh mức khớp lúc học; **`Test` (792 mẫu mới)** mới là thước đo khách quan để chọn mô hình.
     - `MAE` (*Mean Absolute Error*): $\frac{1}{n}\sum|y_i-\hat{y}_i|$ — sai số tuyệt đối trung bình tính theo đúng đơn vị điểm rượu (càng nhỏ càng tốt; KNN `k=15` đạt `Test MAE = 0.5791`).
     - `RMSE` (*Root Mean Squared Error*): $\sqrt{\frac{1}{n}\sum(y_i-\hat{y}_i)^2}$ — phạt nặng các dự đoán lệch lớn (outliers), luôn $\ge \text{MAE}$; là **tiêu chí số 1** chọn mô hình trong `train_compare.py` (càng nhỏ càng tốt; KNN `k=15` đạt `Test RMSE = 0.7561`).
     - `R2` (*Coefficient of Determination*): $1 - \frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}$ — tỷ lệ % biến thiên chất lượng rượu mà mô hình giải thích được so với đoán bằng điểm trung bình $\bar{y}$ (càng gần `1` càng tốt; KNN `k=15` đạt `0.3037` = `30.37%`).

## 11. Khi xây dựng mô hình học máy, có nên nhìn vào dữ liệu để xác định loại học máy và thuật toán phù hợp không?
- **Ngày:** 2026-11-29
- **Trả lời:**
  **Có — đó là bước bắt buộc đầu tiên** (Khám phá dữ liệu — *EDA*) kết hợp với mục tiêu bài toán trước khi chọn thuật toán:
  1. **Có nhãn hay không có nhãn $\rightarrow$ Chọn nhánh Học máy:** Có cột đáp án `quality` (`3`–`9`) $\rightarrow$ **Học có giám sát** (*Supervised Learning*); nếu không có nhãn mới dùng Học không giám sát (gom cụm K-Means, PCA...).
  2. **Kiểu của cột nhãn `y` $\rightarrow$ Chọn Hồi quy hay Phân lớp:** Nhãn `quality` là số có thứ tự khoảng cách và bị lệch nặng (`6` có `1.788` mẫu, `9` chỉ có `5` mẫu) $\rightarrow$ chọn **Hồi quy** (đo bằng `MAE`, `RMSE`, `R2`) thay vì chia 7 lớp phân loại (đo bằng `Accuracy`/`Log Loss`).
  3. **Kiểu dữ liệu `X` & kích thước mẫu $\rightarrow$ Chọn họ mô hình:** Dữ liệu bảng toàn số thực (`11` cột), cỡ vừa (`3.961` mẫu sạch sau khi khử `937` dòng trùng) $\rightarrow$ phù hợp ML cổ điển (**Linear Regression**, **K-NN**, Tree-based), không hợp Deep Learning (dễ Overfitting) và không cần NLP/CNN.
  4. **Thang đo, ngoại lai & tính tuyến tính $\rightarrow$ Quyết định tiền xử lý và đối chứng thuật toán:**
     - Chênh lệch thang đo (`density ~0.99` vs `total sulfur dioxide` tới `440`) $\rightarrow$ bắt buộc chuẩn hóa `StandardScalerScratch` cho Gradient Descent và KNN.
     - Vừa có biến tương quan tuyến tính (`alcohol +0.463`, `density -0.338`) vừa có biến phi tuyến (`citric acid 0.007`) $\rightarrow$ chọn đối chứng `LinearRegressionScratch` (tuyến tính) với `KNNRegressorScratch` (phi tuyến/cục bộ).
  - **Nguyên tắc quan trọng:** Nhìn dữ liệu giúp **khoanh vùng đúng nhóm thuật toán ứng viên**, sau đó vẫn phải **huấn luyện thử 2–3 mô hình** (`train_compare.py`) và dựa vào chỉ số trên **tập Test** để chốt mô hình tốt nhất bằng thực nghiệm.

## 12. Tại sao lại dùng Linear Regression và K-NN Regressor thay vì các thuật toán khác?
- **Ngày:** 2026-11-29
- **Trả lời:**
  So sánh trực tiếp lý do chọn `LinearRegressionScratch` và `KNNRegressorScratch` thay vì các nhóm thuật toán khác trong dự án này:
  1. **Thay vì Học không giám sát (K-Means, DBSCAN):** Dữ liệu đã có nhãn `quality` (3–9) và mục tiêu là dự đoán điểm chất lượng cho mẫu mới chứ không phải gom cụm không nhãn.
  2. **Thay vì các thuật toán Phân lớp (Logistic Regression, Naive Bayes, SVM phân lớp):** Nhãn `quality` có thứ tự liên tục và lệch nặng (`6` có `1.788` mẫu, `9` chỉ có `5` mẫu); thuật toán phân lớp bỏ qua khoảng cách số học giữa các mức điểm.
  3. **Thay vì Deep Learning (MLP, CNN...):** Dữ liệu là bảng số thực cỡ vừa (`3.961` mẫu sạch, `11` cột), không phải ảnh/văn bản; mạng nơ-ron sâu dễ bị Overfitting và quá nặng nề không cần thiết.
  4. **Thay vì SVR (Support Vector Regression) hoặc Tree Ensemble (Random Forest, XGBoost):**
     - *Yêu cầu cốt lõi của đồ án là cài đặt 100% From Scratch bằng NumPy (không dùng `scikit-learn`):* Tự viết SVR (giải tối ưu bậc hai) hay XGBoost/Random Forest nhiều tầng cây rẽ nhánh phức tạp, khó kiểm chứng từng bước toán học khi bảo vệ. Ngược lại, **Linear Regression (Gradient Descent)** và **K-NN (khoảng cách Euclidean vector hóa)** có toán học tinh gọn, minh bạch để tự cài đặt hoàn chỉnh trong `ml_algorithms.py`.
     - *Đối chứng 2 trường phái rõ rệt nhất:* Một bên là mô hình tham số tuyến tính toàn cục (`Linear`), một bên là phi tham số cục bộ/phi tuyến (`K-NN`), cùng tận dụng chuẩn hóa Z-score (`StandardScalerScratch`) và vừa khít với dữ liệu ít chiều (`11` cột), cỡ vừa (`3.169` mẫu Train).
     - *(Ghi chú mở rộng nếu thầy hỏi thêm:)* Ngoài thực tế khi được dùng thư viện, Random Forest hoặc XGBoost có thể cho độ chính xác cao hơn trên dữ liệu bảng; đây cũng là hướng nâng cấp hợp lý cho đồ án.

## 13. Baseline là gì, tác dụng và lý do cần Baseline?
- **Ngày:** 2026-11-30
- **Trả lời:**
  1. **Baseline là gì?**
     - **Baseline (Mô hình chuẩn cơ sở / Mốc sàn)** là mô hình đơn giản, dễ cài đặt và chạy nhanh nhất được xây dựng đầu tiên để tạo ra **một mức điểm chuẩn tối thiểu (benchmark)** cho bài toán.
     - Trong dự án này, `LinearRegressionScratch` đóng vai trò là **Baseline thuật toán** (`Test RMSE = 0.7794`, `Test MAE = 0.5974`, `Test R2 = 26.03%`); ngoài ra còn có mức sàn ngây thơ là đoán mọi chai bằng điểm trung bình $\bar{y}$ (tương ứng `R2 = 0%`).
  2. **Tác dụng của Baseline:**
     - **Làm thước đo đối chứng:** Kiểm chứng xem mô hình linh hoạt hơn (`KNNRegressorScratch k=15`: `Test RMSE = 0.7561`, `Test R2 = 30.37%`) có thực sự tốt hơn mô hình đơn giản nhất hay không.
     - **Kiểm tra lỗi quy trình (Sanity Check):** Nếu đến cả Baseline đơn giản còn ra kết quả tệ hơn đoán mò ($R^2 < 0$), ta phát hiện ngay lỗi ở khâu tiền xử lý, chia Train/Test hoặc chuẩn hóa dữ liệu.
     - **Nhận diện bản chất dữ liệu:** Việc `K-NN` vượt qua mốc `Linear Regression` (`+4.34%` $R^2$) là bằng chứng thực nghiệm xác nhận dữ liệu có quy luật phi tuyến tính.
     - **Cân nhắc đánh đổi chi phí – hiệu quả:** Biết mô hình mới tăng được bao nhiêu độ chính xác so với độ phức tạp bỏ ra.
  3. **Lý do bắt buộc phải có Baseline:**
     - **Tránh con số "vô nghĩa":** Nói một mô hình đạt `RMSE = 0.7561` là vô nghĩa nếu không có mốc để so là tốt hơn cái gì.
     - **Tránh phức tạp hóa không cần thiết (Over-engineering):** Nếu mô hình đơn giản đã giải quyết tốt bài toán thì không cần dùng mô hình nặng nề tốn tài nguyên.
     - **Chuẩn hóa quy trình thử nghiệm khoa học:** Giúp đảm bảo bộ khung chia dữ liệu, chuẩn hóa và hàm đo `MAE`, `RMSE`, `R2` chạy đúng trước khi so sánh nhiều mô hình nâng cao hơn.

## 14. Nếu thầy hỏi em xây dựng 2 thuật toán này như thế nào (chi tiết cài đặt trong code)?
- **Ngày:** 2026-11-30
- **Trả lời:**
  Cả 2 thuật toán đều được cài đặt **100% từ đầu bằng NumPy** (không dùng `scikit-learn`) trong file `ml_algorithms.py` theo cấu trúc chuẩn `fit()` / `predict()`, chạy trên dữ liệu đã qua `WineDataPreprocessorScratch`, `train_test_split_scratch` (80/20) và `StandardScalerScratch`:
  1. **Xây dựng `LinearRegressionScratch` (`ml_algorithms.py`):**
     - **Khởi tạo (`__init__`, `fit`):** Khởi tạo vector trọng số `self.weights = np.zeros(n_features)` (`11` số `0`), `self.bias = 0.0`, cùng `learning_rate=0.05`, `n_iterations=2500`, `l2_penalty=1e-4`.
     - **Vòng lặp Gradient Descent (`2.500` lần):**
       1. Tính dự đoán `y_pred = np.dot(X_arr, self.weights) + self.bias`.
       2. Tính sai số `errors = y_pred - y_arr` và lưu `mse_loss` vào `self.loss_history` để theo dõi hội tụ.
       3. Tính đạo hàm riêng có phạt L2: `dw = (2.0 / n_samples) * np.dot(X_arr.T, errors) + 2.0 * self.l2_penalty * self.weights` và `db = (2.0 / n_samples) * np.sum(errors)`.
       4. Cập nhật `self.weights -= lr * dw` và `self.bias -= lr * db`.
     - **Dự đoán (`predict`):** Trả về `np.dot(X_arr, self.weights) + self.bias`.
  2. **Xây dựng `KNNRegressorScratch` (`ml_algorithms.py`):**
     - **Huấn luyện (`fit`):** Lưu toàn bộ `X_train_`, `y_train_` đã chuẩn hóa và tính sẵn bình phương chuẩn từng dòng `train_sq_norms_ = np.sum(X_train_ ** 2, axis=1)` để tăng tốc lúc dự đoán.
     - **Tính khoảng cách Euclidean vector hóa (`_compute_distance_matrix`):** Thay 2 vòng `for` bằng công thức ma trận $\|A-B\|^2 = \|A\|^2 + \|B\|^2 - 2AB^T$ (`np.dot`), kẹp giá trị âm nhỏ do làm tròn bằng `np.maximum(..., 0.0)` rồi lấy `np.sqrt`.
     - **Tìm $k$ láng giềng & suy đoán (`predict`):**
       1. Dùng `np.argpartition(dist_matrix, kth=k_eff - 1, axis=1)[:, :k_eff]` để lấy nhanh chỉ số $k$ mẫu gần nhất (không cần sort toàn mảng).
       2. Với `weights='distance'`, tính trọng số nghịch đảo khoảng cách `inv_weights = 1.0 / (knn_dists + 1e-8)` và trả về trung bình có trọng số `sum(inv_weights * knn_targets) / sum(inv_weights)`.
  3. **Kiểm chứng:** Viết thêm bộ hàm đo (`mae_scratch`, `rmse_scratch`, `r2_scratch`), kiểm thử unit test trong `test_algorithms.py` / `myapp/tests.py`, và chạy `train_compare.py` để so sánh tự động đóng gói `best_model.pkl`.
