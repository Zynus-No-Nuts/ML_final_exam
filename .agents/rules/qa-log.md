---
trigger: always_on
---

# Luật tự động ghi chép Hỏi - Đáp cho người dùng

Khi làm việc trong workspace này, luôn tuân thủ quy tắc ghi lại các câu hỏi và câu trả lời vào file **`QA_NOTES.md`** ở thư mục gốc của dự án (`QA_NOTES.md`) để người dùng có thể đọc lại và ôn tập.

## 1. Phạm vi áp dụng
- **Ghi lại** khi người dùng đặt câu hỏi tìm hiểu kiến thức, hỏi đáp về thuật toán, dữ liệu, code, cách trả lời thầy/bảo vệ đồ án, hoặc bất kỳ câu hỏi giải thích nào.
- **Không cần ghi** các yêu cầu thuần túy mang tính mệnh lệnh thao tác (như "chạy test", "sửa lỗi cú pháp dòng X", "tạo file Y") trừ khi người dùng có hỏi kèm nội dung giải thích.

## 2. Quy trình kiểm tra và cập nhật `QA_NOTES.md`
1. Nếu `QA_NOTES.md` chưa tồn tại ở thư mục gốc dự án, tạo mới file với tiêu đề `# Nhật ký Hỏi - Đáp (Q&A Notes)`.
2. Đọc `QA_NOTES.md` để kiểm tra xem câu hỏi hiện tại (hoặc câu hỏi có cùng ý nghĩa) đã xuất hiện trong file hay chưa.
3. **Nếu câu hỏi chưa có trong file:** Cập nhật (thêm vào cuối file) mục mới gồm câu hỏi của người dùng và đáp án rõ ràng, mạch lạc, giữ lại đầy đủ ý chính (và liên hệ file code trong dự án nếu có).
4. **Nếu câu hỏi đã có trong file:** Không tạo mục trùng lặp. Chỉ bổ sung vào mục sẵn có nếu lượt trả lời mới cung cấp thêm chi tiết hoặc góc nhìn mới chưa có trong file.
5. **Bảo toàn dữ liệu:** Không xóa hoặc làm mất các câu hỏi và đáp án đã ghi trước đó.

## 3. Định dạng ghi trong `QA_NOTES.md`

```markdown
## <Số thứ tự>. <Nội dung câu hỏi>
- **Ngày:** YYYY-MM-DD
- **Trả lời:**
  <Nội dung đáp án súc tích, dễ đọc lại>
```
