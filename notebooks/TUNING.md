# Nhật ký train và test

| Lần | Ngày       | Thay đổi chính                  | Kết quả chính                | Kết luận                    |
| --- | ---------- | ------------------------------- | ---------------------------- | --------------------------- |
| 1   | 2026-12-05 | Thêm id quán, lọc review Google | Còn 1.492 review của 30 quán | Sẵn sàng gán thử 298 review |

## Lần 1 · 2026-12-05 · Chuẩn bị review Google để gán nhãn

### Tại sao cần chạy lần này

Model cần học cả cách người ta viết review trên Google Maps, không chỉ dữ liệu VLSP 2018. Hiện có review của 30 nhà hàng, mỗi quán một file, nhưng trong file không có cột nào cho biết review thuộc quán nào. Thiếu id quán thì sau này không chia được tập train/val/test theo nhà hàng. Khi đó review của cùng một quán có thể nằm ở cả tập train lẫn tập test, và điểm test sẽ cao hơn thực tế.

### Chạy như thế nào

Chuẩn bị script `src/clean_google.py` xử lý cả 30 file:

- Id quán lấy từ ngày giờ trong tên file, nên thêm quán mới không làm đổi id cũ.
- Id review tạo từ id của Google bằng hàm băm (biến một chuỗi thành mã ngắn cố định), nên chạy lại vẫn ra id cũ.
- Bỏ tên người viết, review gần như không có dấu tiếng Việt và review trùng. Script chưa làm sạch chữ và chưa xử lý emoji.
- Chọn ngẫu nhiên 20% review để gán thử, seed 42.

### Dự đoán

Dữ liệu có 1.505 review. Qua khảo sát, nhận thấy 2 review viết không dấu và khoảng 11 review trùng, nên chờ còn khoảng 1.492 review, đủ 30 quán.

### Kết quả

| Bước                           | Số review còn lại |
| ------------------------------ | ----------------- |
| Đọc 30 file                    | 1.505             |
| Bỏ review gần như không có dấu | 1.503             |
| Bỏ review trùng                | 1.492             |

Đủ 30 quán, mỗi quán còn 46 đến 50 review. Phần gán thử có 298 review.

| Số sao    | 1   | 2   | 3   | 4   | 5   |
| --------- | --- | --- | --- | --- | --- |
| Số review | 214 | 55  | 113 | 260 | 850 |

File để gán nhãn là `data/raw/google_to_label.csv`, có cột `restaurant_id`. File này không đưa lên GitHub.

### Hiểu kết quả này ra sao

Điều đáng chú ý là dữ liệu lệch về phía khen: 1.110 trên 1.492 review (74%) có 4 hoặc 5 sao. Do đó, số lượng mã tiêu cực và trung tính cũng sẽ ít, nhưng số sao là điểm chung cho cả quán, không phải cho từng khía cạnh. Phải gán nhãn xong và đếm từng nhãn mới biết chắc.

### Điều chỉnh tiếp theo và lý do

Bước tiếp theo là hai người cùng gán 298 review, làm riêng, rồi tính Cohen's kappa (độ đồng thuận giữa hai người, đã trừ phần trùng do may rủi).
