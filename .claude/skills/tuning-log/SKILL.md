---
name: tuning-log
description: Ghi luồng suy nghĩ khi train và test vào notebooks/TUNING.md bằng tiếng Việt. Dùng trước và sau mỗi lần train model, đánh giá model hoặc kiểm tra dữ liệu.
argument-hint: "[lần chạy cần ghi]"
---

Lần chạy cần ghi: $ARGUMENTS

Nếu dòng trên trống, lấy lần chạy từ cuộc trò chuyện.

`notebooks/TUNING.md` là nhật ký của người train model, để sau này cả nhóm đọc lại và tự trình bày được với giảng viên: đã làm gì, ra sao, vì sao đổi hướng. Người nghe sẽ hỏi "tại sao", nên phần lý do quan trọng hơn phần số liệu.

## Trước khi chạy

Đọc các mục gần nhất trong `notebooks/TUNING.md` (chưa có file thì tạo), rồi thêm mục mới với ba phần đầu của mẫu: vì sao chạy, cách chạy, dự đoán. Không sửa lại dự đoán sau khi đã thấy kết quả. Đoán sai cũng có ích, vì nó cho thấy đã hiểu nhầm điều gì.

## Sau khi chạy

Điền phần kết quả, giải thích và điều chỉnh, rồi thêm một dòng vào bảng tổng hợp ở đầu file.

- Số liệu chép từ log thật. Thiếu số nào thì ghi "chưa đo".
- Tách điều đã thấy trong số liệu khỏi điều mới là phỏng đoán. Với phỏng đoán, nêu cách kiểm tra.
- Điều chỉnh phải xuất phát từ một dấu hiệu cụ thể trong kết quả. Nêu cả hướng khác đã cân nhắc và lý do chưa chọn.
- Nếu đổi nhiều thứ cùng lúc, nói rõ rằng không biết chắc thay đổi nào tạo ra khác biệt.
- Không chỉnh model theo kết quả trên tập test. Chọn cấu hình bằng tập dev/val.

## Giọng văn

Không dùng từ "mình" hay ngôi thứ nhất nào khác. Viết thành câu đầy đủ, dễ hiểu với bạn cùng nhóm. Thuật ngữ xuất hiện lần đầu thì giải thích ngắn ngay tại chỗ. Ví dụ:

> F1 của "giá" chỉ 0,52 trong khi ba khía cạnh kia trên 0,70. Xem lại dữ liệu thì thấy rất ít review nhắc đến giá, nên model đoán "không đề cập" gần như mọi lúc. Vì vậy lần sau sẽ tăng trọng số loss cho các nhãn hiếm. Chưa tăng số epoch, vì loss trên dev đã tăng lại từ epoch 4, học thêm chỉ làm model thuộc lòng tập train.

Các số trong ví dụ là minh hoạ, không chép vào `notebooks/TUNING.md`.

## Mẫu

Đầu file có bảng tổng hợp:

```markdown
# Nhật ký train và test

| Lần | Ngày | Thay đổi chính | Kết quả chính | Kết luận |
| --- | --- | --- | --- | --- |
```

Mỗi lần chạy là một mục, mới nhất ở cuối:

```markdown
## Lần N · YYYY-MM-DD · Tên ngắn

### Tại sao cần chạy lần này
Câu hỏi muốn trả lời, và dấu hiệu từ lần trước dẫn đến nó.

### Chạy như thế nào
Dữ liệu (file, số review), model, tham số, seed, GPU, commit. Nêu rõ điểm khác so với lần trước.

### Dự đoán
Kết quả mong đợi và lý do.

### Kết quả
Bảng số liệu theo từng khía cạnh, thời gian chạy, nơi lưu checkpoint hoặc log.

### Hiểu kết quả này ra sao
So với dự đoán, điều gì đúng, điều gì sai, và vì sao.

### Điều chỉnh tiếp theo và lý do
Đổi gì, vì sao theo hướng đó, và kết quả nào sẽ cho thấy hướng đó sai.
```

Với lần kiểm tra dữ liệu, thay phần model và tham số bằng cách kiểm tra, và ghi dữ liệu đã được sửa thế nào.
