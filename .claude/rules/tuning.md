# Nhật ký train và test

Mỗi lần train model hoặc test (đánh giá model, kiểm tra dữ liệu), ghi lại bằng tiếng Việt vào `notebooks/TUNING.md`, theo skill `tuning-log`. Gọi skill trước khi chạy, vì lý do và dự đoán phải được ghi trước khi có kết quả.

Lần chạy lỗi hoặc cho kết quả kém cũng phải ghi. Nếu subagent chạy thì nó báo lại cấu hình và số liệu, phiên chính ghi vào `notebooks/TUNING.md`.

Sau mỗi lần sửa `notebooks/TUNING.md`, chạy `.venv/Scripts/python.exe src/build_tuning_html.py` để cập nhật `notebooks/TUNING.html`. Không sửa tay file HTML.
