# Nhật ký train và test

Mỗi lần train model hoặc test (đánh giá model, kiểm tra dữ liệu), ghi lại bằng tiếng Việt vào `reports/TUNING.md`, theo skill `tuning-log`. Gọi skill trước khi chạy để ghi lý do và cách chạy. Không cần dự đoán kết quả.

Lần chạy lỗi hoặc cho kết quả kém cũng phải ghi. Nếu subagent chạy thì nó báo lại cấu hình và số liệu, phiên chính ghi vào `reports/TUNING.md`.

Sau mỗi lần sửa `reports/TUNING.md`, chạy `.venv/Scripts/python.exe src/reports/build_tuning_html.py` để cập nhật `reports/TUNING.html`. Không sửa tay file HTML.

# Tắt máy Colab

Khi chạy xong model trên Colab, tải kết quả về `models/<run_name>/`, kiểm tra file tải về khớp với bản trên Colab, rồi tự xóa runtime, không cần hỏi lại. Lần chạy lỗi cũng xóa runtime sau khi đã lấy log. Chỉ xóa runtime do Claude tạo cho lần chạy đó.
