# Bí mật trong .env

- Không bao giờ đọc, in, grep, cat hay mở file `.env`, bằng bất kỳ tool nào, kể cả khi file đang mở trong IDE. Chỉ đọc `.env.example`.
- Khi giao việc cho subagent, nhắc subagent cũng không đọc `.env`.
- Code đọc cấu hình từ biến môi trường `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. Thêm biến mới thì thêm vào `.env.example` với giá trị trống hoặc giá trị mẫu, không ghi giá trị thật.
- Không ghi API key vào code, log, notebook, báo cáo hay frontend. Frontend gọi LLM qua backend, không giữ key.
- Kiểm tra cấu hình bằng cách chạy code, không mở `.env` để xem.
