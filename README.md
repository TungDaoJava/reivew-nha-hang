# ABSA đánh giá nhà hàng tiếng Việt (Nhóm 7)

Phân tích cảm xúc theo khía cạnh (ABSA) với PhoBERT, dữ liệu VLSP 2018 Restaurant.

## Cấu trúc thư mục

```
app/         web demo
data/        raw/ (dữ liệu gốc), clean/ (đã xử lý), labeled/ (tự gán nhãn)
models/      PhoBERT, VnCoreNLP và checkpoint
notebooks/   notebook khám phá dữ liệu
reports/     hình, bảng kết quả
scripts/     run_demo.py (chạy demo một lệnh, Windows và macOS), build_seed.py (dựng seed.sql)
src/         script Python
tests/       unittest (python -m unittest tests.test_core)
```

`data/raw/` và `models/` không đưa lên git. `models/` và dữ liệu VLSP trong `data/raw/` mỗi
máy tự tải bằng script ở bước 4. Riêng `data/raw/google_review/` (review Google Maps, repo
public nên không đưa lên) không có script tải: phải chép riêng từ người giữ dữ liệu vào thư
mục này trước khi chạy bước 6.

## Cài đặt trên Windows

Cần **Python 3.10 trở lên (64-bit, môi trường của dự án đang dùng 3.13)**, **Java 8 trở lên (64-bit)** và **Git**.
Các lệnh dưới đây chạy được trong cả Command Prompt và PowerShell, mở terminal
tại thư mục gốc của repo.

> Nếu lệnh `python` không chạy, thay bằng `py` (Python Launcher có sẵn khi cài
> Python từ python.org).

### 1. Lấy code

```bat
git clone https://github.com/TungDaoJava/reivew-nha-hang.git
cd reivew-nha-hang
```

### 2. Tạo môi trường ảo

```bat
python -m venv .venv
.venv\Scripts\activate
```

Dùng conda thì thay bằng `conda create -n absa python=3.10 -y` rồi
`conda activate absa`. Mỗi lần mở terminal mới đều phải activate lại.

### 3. Cài thư viện

Cài PyTorch trước. Máy không có GPU NVIDIA:

```bat
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Máy có GPU NVIDIA: lấy lệnh tại https://pytorch.org/get-started/locally/.

Sau đó cài phần còn lại:

```bat
python -m pip install -r requirements.txt
```

### 4. Tải dữ liệu và model

```bat
python src/download_data.py
python src/download_model.py
```

Dữ liệu vào `data/raw/`, bộ tách từ VnCoreNLP vào `models/vncorenlp/`. Nếu tải lỗi giữa
chừng, chạy lại lệnh là tải tiếp. Checkpoint đã train không
tải bằng script này: train trên Colab bằng `notebooks/train_phobert.ipynb`, hoặc tải từ
Hugging Face (xem "Tải checkpoint").

#### Tải checkpoint từ Hugging Face

Hai repo là private: cần được chủ repo cấp quyền, rồi đăng nhập một lần bằng `hf auth login`
(dán token đọc tạo ở https://huggingface.co/settings/tokens).

```sh
hf download TungDN-PTIT/absa-nhom7-phobert-vg --local-dir models/phobert-vg-lr3e5-b16
hf download TungDN-PTIT/absa-nhom7-phobert-v --local-dir models/phobert-v-lr3e5-b16
```

- `absa-nhom7-phobert-vg` (VLSP + Google, có `calibration.json`) là model chính của demo.
- `absa-nhom7-phobert-v` (chỉ VLSP) chỉ cần khi chạy `src/evaluate_test.py`.

Lệnh `hf` đi kèm huggingface_hub trong `requirements.txt`. Nếu máy báo không có lệnh `hf`, nâng
cấp huggingface_hub (`pip install -U huggingface_hub`).

### 5. Làm sạch dữ liệu

```bat
python src/clean_data.py
```

Đọc `data/raw/`, ghi `data/clean/vlsp2018_{train,dev,test}.csv` gồm cột `Review`
(văn bản đã làm sạch), `Review_segmented` (đã tách từ, dùng làm đầu vào PhoBERT)
và 12 cột nhãn. Script tự đổi nhãn 2 ↔ 3, bỏ review trùng trong train và các
review train trùng với dev/test. Chạy lại bao nhiêu lần cũng được vì luôn đọc từ
`data/raw/`.

### 6. Làm sạch review Google Maps

```bat
python src/clean_google.py
```

Đọc `data/raw/google_review/*.csv` (mỗi file là một nhà hàng, `restaurant_id` lấy từ
tên file), bỏ tên người viết, bỏ review rỗng (xét bằng `clean_text` của `clean_data.py`),
review gần như không có dấu tiếng Việt và review trùng. Ghi
`data/raw/google_to_label.csv` (bảng gán nhãn có `restaurant_id`, không có số sao, bốn cột
nhãn để trống, 20% dòng đầu có `gan_thu=1`). File này không đưa lên git
vì là review Google. Script dừng nếu `google_to_label.csv` đã có ô nhãn được điền.

### 7. Xuất nhật ký tuning ra HTML

```bat
python src/build_tuning_html.py
```

Đọc `reports/TUNING.md`, ghi `reports/TUNING.html` (một file độc lập, mở thẳng bằng trình duyệt).

### 8. Đánh giá hệ thống kết hợp PhoBERT + LLM

```bat
python src/evaluate_hybrid.py
```

Khía cạnh nào PhoBERT chưa chắc (xác suất dưới ngưỡng trong `src/hybrid_config.json`) thì hỏi LLM.
Script chấm macro-F1 của PhoBERT và của hệ thống kết hợp trên tập val Google
(`data/raw/google_split/google_val.csv`), kèm số lần gọi, token và độ trễ, ghi
`models/<run>/hybrid_val.json`. Cần Java, `.env` có `LLM_API_KEY` (xem "Chạy demo"), và tốn
vài chục lần gọi LLM; câu trả lời được cache nên chạy lại không gọi lại. **Không bao giờ chạy
trên tập test**: script chỉ đọc tập val. Test chỉ dùng một lần
khi chốt số liệu cuối.

### 9. Đánh giá cuối trên tập test

```bat
python src/evaluate_test.py
```

**Chỉ chạy một lần**, sau khi đã chốt cấu hình (`src/hybrid_config.json`, prompt, checkpoint).
So 4 cấu hình (PhoBERT chỉ VLSP, PhoBERT VLSP+Google, LLM xử lý toàn bộ, hệ thống kết hợp) trên
test VLSP (`data/aspects/vlsp2018_test.csv`) và test Google (`data/raw/google_split/google_test.csv`),
in macro-F1 và chỉ số vận hành (ô chuyển LLM, ô cần kiểm duyệt, token, độ trễ). Cần `.env` có
`LLM_API_KEY`; khoảng 1000 lần gọi LLM, chạy song song (`--workers`, mặc định 4). Thêm
`--price-in` và `--price-out` (USD cho 1 triệu token) để in chi phí. Ghi `reports/test_results.json`
(chỉ số liệu, không có văn bản review) và `models/test_eval/predictions_{vlsp,google}.csv`. Nếu
`reports/test_results.json` đã có thì script dừng; `--force` chỉ để gọi lại các lần LLM bị lỗi
(câu trả lời tốt đã cache nên không gọi lại).

## Chạy demo

Cần: Python 3.10 trở lên với môi trường ảo `.venv` đã cài `requirements.txt` và torch (bước 2
và 3), Java 8 trở lên, Node 18 trở lên, `models/vncorenlp/` (bước 4) và checkpoint
`models/phobert-vg-lr3e5-b16/` (có `best.pt`, `config.json`, `calibration.json`, tokenizer).

Tạo môi trường ảo trên macOS (Windows xem bước 2 và 3):

```sh
python3 -m venv .venv
.venv/bin/pip install torch
.venv/bin/pip install -r requirements.txt
```

1. Chép `.env.example` thành `.env`, điền `LLM_API_KEY` (không đưa `.env` lên git). Muốn dùng
   checkpoint khác thì đặt `ABSA_MODEL_DIR`. Thiếu key vẫn chạy được, nhưng ô PhoBERT chưa
   chắc sẽ chuyển sang "Cần kiểm duyệt".
2. Chạy một lệnh (tự `npm install` lần đầu, nạp model mất 10 đến 20 giây):

```bat
python scripts/run_demo.py
```

macOS: `python3 scripts/run_demo.py`. Script chạy backend (cổng 8080) và Vite dev server
(cổng 5173), rồi in http://127.0.0.1:5173; Ctrl+C tắt cả hai. Thêm `--build` để build giao
diện rồi chỉ chạy backend, mở http://127.0.0.1:8080 (backend phục vụ thư mục `dist`).

Chạy tay thay cho script: `python app/backend/main.py`, rồi trong `app/frontend` chạy
`npm install` và `npm run dev` (hoặc `npm run build` và mở http://127.0.0.1:8080).

Dùng giao diện: nhập **tên nhà hàng** (bắt buộc, 1 đến 100 ký tự, có gợi ý từ các tên đã có) và
review rồi bấm "Phân tích". Hai tab "Gần đây" và "Cần kiểm duyệt" hiện tên nhà hàng của từng
review, chia trang 10 review (nút Trước/Sau, "Trang x/y"). Ô "Lọc theo tên nhà hàng" lọc các
review có tên **chứa** chuỗi đã gõ, không phân biệt hoa thường, kể cả chữ có dấu (gõ "bún" khớp
"Quán BÚN Bò"); lọc chạy sau khi ngừng gõ khoảng 0,3 giây hoặc khi nhấn Enter. Đổi tab hay bộ
lọc thì về trang 1; phân tích review mới cũng về trang 1. API tương ứng:
`GET /api/results` và `GET /api/review-queue` nhận `page` (từ 1), `page_size` (mặc định 10, tối
đa 100), `restaurant`, trả `{items, total, page, page_size}`; `POST /api/analyze` nhận
`{restaurant, text}`; `GET /api/restaurants` trả `[{name, count}]`.

`data/db/seed.sql` có 24 review demo của 5 nhà hàng hư cấu, do người viết tay; nhãn do hệ thống
sinh ra. Dựng lại bằng `.venv/Scripts/python.exe scripts/build_seed.py` (ghi đè seed.sql, gọi
LLM thật cho ô dưới ngưỡng, cần `.env`). Seed bản cũ chưa có cột `restaurant` vẫn nạp được, các
review cũ mang tên "Chưa rõ".

DB nằm trong bộ nhớ, nạp từ `data/db/seed.sql` khi khởi động. Nút "Xuất seed.sql" ghi **đè**
file đó bằng toàn bộ DB hiện tại, bỏ các review trùng review Google (cần có
`data/raw/google_review/` để đối chiếu). Bộ lọc chỉ bắt review trùng **nguyên văn** sau khi làm
sạch (chữ thường, gộp khoảng trắng); review Google bị sửa vài chữ hay cắt bớt vẫn lọt qua. Vì
vậy luôn đọc `git diff data/db/seed.sql` trước khi commit để chắc không có review Google.
`seed.sql` chỉ nên chứa review demo do người dùng tự nhập; commit bằng tay, backend không tự
commit.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `python` không được nhận | Dùng `py`, hoặc cài lại Python và tick "Add python.exe to PATH". |
| PowerShell báo *running scripts is disabled* khi activate | Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` một lần, hoặc dùng Command Prompt. |
| `No module named ...` | Chưa activate môi trường ảo, hoặc chưa cài thư viện ở bước 3. |
| `Unable to find JAVA_HOME` | Cài Java (64-bit), đặt biến môi trường `JAVA_HOME` trỏ tới thư mục cài Java, rồi mở lại terminal. |
| Lỗi đường dẫn quá dài khi cài thư viện | Đặt repo ở đường dẫn ngắn (vd `C:\code\`), hoặc bật Long Paths trong Windows. |
| Cảnh báo `symlinks` của huggingface_hub | Bỏ qua được. |

## Ghi chú về nhãn

Bộ `visolex/VLSP2018-ABSA-Restaurant` có 12 cột `Entity#Attribute`, mỗi ô là
0 = không nhắc tới, 1 = tích cực, 2 = tiêu cực, 3 = trung tính.
Đồ án dùng 0 = không có, 1 = tích cực, 2 = trung tính, 3 = tiêu cực, nên lúc
xử lý sang `data/clean/` cần **đổi 2 ↔ 3**; `src/clean_data.py` đã làm việc
này (file trong `data/clean/` dùng quy ước của đồ án).

PhoBERT cần câu đã **tách từ** (vd `phục_vụ`, `đồ_ăn`); `src/clean_data.py`
dùng VnCoreNLP để tách và lưu vào cột `Review_segmented`.
