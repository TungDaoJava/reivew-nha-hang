# ABSA đánh giá nhà hàng tiếng Việt (Nhóm 7)

Phân tích cảm xúc theo khía cạnh (ABSA) với PhoBERT, dữ liệu VLSP 2018 Restaurant.

## Cấu trúc thư mục

```
app/         web demo
data/        raw/ (dữ liệu gốc), clean/ (đã xử lý), labeled/ (tự gán nhãn)
models/      PhoBERT, VnCoreNLP và checkpoint
notebooks/   notebook khám phá dữ liệu
reports/     hình, bảng kết quả
src/         script Python
```

`data/raw/` và `models/` không đưa lên git. `models/` và dữ liệu VLSP trong `data/raw/` mỗi
máy tự tải bằng script ở bước 4. Riêng `data/raw/google_review/` (review Google Maps, repo
public nên không đưa lên) không có script tải: phải chép riêng từ người giữ dữ liệu vào thư
mục này trước khi chạy bước 6.

## Cài đặt trên Windows

Cần **Python 3.10 hoặc 3.11 (64-bit)**, **Java 8 trở lên (64-bit)** và **Git**.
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

Dữ liệu vào `data/raw/`, PhoBERT vào `models/phobert-base/`, bộ tách từ
VnCoreNLP vào `models/vncorenlp/`. Nếu tải lỗi giữa chừng, chạy lại lệnh là
tải tiếp.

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

Đọc `notebooks/TUNING.md`, ghi `notebooks/TUNING.html` (một file độc lập, mở thẳng bằng trình duyệt).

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
