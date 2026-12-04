"""Tạo bảng gán nhãn từ review Google Maps: data/raw/google_review -> data/raw/google_to_label.csv.

Mỗi file CSV trong data/raw/google_review/ là một nhà hàng. Các bước: đọc và gắn restaurant_id
theo tên file, tạo review_id ẩn danh (bỏ author và id gốc), bỏ review rỗng, bỏ review gần như
không có dấu tiếng Việt, bỏ trùng lặp. Việc lọc rỗng và trùng dùng clean_text và dup_key của
src/clean_data.py; văn bản đưa ra file vẫn là nguyên văn (text_raw). Không tách từ VnCoreNLP.

Đầu ra (không đưa lên git vì là review Google):
    data/raw/google_to_label.csv     bảng để gán nhãn thủ công: review_id, restaurant_id (để
                                     biết review của quán nào), gan_thu, text_raw và bốn cột
                                     nhãn để trống. Không có số sao. 20% dòng đầu (sau khi xáo)
                                     có gan_thu=1 để các người gán nhãn thử trước. Đặt trong
                                     data/raw/ (không phải data/raw/google_review/, nơi script
                                     đọc mọi CSV)

Nhãn thật nằm ở Google Sheet, không nằm trong file này. Nếu file google_to_label.csv đã có ô
nhãn được điền thì script dừng thay vì ghi đè.

Chạy từ thư mục gốc của repo:
    python src/clean_google.py
Chạy lại nhiều lần cho cùng kết quả (luôn đọc data/raw và ghi đè đầu ra).
"""

import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_data import clean_text, dup_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "google_review"
LABEL_PATH = ROOT / "data" / "raw" / "google_to_label.csv"

RAW_COLS = ["id", "text"]
# bốn khía cạnh, cùng tên cột với data/aspects (xem src/map_aspects.py)
ASPECTS = ["khong_gian", "gia", "chat_luong_mon", "phuc_vu"]
LABEL_COLS = ["review_id", "restaurant_id", "gan_thu", "text_raw"] + ASPECTS

FILE_NAME = re.compile(r"^reviews_restaurant_(\d{8}_\d{4})\.csv$")

# review có tỉ lệ chữ cái mang dấu (tính cả đ) dưới ngưỡng này bị coi là không viết tiếng Việt
MIN_DIACRITIC_RATIO = 0.05
# tỉ lệ dòng đầu (sau khi xáo) được đánh dấu gan_thu=1
TRIAL_RATIO = 0.2
SEED = 42

# Windows: tránh lỗi in tiếng Việt ra terminal
for _stream in (sys.stdout, sys.stderr):  # stderr: thông báo lỗi của SystemExit
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def restaurant_id_from_name(path: Path) -> str:
    """'reviews_restaurant_20261130_2136.csv' -> 'R20261130_2136'. Sai mẫu thì dừng."""
    m = FILE_NAME.match(path.name)
    if not m:
        raise SystemExit(
            f"Tên file không đúng mẫu reviews_restaurant_YYYYMMDD_HHMM.csv: {path.name}"
        )
    return "R" + m.group(1)


def make_review_id(raw_id: str) -> str:
    return "g" + hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:10]


def load_files() -> pd.DataFrame:
    """Đọc mọi file theo thứ tự tên, gắn restaurant_id, tạo review_id."""
    paths = sorted(RAW_DIR.glob("*.csv"), key=lambda p: p.name)
    if not paths:
        raise SystemExit(f"Không thấy file CSV nào trong {RAW_DIR}")
    # kiểm tra tên file hết một lượt trước khi đọc
    rest_ids = [restaurant_id_from_name(p) for p in paths]

    parts = []
    for path, rid in zip(paths, rest_ids):
        # dtype=str, keep_default_na=False: giữ nguyên văn, không biến "NA" hay "" thành NaN
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        missing = [c for c in RAW_COLS if c not in df.columns]
        if missing:
            raise SystemExit(f"[{path.name}] thiếu cột: {missing}")
        out = pd.DataFrame(
            {
                "review_id": df["id"].map(make_review_id),
                "restaurant_id": rid,
                "text_raw": df["text"],
            }
        )
        parts.append(out)
    data = pd.concat(parts, ignore_index=True)

    dup = data["review_id"].duplicated(keep=False)
    if dup.any():
        raise SystemExit(
            f"review_id bị trùng ở {int(dup.sum())} dòng (id gốc trùng hoặc va chạm hash): "
            f"{sorted(data.loc[dup, 'review_id'].unique().tolist())[:5]}"
        )
    return data


def diacritic_ratio(text: str) -> float:
    """Số chữ cái mang dấu (tính cả đ) chia tổng số chữ cái, tính trên văn bản NFC.

    Dùng văn bản gốc chứ không dùng clean_text, vì ở đó emoji đã thành chữ tiếng Anh
    (vd 👍 -> "thumbs up") nên tỉ lệ sẽ bị kéo xuống. Không có chữ cái nào thì trả 0.
    """
    letters = [c for c in unicodedata.normalize("NFC", text) if c.isalpha()]
    if not letters:
        return 0.0
    marked = sum(
        1
        for c in letters
        if c in "đĐ"
        or any(unicodedata.combining(m) for m in unicodedata.normalize("NFD", c))
    )
    return marked / len(letters)


def drop_empty(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ review rỗng sau khi làm sạch bằng clean_text (chỉ để lọc, không đổi text_raw)."""
    out = df[df["text_raw"].map(clean_text) != ""].reset_index(drop=True)
    print(f"   - bỏ review rỗng: {len(df)} -> {len(out)}")
    return out


def drop_no_diacritics(df: pd.DataFrame) -> pd.DataFrame:
    ratio = df["text_raw"].map(diacritic_ratio)
    out = df[ratio >= MIN_DIACRITIC_RATIO].reset_index(drop=True)
    print(
        f"   - bỏ review gần như không có dấu tiếng Việt (tỉ lệ < {MIN_DIACRITIC_RATIO}): "
        f"{len(df)} -> {len(out)}"
    )
    return out


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ trùng theo dup_key của văn bản đã qua clean_text, giữ dòng đầu."""
    dup = df["text_raw"].map(lambda t: dup_key(clean_text(t))).duplicated(keep="first")
    out = df[~dup].reset_index(drop=True)
    print(f"   - bỏ review trùng lặp (giữ dòng đầu): {len(df)} -> {len(out)}")
    return out


def check_label_file() -> None:
    """Dừng nếu google_to_label.csv đã có ô nhãn được điền, để không ghi đè công sức gán nhãn."""
    if not LABEL_PATH.exists():
        return
    old = pd.read_csv(
        LABEL_PATH, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    # file đã có mà tiêu đề khác (vd tải từ Google Sheet về, đã đổi tên cột) thì không biết
    # nhãn nằm ở đâu, nên dừng chứ không coi như chưa có nhãn
    missing = [c for c in ASPECTS if c not in old.columns]
    if missing:
        raise SystemExit(
            f"{LABEL_PATH.relative_to(ROOT)} đã tồn tại nhưng thiếu cột {missing} "
            "(tiêu đề bị đổi?). Dừng để không ghi đè nhãn có thể đã gán; hãy chuyển file "
            "sang chỗ khác nếu thật sự muốn tạo lại."
        )
    filled = int((old[ASPECTS].apply(lambda s: s.str.strip()) != "").to_numpy().sum())
    if filled:
        raise SystemExit(
            f"{LABEL_PATH.relative_to(ROOT)} đã có {filled} ô nhãn được điền. Dừng để không "
            "ghi đè; hãy chuyển file sang chỗ khác nếu thật sự muốn tạo lại."
        )


def build_label_table(df: pd.DataFrame) -> pd.DataFrame:
    """Xáo cố định, 20% dòng đầu gan_thu=1. Có id quán nhưng không có số sao hay ngày."""
    out = df[["review_id", "restaurant_id", "text_raw"]].sample(
        frac=1, random_state=SEED
    )
    out = out.reset_index(drop=True)
    n_trial = round(len(out) * TRIAL_RATIO)
    out.insert(2, "gan_thu", [1 if i < n_trial else 0 for i in range(len(out))])
    for a in ASPECTS:
        out[a] = ""
    return out[LABEL_COLS]


def main() -> None:
    check_label_file()

    print("[1/3] Đọc raw, tạo restaurant_id và review_id ...")
    data = load_files()
    n_raw = len(data)
    print(f"   - {data['restaurant_id'].nunique()} quán, {n_raw} review")

    print("[2/3] Lọc review ...")
    data = drop_empty(data)
    n_nonempty = len(data)
    data = drop_no_diacritics(data)
    n_diacritic = len(data)
    data = drop_duplicates(data)
    n_final = len(data)

    print("[3/3] Tạo và lưu bảng gán nhãn ...")
    label = build_label_table(data)
    label.to_csv(LABEL_PATH, index=False, encoding="utf-8-sig")
    print(f"   - {LABEL_PATH.relative_to(ROOT)}")

    per_rest = data["restaurant_id"].value_counts()
    print("\nTóm tắt (số dòng):")
    print(f"   đọc raw:               {n_raw}")
    print(f"   sau bỏ rỗng:           {n_nonempty}")
    print(f"   sau lọc dấu tiếng Việt: {n_diacritic}")
    print(f"   sau bỏ trùng:          {n_final}")
    print(f"   {len(per_rest)} quán, mỗi quán {per_rest.min()}-{per_rest.max()} review")
    print(f"   gan_thu=1: {int(label['gan_thu'].sum())} dòng")
    print(
        "\nXong! Bảng gán nhãn nằm ở data/raw/google_to_label.csv (không đưa lên git)."
    )


if __name__ == "__main__":
    main()
