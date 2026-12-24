"""Chia tập review Google đã gán nhãn theo nhà hàng (train/val/test = 70/15/15).

Đầu vào (trong data/raw/ nên không đưa lên git):
    data/raw/google_labeled/round1_final.csv   298 review gán thử, nhãn đã chốt
    data/raw/google_labeled/round2.csv         các review còn lại
    data/raw/google_to_label.csv               bảng gốc từ src/data_prep/clean_google.py, chỉ dùng để đối chiếu
Hai file nhãn cùng tiêu đề: Mã review, Mã quán, Nội dung review, Không gian, Giá, Chất lượng món,
Phục vụ. Nhãn là chữ: Không đề cập, Tích cực, Trung tính, Tiêu cực.

Các bước: ghép hai file, kiểm tra (đủ cột, mã review không trùng, tập mã review khớp đúng
google_to_label.csv, mã quán và nội dung khớp bản gốc, nhãn hợp lệ), đổi nhãn sang mã số theo quy
ước của dự án (0 không đề cập, 1 tích cực, 2 trung tính, 3 tiêu cực), làm sạch văn bản và tách từ
VnCoreNLP bằng clean_text, segmenter, word_segment của src/data_prep/clean_data.py (cùng cách xử lý với
VLSP 2018), rồi chia theo nhà hàng bằng GroupShuffleSplit: review của một quán chỉ nằm ở một tập,
để test không lẫn tên món hay cách viết của quán đã thấy lúc train. Bước 1 tách test với test_size
0,15, bước 2 tách val từ phần còn lại với test_size 0,15/0,85. Tỉ lệ tính theo số quán và sklearn
làm tròn lên số quán của tập test/val, nên 30 quán thành 20/5/5 (train/val/test), khoảng 67/17/16
theo số review chứ không đúng 70/15/15.

Đầu ra (không ghi vào data/aspects/ hay nơi git theo dõi, vì review Google không được đưa lên repo):
    data/raw/google_split/google_{train,val,test}.csv   utf-8-sig, cột review_id, restaurant_id,
                                                        Review, Review_segmented, khong_gian, gia,
                                                        chat_luong_mon, phuc_vu
    data/raw/google_split/label_counts.csv              cột split, aspect, label, count (để vẽ EDA)

Cần Java và models/vncorenlp (python src/data_prep/download_model.py).

Chạy từ thư mục gốc của repo:
    python src/data_prep/split_google.py
Chạy lại nhiều lần cho cùng kết quả (random_state cố định, luôn đọc data/raw và ghi đè đầu ra).
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep.clean_data import clean_text, segmenter, word_segment  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LABELED_DIR = ROOT / "data" / "raw" / "google_labeled"
LABELED_FILES = [LABELED_DIR / "round1_final.csv", LABELED_DIR / "round2.csv"]
SOURCE_PATH = ROOT / "data" / "raw" / "google_to_label.csv"
OUT_DIR = ROOT / "data" / "raw" / "google_split"

# tiêu đề trong file nhãn (tiếng Việt) -> tên cột của dự án
ID_COL, REST_COL, TEXT_COL = "Mã review", "Mã quán", "Nội dung review"
ASPECT_COLS = {
    "Không gian": "khong_gian",
    "Giá": "gia",
    "Chất lượng món": "chat_luong_mon",
    "Phục vụ": "phuc_vu",
}
ASPECTS = list(ASPECT_COLS.values())
REQUIRED_COLS = [ID_COL, REST_COL, TEXT_COL] + list(ASPECT_COLS)

# quy ước dự án: 0 không đề cập, 1 tích cực, 2 trung tính, 3 tiêu cực
LABEL_MAP = {"Không đề cập": 0, "Tích cực": 1, "Trung tính": 2, "Tiêu cực": 3}

OUT_COLS = ["review_id", "restaurant_id", "Review", "Review_segmented"] + ASPECTS
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Windows: tránh lỗi in tiếng Việt ra terminal
for _stream in (sys.stdout, sys.stderr):  # stderr: thông báo lỗi của SystemExit
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


def read_csv(path: Path) -> pd.DataFrame:
    # dtype=str, keep_default_na=False: giữ nguyên văn, không biến "NA" hay "" thành NaN
    if not path.exists():
        raise SystemExit(f"Không thấy file {path.relative_to(ROOT)}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_labeled() -> pd.DataFrame:
    """Đọc và ghép hai file nhãn, kiểm tra tiêu đề và mã review trùng."""
    parts = []
    for path in LABELED_FILES:
        df = read_csv(path)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise SystemExit(f"[{path.name}] thiếu cột: {missing}")
        parts.append(df[REQUIRED_COLS])
        print(f"   - {path.relative_to(ROOT)}: {len(df)} dòng")
    data = pd.concat(parts, ignore_index=True)

    dup = data[ID_COL].duplicated(keep=False)
    if dup.any():
        raise SystemExit(
            f"Mã review bị trùng ở {int(dup.sum())} dòng: "
            f"{sorted(data.loc[dup, ID_COL].unique().tolist())[:5]}"
        )
    return data


def check_against_source(data: pd.DataFrame) -> None:
    """Đối chiếu với google_to_label.csv: cùng tập mã review, cùng mã quán và nội dung."""
    src = read_csv(SOURCE_PATH)
    missing = [
        c for c in ("review_id", "restaurant_id", "text_raw") if c not in src.columns
    ]
    if missing:
        raise SystemExit(f"[{SOURCE_PATH.name}] thiếu cột: {missing}")

    ids, src_ids = set(data[ID_COL]), set(src["review_id"])
    if ids != src_ids:
        only_labeled = sorted(ids - src_ids)
        only_source = sorted(src_ids - ids)
        raise SystemExit(
            f"Tập mã review không khớp {SOURCE_PATH.name}: "
            f"{len(only_labeled)} mã chỉ có trong file nhãn {only_labeled[:5]}, "
            f"{len(only_source)} mã chỉ có trong file gốc {only_source[:5]}"
        )

    src = src.set_index("review_id").loc[data[ID_COL]]
    bad_rest = data[REST_COL].to_numpy() != src["restaurant_id"].to_numpy()
    if bad_rest.any():
        raise SystemExit(
            f"Mã quán khác file gốc ở {int(bad_rest.sum())} dòng, vd mã review "
            f"{data.loc[bad_rest, ID_COL].tolist()[:5]}"
        )
    bad_text = (
        data[TEXT_COL].str.strip().to_numpy() != src["text_raw"].str.strip().to_numpy()
    )
    if bad_text.any():
        raise SystemExit(
            f"Nội dung khác file gốc ở {int(bad_text.sum())} dòng, vd mã review "
            f"{data.loc[bad_text, ID_COL].tolist()[:5]}"
        )


def encode_labels(data: pd.DataFrame) -> pd.DataFrame:
    """Đổi nhãn chữ sang mã số, dừng nếu có giá trị ngoài 4 nhãn."""
    out = pd.DataFrame(
        {
            "review_id": data[ID_COL],
            "restaurant_id": data[REST_COL],
            "text_raw": data[TEXT_COL],
        }
    )
    for col, name in ASPECT_COLS.items():
        bad = ~data[col].isin(LABEL_MAP)
        if bad.any():
            raise SystemExit(
                f"Cột '{col}' có nhãn ngoài {list(LABEL_MAP)}: "
                f"{sorted(data.loc[bad, col].unique().tolist())}"
            )
        out[name] = data[col].map(LABEL_MAP).astype(int)
    return out


def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Review = clean_text, Review_segmented = tách từ VnCoreNLP. Dừng nếu có review rỗng."""
    df = df.copy()
    df["Review"] = df["text_raw"].map(clean_text)
    empty = df["Review"] == ""
    if empty.any():
        raise SystemExit(
            f"{int(empty.sum())} review rỗng sau khi làm sạch, vd mã review "
            f"{df.loc[empty, 'review_id'].tolist()[:5]}"
        )
    seg = segmenter()  # gọi os.chdir: sau dòng này chỉ dùng đường dẫn tuyệt đối (ROOT)
    df["Review_segmented"] = [word_segment(seg, t) for t in df["Review"]]
    return df


def split_by_restaurant(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bước 1 tách test, bước 2 tách val từ phần còn lại; không quán nào ở hai tập."""
    groups = df["restaurant_id"]
    outer = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=SEED)
    rest_idx, test_idx = next(outer.split(df, groups=groups))
    rest = df.iloc[rest_idx]

    inner = GroupShuffleSplit(
        n_splits=1, test_size=VAL_RATIO / (1 - TEST_RATIO), random_state=SEED
    )
    train_idx, val_idx = next(inner.split(rest, groups=rest["restaurant_id"]))
    parts = {
        "train": rest.iloc[train_idx],
        "val": rest.iloc[val_idx],
        "test": df.iloc[test_idx],
    }

    sets = {k: set(v["restaurant_id"]) for k, v in parts.items()}
    assert not (sets["train"] & sets["val"]), "quán nằm ở cả train và val"
    assert not (sets["train"] & sets["test"]), "quán nằm ở cả train và test"
    assert not (sets["val"] & sets["test"]), "quán nằm ở cả val và test"
    assert sum(len(v) for v in parts.values()) == len(df), (
        "tổng số dòng sau chia bị lệch"
    )
    return {k: v.reset_index(drop=True) for k, v in parts.items()}


def count_labels(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bảng dài split, aspect, label, count."""
    rows = []
    for split, df in parts.items():
        for a in ASPECTS:
            vc = df[a].value_counts()
            for label in range(4):
                rows.append((split, a, label, int(vc.get(label, 0))))
    return pd.DataFrame(rows, columns=["split", "aspect", "label", "count"])


def print_summary(parts: dict[str, pd.DataFrame], counts: pd.DataFrame) -> None:
    print("\nSố review và số quán mỗi tập:")
    for split, df in parts.items():
        print(
            f"   {split:5s} {len(df):5d} review, {df['restaurant_id'].nunique():3d} quán"
        )
    print("\nDanh sách restaurant_id:")
    for split, df in parts.items():
        print(f"   {split}: {sorted(df['restaurant_id'].unique().tolist())}")

    print("\nPhân bố nhãn (0 không đề cập, 1 tích cực, 2 trung tính, 3 tiêu cực):")
    for split, df in parts.items():
        print(f"\n   [{split}] {len(df)} review")
        print(
            f"   {'khía cạnh':16s}" + "".join(f"{f'nhãn {k}':>16s}" for k in range(4))
        )
        for a in ASPECTS:
            sub = counts[(counts["split"] == split) & (counts["aspect"] == a)]
            cells = "".join(
                f"{f'{c} ({100 * c / len(df):.1f}%)':>16s}" for c in sub["count"]
            )
            print(f"   {a:16s}{cells}")


def main() -> None:
    print("[1/4] Đọc file nhãn và kiểm tra ...")
    data = load_labeled()
    check_against_source(data)
    df = encode_labels(data)
    print(
        f"   - {len(df)} review, {df['restaurant_id'].nunique()} quán, đã khớp file gốc"
    )

    print("[2/4] Làm sạch và tách từ VnCoreNLP ...")
    df = add_text_columns(df)

    print("[3/4] Chia theo nhà hàng ...")
    parts = split_by_restaurant(df)

    print("[4/4] Lưu ...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, part in parts.items():
        path = OUT_DIR / f"google_{split}.csv"
        part[OUT_COLS].to_csv(path, index=False, encoding="utf-8-sig")
        print(f"   - {path.relative_to(ROOT)}")
    counts = count_labels(parts)
    counts_path = OUT_DIR / "label_counts.csv"
    counts.to_csv(counts_path, index=False, encoding="utf-8-sig")
    print(f"   - {counts_path.relative_to(ROOT)}")

    print_summary(parts, counts)
    print("\nXong! Các file nằm trong data/raw/google_split/ (không đưa lên git).")


if __name__ == "__main__":
    main()
