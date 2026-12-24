"""Gộp 12 cột nhãn khía cạnh VLSP 2018 thành 4 khía cạnh lớn: data/clean -> data/aspects.

LƯU Ý VỀ MÃ NHÃN: file trong data/clean (do src/data_prep/clean_data.py sinh) ĐÃ đổi nhãn sang mã nhóm
(0 = không đề cập, 1 = tích cực, 2 = trung tính, 3 = tiêu cực), ĐÃ làm sạch văn bản, đã bỏ
trùng ở train và đã có cột Review_segmented. Vì vậy script này chỉ đọc từ data/clean và
KHÔNG áp lại phép đổi nhãn 2 <-> 3 (SWAP) của clean_data.py: áp thêm lần nữa sẽ đổi ngược
nhãn tích cực/trung tính/tiêu cực. Không đọc data/raw.

Ánh xạ 12 cột -> 4 khía cạnh, quy tắc gộp nhiều cột vào một khía cạnh và các cột bị bỏ được
khai báo ở ASPECT_MAP, IGNORED_COLUMNS và merge_labels bên dưới. Script cũng sinh
reports/aspect_mapping.md (số liệu do script tính, không gõ tay).

Chạy từ thư mục gốc của repo:
    python src/data_prep/map_aspects.py
Chạy lại nhiều lần cho cùng kết quả (luôn đọc data/clean và ghi đè đầu ra).
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data" / "clean"
ASPECT_DIR = ROOT / "data" / "aspects"
REPORT_PATH = ROOT / "reports" / "aspect_mapping.md"

SPLITS = ["train", "dev", "test"]
TEXT_COLS = ["Review", "Review_segmented"]

# mã nhóm trong data/clean (đã đổi so với nhãn gốc VLSP)
LABEL_NAMES = {0: "không đề cập", 1: "tích cực", 2: "trung tính", 3: "tiêu cực"}

# khía cạnh -> (tên tiếng Việt, các cột VLSP gộp vào); thứ tự này cũng là thứ tự cột đầu ra
ASPECT_MAP = {
    "khong_gian": ("Không gian", ["AMBIENCE#GENERAL"]),
    "gia": ("Giá", ["FOOD#PRICES", "DRINKS#PRICES", "RESTAURANT#PRICES"]),
    "chat_luong_mon": (
        "Chất lượng món",
        [
            "FOOD#QUALITY",
            "FOOD#STYLE&OPTIONS",
            "DRINKS#QUALITY",
            "DRINKS#STYLE&OPTIONS",
        ],
    ),
    "phuc_vu": ("Phục vụ", ["SERVICE#GENERAL"]),
}
ASPECTS = list(ASPECT_MAP)

# cột VLSP không thuộc 4 khía cạnh: bị bỏ, kèm lý do (đưa vào báo cáo)
IGNORED_COLUMNS = {
    "RESTAURANT#GENERAL": "đánh giá chung về nhà hàng, không gắn với khía cạnh cụ thể nào",
    "RESTAURANT#MISCELLANEOUS": "nhóm linh tinh (khác), không có nghĩa rõ ràng",
    "LOCATION#GENERAL": "vị trí nhà hàng, nằm ngoài 4 khía cạnh của đồ án",
}

VLSP_COLS = [c for _, cols in ASPECT_MAP.values() for c in cols] + list(IGNORED_COLUMNS)

# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def merge_labels(vals) -> int:
    """Gộp nhiều mã nhóm (của các cột cùng một khía cạnh) thành một mã nhóm.

    Bỏ các giá trị 0; không còn gì thì 0. Có cả tích cực (1) lẫn tiêu cực (3) thì trung tính (2).
    Còn lại: bỏ trung tính nếu đi kèm một cảm xúc khác (1 hoặc 3) rồi lấy cảm xúc đó; nếu chỉ
    có trung tính thì 2.
    """
    s = {v for v in vals if v != 0}
    if not s:
        return 0
    if {1, 3} <= s:
        return 2
    s.discard(2)
    return s.pop() if s else 2


def is_mixed(vals) -> bool:
    """Ca "vừa khen vừa chê": trong cùng một khía cạnh có cả tích cực (1) lẫn tiêu cực (3)."""
    s = set(vals)
    return 1 in s and 3 in s


def load_split(split: str) -> pd.DataFrame:
    """Đọc file clean và kiểm tra: đủ cột, nhãn chỉ nhận giá trị 0..3."""
    path = CLEAN_DIR / f"vlsp2018_{split}.csv"
    if not path.exists():
        raise SystemExit(
            f"[{split}] không thấy {path}. Hãy chạy src/data_prep/clean_data.py trước."
        )
    # keep_default_na=False: không biến chuỗi như "NA"/"" thành NaN, để ghi lại đúng nguyên văn
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    missing = [c for c in TEXT_COLS + VLSP_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"[{split}] thiếu cột trong {path.name}: {missing}")
    for c in VLSP_COLS:
        if not pd.api.types.is_integer_dtype(df[c]):
            raise SystemExit(
                f"[{split}] cột {c} không phải số nguyên (kiểu {df[c].dtype})"
            )
        bad = sorted(set(df[c].unique().tolist()) - set(LABEL_NAMES))
        if bad:
            raise SystemExit(f"[{split}] cột {c} có nhãn ngoài 0..3: {bad}")
    return df


def map_split(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Gộp 12 cột thành 4 cột; trả về (bảng đầu ra, thống kê ca vừa khen vừa chê)."""
    out = df[TEXT_COLS].copy()
    mixed_any = pd.Series(False, index=df.index)
    mixed_per_aspect = {}
    for key, (_, cols) in ASPECT_MAP.items():
        rows = df[cols].to_numpy().tolist()
        out[key] = [merge_labels(r) for r in rows]
        mixed = pd.Series([is_mixed(r) for r in rows], index=df.index)
        mixed_per_aspect[key] = int(mixed.sum())
        mixed_any |= mixed
    return out, {"per_aspect": mixed_per_aspect, "any": int(mixed_any.sum())}


def label_counts(df: pd.DataFrame) -> dict:
    """Số review theo từng mã nhãn 0..3 cho mỗi khía cạnh."""
    return {
        key: [int((df[key] == lab).sum()) for lab in LABEL_NAMES] for key in ASPECTS
    }


def build_report(sizes: dict, counts: dict, mixed: dict) -> str:
    """Sinh nội dung reports/aspect_mapping.md từ số liệu đã tính."""
    L = []
    L.append("# Ánh xạ 12 cột khía cạnh VLSP 2018 sang 4 khía cạnh\n")
    L.append(
        "Báo cáo này do `src/data_prep/map_aspects.py` sinh ra từ `data/clean/`; kết quả nằm ở "
        "`data/aspects/`.\n"
    )

    L.append("## 1. Bảng ánh xạ\n")
    L.append("| Khía cạnh | Cột đầu ra | Cột VLSP gộp vào |")
    L.append("| --- | --- | --- |")
    for key, (name, cols) in ASPECT_MAP.items():
        L.append(f"| {name} | `{key}` | " + ", ".join(f"`{c}`" for c in cols) + " |")
    L.append("")
    L.append("Các cột VLSP bị bỏ (không thuộc khía cạnh nào trong 4 khía cạnh):\n")
    L.append("| Cột VLSP | Lý do bỏ |")
    L.append("| --- | --- |")
    for col, why in IGNORED_COLUMNS.items():
        L.append(f"| `{col}` | {why} |")
    L.append("")

    L.append("## 2. Quy ước mã nhãn\n")
    L.append("Dùng mã nhóm, giống `data/clean/` (không đổi nhãn thêm lần nào):\n")
    L.append("| Mã | Ý nghĩa |")
    L.append("| --- | --- |")
    for lab, name in LABEL_NAMES.items():
        L.append(f"| {lab} | {name} |")
    L.append("")

    L.append("## 3. Quy tắc gộp nhiều cột vào một khía cạnh\n")
    L.append("Áp dụng trên mã nhóm của các cột cùng một khía cạnh:\n")
    L.append(
        "1. Bỏ các cột bằng 0 (không đề cập). Nếu không còn cột nào thì kết quả là 0."
    )
    L.append(
        "2. Nếu còn cả tích cực (1) lẫn tiêu cực (3) thì kết quả là trung tính (2)."
    )
    L.append(
        "3. Nếu chỉ có trung tính (2) kèm một cảm xúc khác (1 hoặc 3) thì lấy cảm xúc đó."
    )
    L.append(
        "4. Các trường hợp còn lại giữ nguyên: cùng một cảm xúc thì giữ cảm xúc đó, chỉ có "
        "trung tính thì là 2."
    )
    L.append("")

    L.append("## 4. Số lượng nhãn theo khía cạnh và split\n")
    L.append("Số dòng: " + ", ".join(f"{s} = {sizes[s]}" for s in SPLITS) + ".\n")
    for split in SPLITS:
        L.append(f"### {split} ({sizes[split]} review)\n")
        L.append(
            "| Khía cạnh | 0 (không đề cập) | 1 (tích cực) | 2 (trung tính) | 3 (tiêu cực) |"
        )
        L.append("| --- | ---: | ---: | ---: | ---: |")
        for key, (name, _) in ASPECT_MAP.items():
            c = counts[split][key]
            L.append(f"| {name} (`{key}`) | {c[0]} | {c[1]} | {c[2]} | {c[3]} |")
        L.append("")

    L.append('## 5. Ca "vừa khen vừa chê"\n')
    L.append(
        "Đếm số review mà trong cùng một khía cạnh có cả cột tích cực (1) lẫn cột tiêu cực "
        "(3) trước khi gộp. Các ca này bị gán trung tính (2) theo quy tắc gộp.\n"
    )
    L.append("| Khía cạnh | " + " | ".join(SPLITS) + " |")
    L.append("| --- | " + " | ".join("---:" for _ in SPLITS) + " |")
    for key, (name, _) in ASPECT_MAP.items():
        L.append(
            f"| {name} (`{key}`) | "
            + " | ".join(str(mixed[s]["per_aspect"][key]) for s in SPLITS)
            + " |"
        )
    L.append(
        "| Review có ít nhất một ca | "
        + " | ".join(str(mixed[s]["any"]) for s in SPLITS)
        + " |"
    )
    L.append("")
    return "\n".join(L)


def main() -> None:
    ASPECT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[1/3] Đọc data/clean, kiểm tra cột và nhãn ...")
    clean = {s: load_split(s) for s in SPLITS}

    print("[2/3] Gộp 12 cột thành 4 khía cạnh ...")
    sizes, counts, mixed, outs = {}, {}, {}, {}
    for split in SPLITS:
        outs[split], mixed[split] = map_split(clean[split])
        sizes[split] = len(outs[split])
        counts[split] = label_counts(outs[split])
        if sizes[split] != len(clean[split]):
            raise SystemExit(f"[{split}] số dòng đầu ra khác data/clean")

    print("[3/3] Lưu data/aspects/ và reports/aspect_mapping.md ...")
    for split in SPLITS:
        path = ASPECT_DIR / f"vlsp2018_{split}.csv"
        outs[split].to_csv(path, index=False, encoding="utf-8-sig")
        print(f"   - {path.relative_to(ROOT)}")
    report = build_report(sizes, counts, mixed)
    # newline="\n": báo cáo giống hệt nhau giữa các lần chạy và giữa các hệ điều hành
    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"   - {REPORT_PATH.relative_to(ROOT)}")

    print("\nTóm tắt:")
    for split in SPLITS:
        print(f"\n[{split}] {sizes[split]} review. Số nhãn (0=none 1=pos 2=neu 3=neg):")
        for key in ASPECTS:
            c = counts[split][key]
            print(
                f"   {key:<15} 0:{c[0]:>5} 1:{c[1]:>5} 2:{c[2]:>5} 3:{c[3]:>5}"
                f"   vừa khen vừa chê: {mixed[split]['per_aspect'][key]}"
            )
        print(f"   Review có ít nhất một ca vừa khen vừa chê: {mixed[split]['any']}")
    print("\nXong! Kết quả nằm trong data/aspects/ và reports/aspect_mapping.md")


if __name__ == "__main__":
    main()
