"""Làm sạch dữ liệu VLSP 2018 ABSA: data/raw -> data/clean.

Các bước: đổi nhãn (2 <-> 3), làm sạch văn bản, bỏ trùng lặp ở train,
tách từ bằng VnCoreNLP cho PhoBERT.

Chạy từ thư mục gốc của repo (sau khi đã chạy download_data.py và download_model.py):
    python src/clean_data.py
"""
import html
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
VNCORENLP_DIR = ROOT / "models" / "vncorenlp"

SPLITS = ["train", "dev", "test"]
# nhãn gốc: 0 = không có, 1 = tích cực, 2 = tiêu cực, 3 = trung tính
# nhãn đồ án: 0 = không có, 1 = tích cực, 2 = trung tính, 3 = tiêu cực
LABEL_MAP = {0: 0, 1: 1, 2: 3, 3: 2}

# chỉ xoá thẻ HTML thật (tên thẻ quen thuộc), để không ăn mất emoticon như "<3" hay ":>"
HTML_TAG = re.compile(
    r"</?(?:br|p|div|span|a|b|i|u|em|strong|font|img|ul|ol|li|table|tr|td|h[1-6])\b[^<>]*>",
    re.IGNORECASE,
)
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# emoji nằm ngoài BMP (> U+FFFF); pyjnius cắt còn 16 bit nên đi qua Java sẽ thành ký tự rác
NON_BMP = re.compile("[\U00010000-\U0010ffff]")
EMOJI_TOKEN = re.compile(r"zzemoji(\d+)zz")


# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = html.unescape(text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    # ký tự điều khiển (Cc) -> khoảng trắng; ký tự định dạng/zero-width (Cf) -> bỏ
    text = "".join(
        " " if unicodedata.category(c) == "Cc"
        else "" if unicodedata.category(c) == "Cf"
        else c
        for c in text
    )
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def dup_key(text: str) -> str:
    # khoá so sánh trùng lặp: chữ thường, gộp khoảng trắng
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_split(split: str, aspects: list[str] | None):
    """Đọc file raw, đổi nhãn, làm sạch văn bản. Luôn đọc từ raw nên chạy lại không đổi nhãn 2 lần."""
    df = pd.read_csv(RAW_DIR / f"vlsp2018_{split}.csv", encoding="utf-8-sig")
    if aspects is None:
        aspects = [c for c in df.columns if c not in ("Review", "dataset")]
    bad = ~df[aspects].isin(LABEL_MAP.keys())
    if bad.any().any():
        col = bad.any().idxmax()
        raise SystemExit(f"[{split}] cột {col} có nhãn ngoài 0..3: "
                         f"{sorted(df.loc[bad[col], col].unique().tolist())}")
    out = df[["Review"]].copy()
    out["Review"] = out["Review"].fillna("").map(clean_text)
    for c in aspects:
        out[c] = df[c].astype(int).map(LABEL_MAP)
    return out, aspects


def label_counts(df: pd.DataFrame, aspects: list[str]) -> pd.DataFrame:
    return df[aspects].apply(pd.Series.value_counts).reindex(range(4)).fillna(0).astype(int)


def segmenter():
    need = [VNCORENLP_DIR / "VnCoreNLP-1.2.jar",
            VNCORENLP_DIR / "models" / "wordsegmenter" / "vi-vocab",
            VNCORENLP_DIR / "models" / "wordsegmenter" / "wordsegmenter.rdr"]
    if not all(p.exists() for p in need):
        raise SystemExit("Chưa có VnCoreNLP trong models/vncorenlp/. "
                         "Hãy chạy: python src/download_model.py")
    import py_vncorenlp  # JVM chỉ tạo được 1 lần/process; hàm này chỉ gọi 1 lần
    # lưu ý: constructor gọi os.chdir(save_dir) nên mọi đường dẫn khác phải là tuyệt đối
    return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORENLP_DIR))


def word_segment(seg, text: str, emojis: list[str]) -> str:
    """Tách từ một review. Emoji ngoài BMP được thay bằng token tạm trước khi qua Java rồi trả lại."""
    def hide(m):
        if m.group() not in emojis:
            emojis.append(m.group())
        return f" zzemoji{emojis.index(m.group())}zz "
    out = " ".join(seg.word_segment(NON_BMP.sub(hide, text)))
    out = EMOJI_TOKEN.sub(lambda m: emojis[int(m.group(1))], out)
    return re.sub(r"\s+", " ", out).strip()


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Đọc raw, đổi nhãn 2<->3, làm sạch văn bản ...")
    data, aspects = {}, None
    for split in SPLITS:
        data[split], aspects = load_split(split, aspects)
    before = {s: len(d) for s, d in data.items()}

    print("[2/4] Bỏ review rỗng và trùng lặp ...")
    for split in SPLITS:
        d = data[split]
        empty = d["Review"] == ""
        data[split] = d[~empty].reset_index(drop=True)
        print(f"   - {split}: bỏ {int(empty.sum())} review rỗng")

    keys = {s: data[s]["Review"].map(dup_key) for s in SPLITS}
    train = data["train"]
    # trùng nhau trong train: giữ dòng đầu; kiểm tra nhãn có mâu thuẫn không
    dup_mask = keys["train"].duplicated(keep="first")
    conflict = 0
    for _, grp in train.groupby(keys["train"]):
        if len(grp) > 1 and len(grp[aspects].drop_duplicates()) > 1:
            conflict += 1
    # trùng với dev/test: bỏ khỏi train để đánh giá không bị rò rỉ
    other = set(keys["dev"]) | set(keys["test"])
    leak_mask = keys["train"].isin(other) & ~dup_mask
    # nhãn có mâu thuẫn giữa train và dev/test không
    lab = {s: {k: tuple(r) for k, r in zip(keys[s], data[s][aspects].itertuples(index=False))}
           for s in SPLITS}
    leak_conflict = sum(1 for k in keys["train"][leak_mask]
                        if any(k in lab[s] and lab[s][k] != lab["train"][k] for s in ("dev", "test")))
    print(f"   - train: {int(dup_mask.sum())} review trùng trong train (nhóm mâu thuẫn nhãn: {conflict})")
    print(f"   - train: {int(leak_mask.sum())} review trùng với dev/test (mâu thuẫn nhãn: {leak_conflict})")
    data["train"] = train[~(dup_mask | leak_mask)].reset_index(drop=True)
    n_dt = len(set(keys["dev"]) & set(keys["test"]))
    print(f"   - dev và test trùng nhau {n_dt} review (giữ nguyên, không bỏ)")

    print("[3/4] Tách từ bằng VnCoreNLP ...")
    seg, emojis = segmenter(), []
    for split in SPLITS:
        data[split].insert(1, "Review_segmented",
                           [word_segment(seg, t, emojis) for t in data[split]["Review"]])
        print(f"   - {split}: xong {len(data[split])} review")

    print("[4/4] Lưu vào data/clean/ ...")
    for split in SPLITS:
        out = CLEAN_DIR / f"vlsp2018_{split}.csv"
        data[split].to_csv(out, index=False, encoding="utf-8-sig")
        print(f"   - {out.relative_to(ROOT)}")

    print("\nTóm tắt (số dòng trước -> sau):")
    for split in SPLITS:
        print(f"   {split}: {before[split]} -> {len(data[split])}")
    pd.set_option("display.width", 200)
    for split in SPLITS:
        print(f"\nSố nhãn theo khía cạnh, {split} (0=none 1=pos 2=neu 3=neg):")
        print(label_counts(data[split], aspects).T.to_string())
    print("\nXong! Dữ liệu sạch nằm trong data/clean/")


if __name__ == "__main__":
    main()
