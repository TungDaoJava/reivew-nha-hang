"""Làm sạch dữ liệu VLSP 2018 ABSA: data/raw -> data/clean.

Các bước: đổi nhãn (2 <-> 3), làm sạch văn bản (gồm đổi emoji thành chữ bằng thư viện
emoji, vd 👍 -> "thumbs up"), bỏ trùng lặp ở train, tách từ bằng VnCoreNLP cho PhoBERT.

Chạy từ thư mục gốc của repo (sau khi đã chạy download_data.py và download_model.py):
    python src/data_prep/clean_data.py
"""

import html
import re
import sys
import unicodedata
from pathlib import Path

import emoji
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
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
# bộ chỉnh màu da U+1F3FB..U+1F3FF
SKIN_TONES = re.compile("[\U0001f3fb-\U0001f3ff]")
# ký hiệu thư viện emoji không có
EXTRA_SYMBOLS = {
    "\N{WHITE HEART SUIT}": "heart",
    "\N{REVERSED THUMBS UP SIGN}": "thumbs up",
}
# thống nhất tên trái tim: ❤ ♥ ♡ đều thành "heart"
HEART_NAMES = {"red heart": "heart", "heart suit": "heart"}
# ký hiệu giữ nguyên vì mang nghĩa (độ); ký hiệu So/Sk ngoài ASCII khác được đổi/bỏ trong fix_char
KEEP_SYMBOLS = "\N{DEGREE SIGN}"
# khối Mathematical Alphanumeric Symbols (vd 𝐍𝐠𝐨𝐧): NFKC đưa về chữ/số ASCII thường (giữ nguyên hoa/thường)
MATH_ALNUM_START, MATH_ALNUM_END = 0x1D400, 0x1D7FF
# bộ chọn dạng hiển thị (VS15, VS16), sót lại khi không đi kèm emoji
VARIATION_SELECTORS = "\N{VARIATION SELECTOR-15}\N{VARIATION SELECTOR-16}"


# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def emoji_to_words(text: str) -> str:
    """Đổi emoji Unicode thành chữ tiếng Anh, vd 👍 -> " thumbs up ".

    Dùng tên của thư viện emoji (cùng nguồn với emoji.demojize) nhưng bỏ dấu ":" và đổi
    "_", "-" thành khoảng trắng, để tokenizer thấy các từ thường thay vì ":thumbs_up:"
    (VnCoreNLP dùng "_" để nối từ ghép). Mỗi emoji được bao bằng khoảng trắng nên không
    dính vào chữ kề bên. Bộ chỉnh màu da bị xoá trước (👍🏻 và 👍 cho cùng kết quả); ký tự
    ghép (U+FE0F, ZWJ) được gộp vào emoji; emoticon ASCII như ":3", "<3", ":>" không bị đụng.
    """

    def to_words(_chars, data):
        name = data["en"].strip(":").replace("_", " ").replace("-", " ")
        if name.startswith("keycap "):  # 5️⃣ -> "5"
            name = name[len("keycap ") :]
        return f" {HEART_NAMES.get(name, name)} "

    return emoji.replace_emoji(SKIN_TONES.sub("", text), to_words)


def fix_char(c: str) -> str:
    cat = unicodedata.category(c)
    if cat == "Cc":  # ký tự điều khiển -> khoảng trắng
        return " "
    if cat == "Cf" or c in VARIATION_SELECTORS:  # ký tự định dạng/zero-width -> bỏ
        return ""
    if (
        MATH_ALNUM_START <= ord(c) <= MATH_ALNUM_END
    ):  # chữ đậm/nghiêng kiểu toán -> chữ/số ASCII thường
        norm = unicodedata.normalize("NFKC", c)
        # điểm mã chưa gán trong khối được NFKC trả lại chính nó (ngoài BMP) -> rơi xuống nhánh dưới
        if all(ord(n) <= 0xFFFF for n in norm):
            return norm
    if ord(c) > 0xFFFF:  # ký tự ngoài BMP còn sót: pyjnius sẽ làm hỏng khi qua Java
        return " "
    if cat in ("So", "Sk") and ord(c) > 0x7F and c not in KEEP_SYMBOLS:
        norm = unicodedata.normalize("NFKC", c)
        if norm != c and all(n.isascii() or n in KEEP_SYMBOLS for n in norm):
            return norm  # ℃ -> °C, № -> No, ㎡ -> m2, ＾ -> ^
        if norm.startswith(
            " "
        ):  # dấu thanh gõ rời (´ ¨ ...): bỏ, không tách chữ kề bên
            return ""
        return " "  # ký hiệu vô nghĩa, gồm cả U+FFFD
    return c


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = html.unescape(text)
    text = HTML_TAG.sub(" ", text)
    text = URL.sub(" ", text)
    # phải đổi emoji trước khi bỏ ký tự Cf, vì ZWJ (Cf) là một phần của emoji ghép
    text = emoji_to_words(text)
    text = "".join(f" {EXTRA_SYMBOLS[c]} " if c in EXTRA_SYMBOLS else c for c in text)
    text = "".join(map(fix_char, text))
    # NFKC của chữ toán học có thể để dấu tổ hợp rời (𝐚 + U+0301) -> ghép lại thành "á"
    text = unicodedata.normalize("NFC", text)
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
        raise SystemExit(
            f"[{split}] cột {col} có nhãn ngoài 0..3: "
            f"{sorted(df.loc[bad[col], col].unique().tolist())}"
        )
    out = df[["Review"]].copy()
    out["Review"] = out["Review"].fillna("").map(clean_text)
    for c in aspects:
        out[c] = df[c].astype(int).map(LABEL_MAP)
    return out, aspects


def label_counts(df: pd.DataFrame, aspects: list[str]) -> pd.DataFrame:
    return (
        df[aspects]
        .apply(pd.Series.value_counts)
        .reindex(range(4))
        .fillna(0)
        .astype(int)
    )


def segmenter():
    need = [
        VNCORENLP_DIR / "VnCoreNLP-1.2.jar",
        VNCORENLP_DIR / "models" / "wordsegmenter" / "vi-vocab",
        VNCORENLP_DIR / "models" / "wordsegmenter" / "wordsegmenter.rdr",
    ]
    if not all(p.exists() for p in need):
        raise SystemExit(
            "Chưa có VnCoreNLP trong models/vncorenlp/. "
            "Hãy chạy: python src/data_prep/download_model.py"
        )
    import py_vncorenlp  # JVM chỉ tạo được 1 lần/process; hàm này chỉ gọi 1 lần

    # lưu ý: constructor gọi os.chdir(save_dir) nên mọi đường dẫn khác phải là tuyệt đối
    return py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORENLP_DIR))


def word_segment(seg, text: str) -> str:
    """Tách từ một review. Text phải đã qua clean_text: ở đó emoji được đổi thành chữ, chữ toán
    học được NFKC về chữ ASCII thường và ký tự ngoài BMP còn sót bị bỏ, vì pyjnius cắt ký tự ngoài
    BMP còn 16 bit nên đi qua Java sẽ thành ký tự rác (Hangul)."""
    out = " ".join(seg.word_segment(text))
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
    lab = {
        s: {
            k: tuple(r)
            for k, r in zip(keys[s], data[s][aspects].itertuples(index=False))
        }
        for s in SPLITS
    }
    leak_conflict = sum(
        1
        for k in keys["train"][leak_mask]
        if any(k in lab[s] and lab[s][k] != lab["train"][k] for s in ("dev", "test"))
    )
    print(
        f"   - train: {int(dup_mask.sum())} review trùng trong train (nhóm mâu thuẫn nhãn: {conflict})"
    )
    print(
        f"   - train: {int(leak_mask.sum())} review trùng với dev/test (mâu thuẫn nhãn: {leak_conflict})"
    )
    data["train"] = train[~(dup_mask | leak_mask)].reset_index(drop=True)
    n_dt = len(set(keys["dev"]) & set(keys["test"]))
    print(f"   - dev và test trùng nhau {n_dt} review (giữ nguyên, không bỏ)")

    print("[3/4] Tách từ bằng VnCoreNLP ...")
    seg = segmenter()
    for split in SPLITS:
        data[split].insert(
            1,
            "Review_segmented",
            [word_segment(seg, t) for t in data[split]["Review"]],
        )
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
