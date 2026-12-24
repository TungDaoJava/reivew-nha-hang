"""Tải PhoBERT (vinai/phobert-base) và bộ tách từ VnCoreNLP về models/.

Chạy từ thư mục gốc của repo:
    python src/data_prep/download_model.py              # phobert-base (mặc định)
    python src/data_prep/download_model.py --large     # phobert-large (nặng hơn ~1.4 GB)
"""

import argparse
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[2]

VNCORENLP_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
# chỉ lấy phần tách từ, bỏ POS/NER/parser cho nhẹ
VNCORENLP_FILES = [
    "VnCoreNLP-1.2.jar",
    "models/wordsegmenter/vi-vocab",
    "models/wordsegmenter/wordsegmenter.rdr",
]


# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def download_vncorenlp() -> Path:
    # py_vncorenlp.download_model() cần wget nên không chạy được trên Windows
    out = ROOT / "models" / "vncorenlp"
    print(f"Đang tải VnCoreNLP vào {out.relative_to(ROOT)} ...")
    for name in VNCORENLP_FILES:
        dest = out / name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(VNCORENLP_URL + name, tmp)
        tmp.replace(dest)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--large", action="store_true", help="tải vinai/phobert-large")
    args = ap.parse_args()

    repo_id = "vinai/phobert-large" if args.large else "vinai/phobert-base"
    out = ROOT / "models" / repo_id.split("/")[1]
    print(f"Đang tải {repo_id} vào {out.relative_to(ROOT)} ...")
    snapshot_download(
        repo_id=repo_id,
        local_dir=out,
        # chỉ lấy bản PyTorch + tokenizer, bỏ bản TensorFlow/Flax cho nhẹ
        allow_patterns=[
            "*.json",
            "*.txt",
            "*.bin",
            "*.safetensors",
            "bpe.codes",
            "vocab.txt",
        ],
    )

    vncorenlp_dir = download_vncorenlp()

    # Kiểm tra nhanh: tách từ bằng VnCoreNLP rồi đưa qua PhoBERT
    import py_vncorenlp
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(out)
    model = AutoModel.from_pretrained(out)
    segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(vncorenlp_dir))
    text = " ".join(segmenter.word_segment("Đồ ăn ngon nhưng phục vụ hơi chậm."))
    print("Tách từ:", text)
    ids = tok(text, return_tensors="pt")
    print("Số token:", ids["input_ids"].shape[1])
    print("Kích thước vector:", model(**ids).last_hidden_state.shape)
    print("Xong! Model nằm trong", out, "và", vncorenlp_dir)


if __name__ == "__main__":
    main()
