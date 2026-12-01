"""Tải model PhoBERT (vinai/phobert-base) từ Hugging Face về models/.

Chạy từ thư mục gốc của repo:
    python src/download_model.py              # phobert-base (mặc định)
    python src/download_model.py --large      # phobert-large (nặng hơn ~1.4 GB)
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]


# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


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
        allow_patterns=["*.json", "*.txt", "*.bin", "*.safetensors", "bpe.codes", "vocab.txt"],
    )

    # Kiểm tra nhanh: load tokenizer + model
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out)
    model = AutoModel.from_pretrained(out)
    ids = tok("Đồ_ăn ngon nhưng phục_vụ hơi chậm .", return_tensors="pt")
    print("Số token:", ids["input_ids"].shape[1])
    print("Kích thước vector:", model(**ids).last_hidden_state.shape)
    print("Xong! Model nằm trong", out)


if __name__ == "__main__":
    main()
