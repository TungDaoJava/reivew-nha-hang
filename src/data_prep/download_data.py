"""Tải bộ dữ liệu VLSP 2018 ABSA (Restaurant) từ Hugging Face về data/raw.

Chạy từ thư mục gốc của repo:
    python src/data_prep/download_data.py
"""

import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

REPO_ID = "visolex/VLSP2018-ABSA-Restaurant"
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
HF_DIR = RAW_DIR / "vlsp2018_restaurant_hf"


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix in (".json", ".jsonl"):
        return pd.read_json(path, lines=path.suffix == ".jsonl")
    raise ValueError(f"Không đọc được {path}")


# Windows: tránh lỗi in tiếng Việt ra terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main() -> None:
    print(f"[1/3] Đang tải {REPO_ID} ...")
    snapshot_download(repo_id=REPO_ID, repo_type="dataset", local_dir=HF_DIR)

    files = [
        p
        for p in HF_DIR.rglob("*")
        if p.suffix in (".csv", ".parquet", ".json", ".jsonl")
        and ".cache" not in p.parts
    ]
    if not files:
        raise SystemExit(f"Không thấy file dữ liệu trong {HF_DIR}")
    print("[2/3] Các file đã tải:")
    for p in files:
        print("   -", p.relative_to(ROOT))

    df = pd.concat([read_any(p) for p in files], ignore_index=True)
    print(f"      Tổng {len(df)} dòng, các cột: {list(df.columns)}")

    print("[3/3] Tách train / dev / test ...")
    if "type" in df.columns:
        for split, part in df.groupby("type"):
            out = RAW_DIR / f"vlsp2018_{split}.csv"
            part.drop(columns=["type"]).to_csv(out, index=False, encoding="utf-8-sig")
            print(f"   - {out.relative_to(ROOT)}: {len(part)} dòng")
    else:
        out = RAW_DIR / "vlsp2018_all.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"   Không có cột 'type', đã lưu chung vào {out.relative_to(ROOT)}")

    print("Xong! Dữ liệu nằm trong data/raw/")


if __name__ == "__main__":
    main()
