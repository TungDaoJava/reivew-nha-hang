"""Dự đoán 4 khía cạnh của một review bằng PhoBERT đã train (models/<run>/best.pt).

Mỗi review ra xác suất [4 khía cạnh, 4 nhãn], đã chia logits cho nhiệt độ T của từng khía cạnh
(models/<run>/calibration.json, do src/model/calibrate.py tạo). Thứ tự khía cạnh: khong_gian, gia,
chat_luong_mon, phuc_vu. Thứ tự nhãn (cũng là nhãn số): 0 không đề cập, 1 tích cực, 2 trung tính,
3 tiêu cực.

Thư mục model lấy theo thứ tự: tham số model_dir, biến môi trường ABSA_MODEL_DIR, rồi mặc định
models/phobert-vg-lr3e5-b16. Cần Java và models/vncorenlp (python src/data_prep/download_model.py) để tách từ.

Chạy từ thư mục gốc của repo:
    python src/model/predict.py "Quán sạch, đồ ăn hơi mặn, nhân viên dễ thương"
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoTokenizer, RobertaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_prep.clean_data import clean_text, segmenter, word_segment  # noqa: E402
from llm_hybrid.llm import ASPECTS, LABEL_CODES  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = ROOT / "models" / "phobert-vg-lr3e5-b16"
MAX_LEN = 256


class AspectModel(nn.Module):
    """PhoBERT + 4 đầu phân loại. Đầu ra [B, 4, 4]: batch x khía cạnh x nhãn.

    Chép từ cell 3 của notebooks/train_phobert.ipynb, phải giữ đúng tên lớp để nạp được best.pt.
    """

    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        hidden = encoder.config.hidden_size
        self.heads = nn.ModuleList(
            [nn.Linear(hidden, len(LABEL_CODES)) for _ in ASPECTS]
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(
            out.last_hidden_state[:, 0]
        )  # vector token <s> đại diện cả review
        return torch.stack([head(cls) for head in self.heads], dim=1)


def resolve_model_dir(model_dir=None) -> Path:
    p = Path(model_dir or os.environ.get("ABSA_MODEL_DIR") or DEFAULT_MODEL_DIR)
    return p if p.is_absolute() else ROOT / p


class Predictor:
    def __init__(self, model_dir=None, calibrated=True):
        """calibrated=False cho model chưa có calibration.json: coi T = 1 (argmax không đổi)."""
        self.model_dir = resolve_model_dir(model_dir)
        d = self.model_dir
        needed = ("best.pt", "config.json") + (
            ("calibration.json",) if calibrated else ()
        )
        for name in needed:
            if not (d / name).exists():
                raise SystemExit(f"Thiếu {d / name}")
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        # best.pt không có pooler (train với add_pooling_layer=False)
        encoder = RobertaModel(AutoConfig.from_pretrained(d), add_pooling_layer=False)
        self.model = AspectModel(encoder)
        ckpt = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.eval()
        if calibrated:
            calib = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
            self.temperatures = np.array(
                [calib["aspects"][a]["T"] for a in ASPECTS], dtype=np.float64
            )
        else:
            self.temperatures = np.ones(len(ASPECTS))
        self._seg = None

    def segment(self, text: str) -> str:
        """Làm sạch rồi tách từ, cùng cách xử lý với dữ liệu train."""
        text = clean_text(text)
        if not text:
            raise ValueError("Review rỗng sau khi làm sạch")
        if self._seg is None:
            # py_vncorenlp đổi thư mục làm việc khi tạo JVM, đưa về như cũ
            cwd = os.getcwd()
            try:
                self._seg = segmenter()
            finally:
                os.chdir(cwd)
        return word_segment(self._seg, text)

    @torch.inference_mode()
    def predict_segmented(self, texts, batch_size=16) -> np.ndarray:
        """Văn bản đã tách từ -> xác suất đã hiệu chỉnh, shape [N, 4, 4]."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(
                list(texts[i : i + batch_size]),
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors="pt",
            )
            logits = self.model(enc["input_ids"], enc["attention_mask"])
            logits = logits.double().numpy() / self.temperatures[None, :, None]
            z = logits - logits.max(axis=2, keepdims=True)
            e = np.exp(z)
            out.append(e / e.sum(axis=2, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, len(ASPECTS), 4))

    def predict(self, text: str) -> np.ndarray:
        """Một review (văn bản gốc) -> xác suất [4, 4]."""
        return self.predict_segmented([self.segment(text)])[0]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit('Cách dùng: python src/model/predict.py "câu review"')
    probs = Predictor().predict(sys.argv[1])
    for a, p in zip(ASPECTS, probs):
        k = int(p.argmax())
        print(f"{a:<16}{LABEL_CODES[k]:<14}{p[k]:.3f}")


if __name__ == "__main__":
    main()
