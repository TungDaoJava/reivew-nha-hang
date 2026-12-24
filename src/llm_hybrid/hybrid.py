"""Hệ thống kết hợp: PhoBERT trả lời trước, khía cạnh nào PhoBERT chưa chắc thì hỏi LLM.

Với mỗi khía cạnh, PhoBERT chắc khi xác suất lớn nhất (đã hiệu chỉnh) >= ngưỡng trong
src/llm_hybrid/hybrid_config.json. Các khía cạnh còn lại gửi LLM trong một lần gọi duy nhất. Kết quả mỗi ô:
    source "phobert"  giữ nhãn PhoBERT
    source "llm"      lấy nhãn LLM (confidence high hoặc medium)
    source "review"   cần người kiểm duyệt: LLM lỗi, trả sai hoặc không chắc (low); label là
                      nhãn PhoBERT dùng làm gợi ý, reason ghi lý do
Ngưỡng chỉ đọc từ hybrid_config.json; nhiệt độ T lúc chạy lấy từ calibration.json của checkpoint
(file config chỉ để đối chiếu, check_config cảnh báo nếu lệch).
"""

import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_hybrid.llm import ASPECTS, PROMPT_VERSION, ask_llm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).resolve().parent / "hybrid_config.json"
EPS = 1e-9  # như src/model/calibrate.py: xác suất >= ngưỡng - EPS vẫn tính là đạt

log = logging.getLogger("hybrid")


def load_config(path=CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_config(config: dict, predictor) -> list[str]:
    """Đối chiếu config với model và LLM đang dùng; trả về (và log) các cảnh báo, rỗng nếu khớp."""
    warns = []
    for a, t in zip(ASPECTS, predictor.temperatures):
        if abs(config["temperature"][a] - float(t)) > 1e-6:
            warns.append(
                f"T của {a} trong config ({config['temperature'][a]:.6f}) lệch calibration.json ({t:.6f})"
            )
    ckpt = Path(config["checkpoint"])
    ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
    if ckpt.resolve() != predictor.model_dir.resolve():
        warns.append(
            f"checkpoint trong config là {ckpt}, đang dùng {predictor.model_dir}"
        )
    if config["prompt_version"] != PROMPT_VERSION:
        warns.append(
            f"prompt_version trong config là {config['prompt_version']}, code là {PROMPT_VERSION}"
        )
    llm_model = os.environ.get("LLM_MODEL")
    if llm_model and llm_model != config["llm_model"]:
        warns.append(
            f"llm_model trong config là {config['llm_model']}, LLM_MODEL là {llm_model}"
        )
    for w in warns:
        log.warning("config: %s", w)
    return warns


def uncertain_aspects(probs: np.ndarray, thresholds: dict) -> list[str]:
    """Các khía cạnh có xác suất lớn nhất < ngưỡng, theo thứ tự ASPECTS."""
    return [a for a, p in zip(ASPECTS, probs) if p.max() < thresholds[a] - EPS]


def _reason(error, answers, aspect):
    """Lý do ô phải kiểm duyệt, hoặc None nếu dùng được câu trả lời LLM cho ô này."""
    if error == "no_api_key":
        return "no_api_key"
    if error == "bad_json":
        return "bad_json"
    if error or answers is None:
        return "api_error"
    if aspect not in answers:
        return "missing"
    label, conf = answers[aspect]
    if label is None:
        return "bad_label"
    if conf not in ("high", "medium"):
        return "low_confidence"
    return None


def combine(text: str, probs: np.ndarray, thresholds: dict, ask=ask_llm) -> dict:
    """Ghép PhoBERT và LLM cho một review.

    text là văn bản gốc, probs [4, 4] là xác suất PhoBERT đã hiệu chỉnh. ask(text, aspects) trả về
    cùng dạng với llm.ask_llm. Nếu mọi khía cạnh đều chắc thì không gọi ask.
    """
    asked = uncertain_aspects(probs, thresholds)
    resp = ask(text, asked) if asked else None
    answers = resp["answers"] if resp else None
    cells = {}
    for a, p in zip(ASPECTS, probs):
        k = int(p.argmax())
        cell = {
            "label": k,
            "source": "phobert",
            "confidence": float(p[k]),
            "phobert_label": k,
            "llm_confidence": None,
            "reason": None,
        }
        if a in asked:
            reason = _reason(resp["error"], answers, a)
            if answers is not None:
                cell["llm_confidence"] = answers.get(a, (None, None))[1]
            if reason is None:
                cell["label"], cell["source"] = answers[a][0], "llm"
            else:
                cell["source"], cell["reason"] = "review", reason
        cells[a] = cell
    meta = None
    if resp:
        meta = {k: v for k, v in resp.items() if k not in ("answers", "raw")}
        meta["aspects"] = asked
    return {
        "aspects": cells,
        "needs_review": any(c["source"] == "review" for c in cells.values()),
        "llm": meta,
    }


def analyze(text: str, predictor, config: dict, ask=ask_llm) -> dict:
    """Văn bản gốc -> kết quả combine. Ném ValueError nếu review rỗng sau khi làm sạch."""
    text = text.strip()
    result = combine(text, predictor.predict(text), config["thresholds"], ask)
    log.info(
        "review %d ký tự: hỏi LLM %s, cần kiểm duyệt: %s",
        len(text),
        result["llm"]["aspects"] if result["llm"] else [],
        result["needs_review"],
    )
    return result
