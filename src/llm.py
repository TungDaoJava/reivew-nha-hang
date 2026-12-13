"""Hỏi LLM (API tương thích OpenAI) nhãn của một vài khía cạnh trong review mà PhoBERT chưa chắc.

Cấu hình đọc từ biến môi trường LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (xem .env.example); hàm
load_env nạp chúng từ file .env nếu có. Chỉ dùng thư viện chuẩn. Không ghi key, header hay nội dung
review vào log; log chỉ có mã HTTP, loại lỗi, số token và độ trễ.

Prompt lấy từ reports/huong_dan_gan_nhan.html (cùng hướng dẫn người gán nhãn dùng), few-shot chỉ
dùng câu trong hướng dẫn đó, không dùng review Google. Đổi prompt thì phải đổi PROMPT_VERSION.

Định dạng LLM trả về, chỉ gồm các khía cạnh được hỏi:
    {"chat_luong_mon": {"label": "tieu_cuc", "confidence": "high"}}
label là một trong khong_de_cap, tich_cuc, trung_tinh, tieu_cuc; confidence là high, medium, low.
"""

import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("llm")

PROMPT_VERSION = "v1"
ASPECTS = ["khong_gian", "gia", "chat_luong_mon", "phuc_vu"]
LABEL_CODES = ["khong_de_cap", "tich_cuc", "trung_tinh", "tieu_cuc"]  # index = nhãn số
CONFIDENCES = ["high", "medium", "low"]

SYSTEM_PROMPT = """\
Bạn gán nhãn cảm xúc theo khía cạnh cho review nhà hàng tiếng Việt. Chỉ dựa vào chữ trong review, \
không đoán từ số sao.

Bốn khía cạnh (mã dùng trong JSON):
- khong_gian: chỗ ngồi, độ rộng, sạch sẽ, trang trí, máy lạnh, tiếng ồn.
- gia: giá món, giá đồ uống, khuyến mãi.
- chat_luong_mon: vị, độ tươi, khẩu phần, cách bày món, độ đa dạng của đồ ăn và đồ uống.
- phuc_vu: thái độ nhân viên, thời gian chờ, giữ xe, giao hàng.

Bốn nhãn (mã dùng trong JSON):
- khong_de_cap: review không nói gì về khía cạnh đó.
- tich_cuc: khen, kể cả khen nhẹ như "ok", "ổn".
- trung_tinh: có nhắc đến nhưng không khen không chê ("bình thường", "tạm được", "không tệ"), \
hoặc vừa khen vừa chê.
- tieu_cuc: chê, kể cả chê nhẹ như "hơi mắc", "hơi lâu".
"Không đề cập" khác "trung tính": review không có chữ nào về giá thì giá là khong_de_cap, \
không phải trung_tinh.

Các ca khó:
- Một câu nói nhiều khía cạnh: gán riêng từng khía cạnh. "không ngon lắm, nhưq đc cái phục vụ \
nhanh thân thiện" -> món tieu_cuc, phục vụ tich_cuc.
- Vừa khen vừa chê cùng một khía cạnh, kể cả chê nhẹ: trung_tinh. "Hơi ít nhưng mà ngon lắm \
lắm ý !" -> món trung_tinh.
- Nêu số tiền kèm ý rẻ ("chỉ", "có ... thôi"): giá tich_cuc. "cực ngon chỉ 139k" -> giá tich_cuc.
- Giá cao nhưng đáng tiền: giá trung_tinh. "Giá cao hơn quán thường chút nhưng đáng tiền bỏ ra" \
-> giá trung_tinh.
- Phủ định: đọc cả cụm, không bắt theo từ "tệ" hay "chê". "Món ăn không tệ" -> món trung_tinh.
- Mỉa mai: gán theo ý thật. "Phục vụ nhanh ghê, chờ có 1 tiếng" -> phục vụ tieu_cuc.
- So sánh: chỉ xét quán đang được review. "Lẩu ngon. Nhưng cảm thấy không ngon bằng ở quán \
Ngân Béo" -> món tich_cuc.
- Đông khách, vị trí, hoặc khen chung cả quán: không tính vào khía cạnh nào. "quán rất đông \
khách" -> không gian khong_de_cap.

Chỉ trả lời các khía cạnh được hỏi, không thêm khía cạnh khác. Mỗi khía cạnh có label và \
confidence:
- high: nghĩa rõ ràng.
- medium: nhãn hợp lý nhưng có thể hiểu khác.
- low: không chắc.
Chỉ trả về một đối tượng JSON, không viết gì thêm, không dùng khối mã. Ví dụ: \
{"chat_luong_mon": {"label": "tieu_cuc", "confidence": "high"}}\
"""


def _ans(label, confidence):
    return {"label": label, "confidence": confidence}


# (review, khía cạnh hỏi, câu trả lời mẫu); toàn câu trong hướng dẫn gán nhãn
FEW_SHOTS = [
    (
        "không ngon lắm, nhưq đc cái phục vụ nhanh thân thiện",
        ASPECTS,
        {
            "khong_gian": _ans("khong_de_cap", "high"),
            "gia": _ans("khong_de_cap", "high"),
            "chat_luong_mon": _ans("tieu_cuc", "high"),
            "phuc_vu": _ans("tich_cuc", "high"),
        },
    ),
    (
        "Phục vụ nhanh ghê, chờ có 1 tiếng. Món ăn không tệ.",
        ["chat_luong_mon", "phuc_vu"],
        {
            "chat_luong_mon": _ans("trung_tinh", "medium"),
            "phuc_vu": _ans("tieu_cuc", "high"),
        },
    ),
    (
        (
            "Lẩu ngon. Nhưng cảm thấy không ngon bằng ở quán Ngân Béo. "
            "Giá cao hơn quán thường chút nhưng đáng tiền bỏ ra"
        ),
        ["gia", "chat_luong_mon"],
        {
            "gia": _ans("trung_tinh", "high"),
            "chat_luong_mon": _ans("tich_cuc", "medium"),
        },
    ),
    (
        "Quán rất đông khách. Hơi ít nhưng mà ngon lắm lắm ý!",
        ["khong_gian", "chat_luong_mon"],
        {
            "khong_gian": _ans("khong_de_cap", "high"),
            "chat_luong_mon": _ans("trung_tinh", "high"),
        },
    ),
]


def load_env(path=ROOT / ".env") -> None:
    """Nạp KEY=VALUE từ file vào os.environ, không ghi đè biến đã có. Không có file thì bỏ qua."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def user_message(text: str, aspects) -> str:
    return f'Review: """{text}"""\nKhía cạnh cần gán: {", ".join(aspects)}'


def build_messages(text: str, aspects) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_text, shot_aspects, answer in FEW_SHOTS:
        messages.append(
            {"role": "user", "content": user_message(shot_text, shot_aspects)}
        )
        messages.append(
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}
        )
    messages.append({"role": "user", "content": user_message(text, aspects)})
    return messages


def parse_response(content, aspects) -> dict | None:
    """Chuỗi trả lời -> {khía cạnh: (nhãn số | None, confidence | None)} cho các khía cạnh được hỏi.

    Trả None nếu không đọc được JSON dạng đối tượng. Nhãn hoặc confidence lạ thành None, khía
    cạnh không được hỏi bị bỏ, khía cạnh được hỏi mà LLM không trả thì vắng mặt trong kết quả
    (khác với có mặt nhưng nhãn sai, là (None, ...)).
    """
    if not isinstance(content, str):
        return None
    start, end = content.find("{"), content.rfind("}")  # bỏ rào ```json và chữ thừa
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(content[start : end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    answers = {}
    for a in aspects:
        if a not in data:
            continue
        item = data[a]
        label = conf = None
        if isinstance(item, dict):
            raw_label, raw_conf = item.get("label"), item.get("confidence")
            if isinstance(raw_label, str) and raw_label.strip().lower() in LABEL_CODES:
                label = LABEL_CODES.index(raw_label.strip().lower())
            if isinstance(raw_conf, str) and raw_conf.strip().lower() in CONFIDENCES:
                conf = raw_conf.strip().lower()
        answers[a] = (label, conf)
    return answers


def _post(url, body, headers, timeout):
    """Một lần gọi API, trả về (json, mã lỗi, nên thử lại). Gọi được thì mã lỗi là None."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), None, False
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        return None, f"http_{code}", code == 429 or code >= 500
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        http.client.HTTPException,  # vd IncompleteRead khi server ngắt giữa chừng
    ) as e:
        return None, type(e).__name__, True
    except ValueError:
        return None, "bad_response", False


def ask_llm(text: str, aspects, timeout=15, retries=1) -> dict:
    """Hỏi LLM nhãn của các khía cạnh trong aspects.

    Trả {"answers", "error", "prompt_tokens", "completion_tokens", "latency_ms", "model", "raw"}.
    answers là kết quả parse_response (None nếu lỗi), error là None khi gọi được. Thiếu LLM_API_KEY
    thì trả error "no_api_key" ngay, không gọi mạng. Thử lại tối đa `retries` lần khi lỗi mạng,
    timeout, 429 hoặc 5xx; lỗi 4xx khác không thử lại.
    """
    result = {
        "answers": None,
        "error": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "latency_ms": None,
        "model": None,
        "raw": None,
    }
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        result["error"] = "no_api_key"
        return result
    base_url = os.environ.get("LLM_BASE_URL", "https://api.yescale.io/v1")
    model = os.environ.get("LLM_MODEL", "gpt-5.6-luna")
    result["model"] = model
    body = json.dumps(
        {
            "model": model,
            "messages": build_messages(text, aspects),
            "temperature": 0,
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "absa-demo/1.0",
    }
    url = base_url.rstrip("/") + "/chat/completions"

    start = time.perf_counter()
    for attempt in range(retries + 1):
        data, error, retry = _post(url, body, headers, timeout)
        if error is None or not retry or attempt == retries:
            break
        log.warning("LLM lỗi %s, thử lại lần %d", error, attempt + 1)
    result["latency_ms"] = int((time.perf_counter() - start) * 1000)
    if error:
        result["error"] = error
        log.warning("LLM lỗi %s sau %d ms", error, result["latency_ms"])
        return result

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    usage = data.get("usage") if isinstance(data, dict) else None
    if isinstance(usage, dict):
        result["prompt_tokens"] = usage.get("prompt_tokens")
        result["completion_tokens"] = usage.get("completion_tokens")
    result["raw"] = content
    result["answers"] = parse_response(content, aspects)
    if result["answers"] is None:
        result["error"] = "bad_json"
    log.info(
        "LLM ok: %d khía cạnh, %s token vào, %s token ra, %d ms",
        len(aspects),
        result["prompt_tokens"],
        result["completion_tokens"],
        result["latency_ms"],
    )
    return result
