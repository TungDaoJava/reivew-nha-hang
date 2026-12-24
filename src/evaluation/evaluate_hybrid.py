"""Đánh giá hệ thống kết hợp PhoBERT + LLM trên tập val Google (data/raw/google_split/google_val.csv).

Chỉ đọc tập val, không bao giờ dùng test (đường dẫn file val cố định trong code). Ngưỡng và nhiệt độ
lấy từ src/llm_hybrid/hybrid_config.json và models/<run>/calibration.json, không ghi lại vào config, không
đụng DB. Văn bản gốc gửi LLM lấy từ cột text_raw của data/raw/google_to_label.csv (nối theo
review_id). Review Google không được ghi ra ngoài data/raw/ và models/.

Các bước:
    1. Kiểm tra trước: xác suất tính lại từ Review_segmented khớp val_logits.npz (cùng thứ tự, nhãn
       trùng CSV); tách từ lại text_raw ra đúng Review_segmented.
    2. Với mỗi review, khía cạnh nào PhoBERT chưa chắc (theo ngưỡng config) thì hỏi LLM một lần
       cho cả nhóm khía cạnh đó. Kết quả LLM lưu cache (khoá prompt|review_id|khía cạnh|model) để
       chạy lại không gọi lại; lỗi không được cache.
    3. In: macro-F1 PhoBERT, macro-F1 kết hợp theo config, và kết hợp với ngưỡng chất lượng món 0,65
       (dùng lại câu trả lời LLM của cùng lần gọi; ô món có xác suất trong [0,65; ngưỡng món trong
       config) giữ PhoBERT), số liệu từng khía cạnh, vùng [0,65; ngưỡng món trong config) của chất
       lượng món, số lần gọi, token, độ trễ. Nếu config đã là 0,65 (như hiện nay, chốt sau Lần 15)
       thì cột 0,65 trùng cột kết hợp và mục (e) rỗng.
    4. Ghi models/<run>/hybrid_val.json: tóm tắt và chi tiết từng ô đã hỏi LLM (không có văn bản).

Chạy từ thư mục gốc của repo (cần Java, models/vncorenlp, LLM_API_KEY trong .env):
    python src/evaluation/evaluate_hybrid.py [--model-dir models/<run>] [--no-llm] [--cache đường_dẫn]
--no-llm: không gọi mạng, chỉ dùng cache (ô thiếu cache tính là cần kiểm duyệt).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_hybrid import hybrid, llm  # noqa: E402
from llm_hybrid.hybrid import ASPECTS, EPS  # noqa: E402
from model.predict import Predictor  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
VAL_PATH = ROOT / "data" / "raw" / "google_split" / "google_val.csv"
TEXT_PATH = ROOT / "data" / "raw" / "google_to_label.csv"
N_VAL = 249
ALT_THRESHOLD = 0.65  # ngưỡng chất lượng món cần so sánh với ngưỡng trong config
AGREE_MIN = 0.99  # tỉ lệ argmax khớp tối thiểu giữa CPU fp32 ở đây và val_logits.npz


def macro_f1(preds: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    """Như compute_metrics của notebook: F1 macro đủ 4 nhãn từng khía cạnh rồi trung bình."""
    per = {}
    for i, a in enumerate(ASPECTS):
        _, _, f1, _ = precision_recall_fscore_support(
            labels[:, i], preds[:, i], labels=[0, 1, 2, 3], zero_division=0
        )
        per[a] = float(f1.mean())
    return float(np.mean(list(per.values()))), per


def load_val() -> pd.DataFrame:
    val = pd.read_csv(VAL_PATH, encoding="utf-8-sig", keep_default_na=False)
    assert len(val) == N_VAL, f"google_val.csv có {len(val)} dòng, cần {N_VAL}"
    raw = pd.read_csv(TEXT_PATH, encoding="utf-8-sig", keep_default_na=False)
    text = dict(zip(raw["review_id"], raw["text_raw"]))
    missing = [r for r in val["review_id"] if not text.get(r, "").strip()]
    assert not missing, f"thiếu text_raw cho {len(missing)} review"
    val["text_raw"] = val["review_id"].map(text)
    return val


def pre_checks(pred: Predictor, val: pd.DataFrame, probs: np.ndarray, model_dir: Path):
    """In kết quả hai kiểm tra trước; trả về True nếu tỉ lệ khớp argmax đủ cao."""
    npz = np.load(model_dir / "val_logits.npz")
    labels = val[ASPECTS].to_numpy()
    assert (npz["labels"] == labels).all(), "labels trong val_logits.npz khác CSV"
    z = npz["logits"].astype(np.float64) / pred.temperatures[None, :, None]
    z = z - z.max(axis=2, keepdims=True)
    ref = np.exp(z) / np.exp(z).sum(axis=2, keepdims=True)
    print("[1] Xác suất tính lại so với val_logits.npz (đã chia T):")
    ok = True
    for i, a in enumerate(ASPECTS):
        agree = float((probs[:, i].argmax(1) == ref[:, i].argmax(1)).mean())
        diff = float(np.abs(probs[:, i] - ref[:, i]).max())
        ok &= agree >= AGREE_MIN
        print(f"   {a:<16} argmax khớp {agree:.4f}, lệch xác suất lớn nhất {diff:.5f}")
    print("[2] Tách từ lại text_raw so với Review_segmented:")
    bad = [
        rid
        for rid, raw, seg in zip(
            val["review_id"], val["text_raw"], val["Review_segmented"]
        )
        if pred.segment(raw) != seg
    ]
    print(f"   {len(bad)}/{len(val)} review lệch; ví dụ review_id: {bad[:5]}")
    return ok


class Cache:
    """Cache câu trả lời LLM trong một file JSON, ghi lại (atomic) sau mỗi lần gọi."""

    def __init__(self, path: Path):
        self.path = path
        self.data = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def get(self, key):
        e = self.data.get(key)
        if e is None:
            return None
        return {**e, "answers": {a: tuple(v) for a, v in e["answers"].items()}}

    def put(self, key, resp):
        self.data[key] = {
            **{k: v for k, v in resp.items() if k != "raw"},
            "answers": resp["answers"],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


def get_responses(val, probs, thresholds, cache, no_llm):
    """Câu trả lời LLM cho từng review có khía cạnh chưa chắc. Trả về (resps, số lần gọi mới)."""
    model = os.environ.get("LLM_MODEL", "gpt-5.6-luna")  # cùng mặc định với llm.ask_llm
    resps, calls = {}, 0
    todo = [
        (i, hybrid.uncertain_aspects(probs[i], thresholds)) for i in range(len(val))
    ]
    todo = [(i, asked) for i, asked in todo if asked]
    for n, (i, asked) in enumerate(todo, 1):
        rid = val["review_id"][i]
        key = f"{llm.PROMPT_VERSION}|{rid}|{','.join(asked)}|{model}"
        resp = cache.get(key)
        if resp is None and no_llm:
            resp = {"answers": None, "error": "no_api_key"}
        elif resp is None:
            resp = llm.ask_llm(val["text_raw"][i], asked)
            calls += 1
            if resp["error"] is None:
                cache.put(key, resp)
            print(f"   gọi LLM {n}/{len(todo)}: {resp['error'] or 'ok'}", flush=True)
            if resp["error"] in ("http_401", "http_403"):
                raise SystemExit(
                    f"LLM trả {resp['error']}: kiểm tra LLM_API_KEY và LLM_BASE_URL. "
                    "Kết quả đã gọi được vẫn nằm trong cache."
                )
        resps[i] = resp
    return resps, calls


def restrict(resp, aspects):
    """Phản hồi chỉ giữ câu trả lời của các khía cạnh được hỏi (để dùng lại cho ngưỡng cao hơn)."""
    answers = resp["answers"]
    if answers is not None:
        answers = {a: answers[a] for a in aspects if a in answers}
    return {**resp, "answers": answers}


def run_hybrid(val, probs, thresholds, resps):
    """Chạy hybrid.combine cho cả tập, ask lấy từ resps. Trả về (nhãn [N,4], các ô)."""
    preds, cells = np.zeros((len(val), 4), dtype=int), []
    for i in range(len(val)):
        out = hybrid.combine(
            val["text_raw"][i],
            probs[i],
            thresholds,
            ask=lambda _t, aspects, i=i: restrict(resps[i], aspects),
        )
        cells.append(out["aspects"])
        preds[i] = [out["aspects"][a]["label"] for a in ASPECTS]
    return preds, cells


def acc(pred, gold):
    return float((np.array(pred) == np.array(gold)).mean()) if len(gold) else None


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", default=None, help="mặc định theo ABSA_MODEL_DIR")
    ap.add_argument(
        "--no-llm", action="store_true", help="không gọi mạng, chỉ dùng cache"
    )
    ap.add_argument("--cache", default=None, help="file cache câu trả lời LLM")
    args = ap.parse_args()

    llm.load_env()
    if not args.no_llm and not os.environ.get("LLM_API_KEY", "").strip():
        raise SystemExit("Thiếu LLM_API_KEY (đặt trong .env), hoặc dùng --no-llm")
    config = hybrid.load_config()
    thresholds = config["thresholds"]
    alt = {**thresholds, "chat_luong_mon": ALT_THRESHOLD}
    assert ALT_THRESHOLD <= thresholds["chat_luong_mon"], (
        "ngưỡng món trong config < 0,65"
    )

    pred = Predictor(args.model_dir)
    model_dir = pred.model_dir
    hybrid.check_config(config, pred)
    cache_path = Path(
        args.cache or model_dir / f"llm_cache_val_{llm.PROMPT_VERSION}.json"
    )
    cache = Cache(cache_path)

    val = load_val()
    labels = val[ASPECTS].to_numpy()
    probs = pred.predict_segmented(val["Review_segmented"].tolist())
    print(f"Run {model_dir.name}: {len(val)} review val, prompt {llm.PROMPT_VERSION}")
    if not pre_checks(pred, val, probs, model_dir):
        raise SystemExit(f"Xác suất lệch val_logits.npz (khớp < {AGREE_MIN}), dừng")

    print("[3] Hỏi LLM các khía cạnh dưới ngưỡng:")
    resps, new_calls = get_responses(val, probs, thresholds, cache, args.no_llm)

    pho = probs.argmax(axis=2)
    f1_pho, per_pho = macro_f1(pho, labels)
    hyb, cells = run_hybrid(val, probs, thresholds, resps)
    f1_hyb, per_hyb = macro_f1(hyb, labels)
    hyb_alt, cells_alt = run_hybrid(val, probs, alt, resps)
    f1_alt, per_alt = macro_f1(hyb_alt, labels)

    print("\n(a) Macro-F1 PhoBERT, kết hợp (config), kết hợp (món 0,65):")
    print(f"{'':<16}{'PhoBERT':>9}{'Kết hợp':>9}{'Món 0,65':>10}")
    for a in ASPECTS:
        print(f"{a:<16}{per_pho[a]:>9.4f}{per_hyb[a]:>9.4f}{per_alt[a]:>10.4f}")
    print(f"{'trung bình':<16}{f1_pho:>9.4f}{f1_hyb:>9.4f}{f1_alt:>10.4f}")

    summary = {
        "n": len(val),
        "prompt_version": llm.PROMPT_VERSION,
        "thresholds": thresholds,
        "macro_f1": {"phobert": f1_pho, "hybrid": f1_hyb, "hybrid_cqm_065": f1_alt},
        "macro_f1_by_aspect": {
            "phobert": per_pho,
            "hybrid": per_hyb,
            "hybrid_cqm_065": per_alt,
        },
        "aspects": {},
    }
    for name, c in (("config", cells), (f"món {ALT_THRESHOLD}", cells_alt)):
        reasons = {}
        for row in c:
            for cell in row.values():
                if cell["source"] == "review":
                    reasons[cell["reason"]] = reasons.get(cell["reason"], 0) + 1
        n_review = sum(reasons.values())
        print(f"(b/c) Ngưỡng {name}: {n_review} ô cần kiểm duyệt {reasons}")
        summary.setdefault("review_cells", {})[name] = {
            "n": n_review,
            "reasons": reasons,
        }

    print("\n(d) Từng khía cạnh (ô đã hỏi LLM):")
    print(
        f"{'':<16}{'hỏi':>5}{'LLM nhận':>9}{'kiểm duyệt':>11}{'acc LLM':>9}{'acc PhoBERT':>12}"
    )
    detail = []
    for i, a in enumerate(ASPECTS):
        idx = [r for r in range(len(val)) if probs[r, i].max() < thresholds[a] - EPS]
        used = [r for r in idx if cells[r][a]["source"] == "llm"]
        s = {
            "asked": len(idx),
            "llm_used": len(used),
            "review": len(idx) - len(used),
            "acc_llm": acc([hyb[r, i] for r in used], [labels[r, i] for r in used]),
            "acc_phobert_on_llm_cells": acc(
                [pho[r, i] for r in used], [labels[r, i] for r in used]
            ),
            "acc_phobert_on_asked": acc(
                [pho[r, i] for r in idx], [labels[r, i] for r in idx]
            ),
        }
        summary["aspects"][a] = s
        print(
            f"{a:<16}{s['asked']:>5}{s['llm_used']:>9}{s['review']:>11}"
            f"{fmt(s['acc_llm']):>9}{fmt(s['acc_phobert_on_llm_cells']):>12}"
        )
        for r in idx:
            ans = resps[r]["answers"]
            llm_label, llm_conf = ans.get(a, (None, None)) if ans else (None, None)
            c = cells[r][a]
            detail.append(
                {
                    "review_id": val["review_id"][r],
                    "aspect": a,
                    "gold": int(labels[r, i]),
                    "phobert": c["phobert_label"],
                    "phobert_conf": round(c["confidence"], 6),
                    "llm": llm_label,
                    "llm_confidence": llm_conf,
                    "source": c["source"],
                    "reason": c["reason"],
                }
            )

    # (e) chất lượng món, vùng xác suất PhoBERT trong [0,65; ngưỡng config)
    k = ASPECTS.index("chat_luong_mon")
    conf = probs[:, k].max(axis=1)
    band = [
        r
        for r in range(len(val))
        if ALT_THRESHOLD - EPS <= conf[r] < thresholds["chat_luong_mon"] - EPS
    ]
    used = [r for r in band if cells[r]["chat_luong_mon"]["source"] == "llm"]
    e = {
        "n": len(band),
        "llm_used": len(used),
        "acc_llm": acc([hyb[r, k] for r in used], [labels[r, k] for r in used]),
        "acc_phobert": acc([pho[r, k] for r in used], [labels[r, k] for r in used]),
    }
    summary["cqm_band"] = e
    print(
        f"\n(e) Chất lượng món, vùng [{ALT_THRESHOLD}; {thresholds['chat_luong_mon']}): "
        f"{e['n']} ô, LLM nhận {e['llm_used']}, acc LLM {fmt(e['acc_llm'])}, "
        f"acc PhoBERT cùng ô {fmt(e['acc_phobert'])}"
    )

    entries = [r for r in resps.values() if r.get("latency_ms") is not None]
    lat = [r["latency_ms"] for r in entries if r["error"] is None]
    f = {
        "reviews_asked": len(resps),
        # số review phải gọi LLM nếu ngưỡng chất lượng món là 0,65 (để so chi phí)
        "reviews_asked_alt": sum(
            1 for i in range(len(val)) if hybrid.uncertain_aspects(probs[i], alt)
        ),
        "new_calls": new_calls,
        "errors_this_run": sum(1 for r in resps.values() if r["error"]),
        # token tính cả lần trả về nhưng parse hỏng (bad_json), vì vẫn tốn tiền
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in resps.values()),
        "completion_tokens": sum(
            r.get("completion_tokens") or 0 for r in resps.values()
        ),
        "latency_ms_mean": float(np.mean(lat)) if lat else None,
        "latency_ms_max": max(lat) if lat else None,
    }
    summary["llm"] = f
    print(
        f"(f) {f['reviews_asked']} review có ô dưới ngưỡng (ngưỡng món 0,65: "
        f"{f['reviews_asked_alt']}), gọi mới {f['new_calls']} lần, "
        f"lỗi {f['errors_this_run']}, token vào {f['prompt_tokens']} ra {f['completion_tokens']}, "
        f"độ trễ TB {fmt(f['latency_ms_mean'])} ms, max {f['latency_ms_max']} ms"
    )

    out = model_dir / "hybrid_val.json"
    out.write_text(
        json.dumps({"summary": summary, "cells": detail}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nĐã ghi {out}")


if __name__ == "__main__":
    main()
