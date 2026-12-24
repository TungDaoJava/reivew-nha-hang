"""Đánh giá cuối trên hai tập test (VLSP và Google), chạy đúng MỘT lần với cấu hình đã chốt.

4 cấu hình x 2 tập:
    phobert_v   PhoBERT chỉ train VLSP (models/phobert-v-lr3e5-b16), argmax
    phobert_vg  PhoBERT train VLSP + Google (checkpoint trong src/llm_hybrid/hybrid_config.json), argmax
    llm_all     LLM xử lý toàn bộ: mỗi review một lần gọi hỏi cả 4 khía cạnh, lấy nhãn LLM bất kể
                confidence. Ô không có nhãn hợp lệ (lỗi API, JSON hỏng, thiếu, nhãn lạ) tính là sai
                (nhãn -1, vẫn là một dự đoán sai, không thành lớp riêng) và đếm riêng
    hybrid      hệ thống kết hợp theo src/llm_hybrid/hybrid_config.json (hybrid.combine); ô "review" chấm bằng
                nhãn PhoBERT như src/evaluation/evaluate_hybrid.py và đếm riêng

Đầu vào: data/aspects/vlsp2018_test.csv (cột Review, Review_segmented, 4 nhãn) và
data/raw/google_split/google_test.csv (nhãn, Review_segmented; văn bản gốc gửi LLM lấy từ cột
text_raw của data/raw/google_to_label.csv theo review_id). PhoBERT nhận Review_segmented như lúc
train. Không bao giờ in văn bản review.

Đầu ra:
    reports/test_results.json          số liệu tổng hợp, không có văn bản review
    models/test_eval/predictions_{vlsp,google}.csv   nhãn đúng, nhãn 4 cấu hình, nguồn ô của hybrid,
                                       xác suất PhoBERT cấu hình 2, nhãn LLM (không có văn bản)
    models/test_eval/llm_cache_test_<PROMPT_VERSION>.json   cache câu trả lời LLM (lỗi không cache)

Chống chạy lại: nếu reports/test_results.json đã có thì dừng, trừ khi có --force (chạy lại để hoàn tất
phần LLM bị lỗi, dùng cache). Dừng sớm khi LLM trả 401/403.

Chạy từ thư mục gốc của repo (cần LLM_API_KEY trong .env):
    python src/evaluation/evaluate_test.py [--workers 4] [--price-in USD] [--price-out USD] [--force]
Giá tính theo USD cho 1 triệu token; không có thì chỉ in token.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_hybrid import Cache, macro_f1  # noqa: E402
from llm_hybrid import hybrid, llm  # noqa: E402
from llm_hybrid.hybrid import ASPECTS  # noqa: E402
from model.predict import Predictor, resolve_model_dir  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[2]
VLSP_PATH = ROOT / "data" / "aspects" / "vlsp2018_test.csv"
GOOGLE_PATH = ROOT / "data" / "raw" / "google_split" / "google_test.csv"
TEXT_PATH = ROOT / "data" / "raw" / "google_to_label.csv"
MODEL_V = "models/phobert-v-lr3e5-b16"
OUT_DIR = ROOT / "models" / "test_eval"
RESULT_PATH = ROOT / "reports" / "test_results.json"
CONFIGS = [
    ("phobert_v", "PhoBERT VLSP"),
    ("phobert_vg", "PhoBERT VLSP+Google"),
    ("llm_all", "LLM toàn bộ"),
    ("hybrid", "Kết hợp"),
]
# ô LLM trả low vẫn dùng được ở cấu hình llm_all (bất kể confidence)
USABLE = (None, "low_confidence")
MISSING = {
    "answers": None,
    "error": "api_error",
    "prompt_tokens": None,
    "completion_tokens": None,
    "latency_ms": None,
    "model": None,
}


class LockedCache(Cache):
    """Cache của evaluate_hybrid, thêm khoá để nhiều luồng cùng put (ghi file tạm rồi os.replace)."""

    def __init__(self, path: Path):
        super().__init__(path)
        self.lock = threading.Lock()

    def put(self, key, resp):
        with self.lock:
            super().put(key, resp)


def cache_key(dataset, rid, aspects, model) -> str:
    return f"{llm.PROMPT_VERSION}|{dataset}|{rid}|{','.join(aspects)}|{model}"


def load_vlsp() -> dict:
    df = pd.read_csv(VLSP_PATH, encoding="utf-8-sig", keep_default_na=False)
    need = ["Review", "Review_segmented"] + ASPECTS
    assert all(c in df.columns for c in need), f"vlsp test thiếu cột {need}"
    return _dataset("vlsp", [f"r{i}" for i in range(len(df))], df, df["Review"])


def load_google() -> dict:
    df = pd.read_csv(GOOGLE_PATH, encoding="utf-8-sig", keep_default_na=False)
    need = ["review_id", "Review_segmented"] + ASPECTS
    assert all(c in df.columns for c in need), f"google test thiếu cột {need}"
    raw = pd.read_csv(TEXT_PATH, encoding="utf-8-sig", keep_default_na=False)
    text = dict(zip(raw["review_id"], raw["text_raw"]))
    missing = [r for r in df["review_id"] if not text.get(r, "").strip()]
    assert not missing, f"thiếu text_raw cho {len(missing)} review Google test"
    return _dataset("google", df["review_id"].tolist(), df, df["review_id"].map(text))


def _dataset(name, ids, df, texts) -> dict:
    labels = df[ASPECTS].to_numpy(dtype=int)
    assert ((labels >= 0) & (labels <= 3)).all(), f"{name}: nhãn ngoài 0..3"
    segs = df["Review_segmented"].tolist()
    texts = [str(t) for t in texts]
    assert all(s.strip() for s in segs) and all(t.strip() for t in texts), (
        f"{name}: có review rỗng"
    )
    return {"name": name, "ids": ids, "texts": texts, "segs": segs, "labels": labels}


def run_phobert(pred, segs):
    """Xác suất [N, 4, 4] và thời gian mỗi review (ms) trên CPU, từng review một như lúc phục vụ.

    Chỉ tính thời gian model (token hoá và chạy mạng), không gồm làm sạch và tách từ. Chạy một review
    trước để làm nóng, không tính giờ.
    """
    pred.predict_segmented(segs[:1], batch_size=1)
    t = time.perf_counter()
    probs = pred.predict_segmented(segs, batch_size=1)
    return probs, (time.perf_counter() - t) * 1000 / len(segs)


def llm_only(n, ask_fn):
    """Cấu hình llm_all: nhãn [n, 4] (-1 nếu ô không hợp lệ), lý do từng ô (None nếu hợp lệ), các phản hồi."""
    labels, reasons, resps = np.full((n, 4), -1, dtype=int), [], []
    for i in range(n):
        resp = ask_fn(i, ASPECTS)
        resps.append(resp)
        row = {}
        for k, a in enumerate(ASPECTS):
            r = hybrid._reason(resp["error"], resp["answers"], a)
            if r in USABLE:
                labels[i, k] = resp["answers"][a][0]
                r = None
            row[a] = r
        reasons.append(row)
    return labels, reasons, resps


def hybrid_run(texts, probs, thresholds, ask_fn):
    """Cấu hình hybrid: nhãn [n, 4] và các ô của hybrid.combine. ask_fn(i, aspects) trả về phản hồi LLM."""
    labels, cells = np.zeros((len(texts), 4), dtype=int), []
    for i, text in enumerate(texts):
        out = hybrid.combine(
            text,
            probs[i],
            thresholds,
            ask=lambda _t, aspects, i=i: ask_fn(i, aspects),
        )
        cells.append(out["aspects"])
        labels[i] = [out["aspects"][a]["label"] for a in ASPECTS]
    return labels, cells


def ops_stats(resps, n_reviews, price_in=None, price_out=None) -> dict:
    """Chỉ số vận hành từ các phản hồi LLM (mỗi phần tử một lần gọi)."""
    tin = sum(r.get("prompt_tokens") or 0 for r in resps)
    tout = sum(r.get("completion_tokens") or 0 for r in resps)
    lat = [
        r["latency_ms"]
        for r in resps
        if r.get("latency_ms") is not None and r["error"] is None
    ]
    calls = len(resps)
    s = {
        "calls": calls,
        "calls_per_review": calls / n_reviews,
        "failed_calls": sum(1 for r in resps if r["error"]),
        "prompt_tokens": tin,
        "completion_tokens": tout,
        "prompt_tokens_per_review": tin / n_reviews,
        "completion_tokens_per_review": tout / n_reviews,
        "prompt_tokens_per_call": tin / calls if calls else None,
        "completion_tokens_per_call": tout / calls if calls else None,
        "latency_ms_mean": float(np.mean(lat)) if lat else None,
        "latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
    }
    if price_in is not None and price_out is not None:
        s["cost_usd"] = tin / 1e6 * price_in + tout / 1e6 * price_out
        s["cost_usd_per_review"] = s["cost_usd"] / n_reviews
    return s


def fetch(jobs, cache, workers) -> dict:
    """Gọi LLM song song cho các job (key, text, aspects) chưa có trong cache. Dừng sớm khi 401/403.

    Trả về {key: phản hồi} của các lần gọi mới, kể cả lần lỗi (không vào cache) để còn biết loại lỗi
    và token đã tốn.
    """
    todo = [j for j in jobs if cache.get(j[0]) is None]
    print(f"   {len(jobs)} lần gọi cần có, {len(jobs) - len(todo)} đã có trong cache")
    if not todo:
        return {}
    if not os.environ.get("LLM_API_KEY", "").strip():
        raise SystemExit("Thiếu LLM_API_KEY (đặt trong .env)")
    stop, lock, done = threading.Event(), threading.Lock(), [0]
    fatal, fresh = [], {}

    def work(job):
        key, text, aspects = job
        if stop.is_set():
            return
        resp = llm.ask_llm(text, aspects)
        if resp["error"] is None:
            cache.put(key, resp)
        if resp["error"] in ("http_401", "http_403"):
            fatal.append(resp["error"])
            stop.set()
        with lock:
            fresh[key] = resp
            done[0] += 1
            print(
                f"   gọi LLM {done[0]}/{len(todo)}: {resp['error'] or 'ok'}",
                flush=True,
            )

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    if fatal:
        raise SystemExit(
            f"LLM trả {fatal[0]}: kiểm tra LLM_API_KEY và LLM_BASE_URL. "
            "Kết quả đã gọi được vẫn nằm trong cache."
        )
    return fresh


def git_info():
    """(commit, dirty): dirty là True nếu src/ có thay đổi chưa commit; (None, None) nếu không có git."""
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", *a], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--", "src"))
    except (OSError, subprocess.CalledProcessError):
        return None, None


def pct(x, n) -> str:
    return f"{100 * x / n:.1f}%" if n else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4, help="số luồng gọi LLM")
    ap.add_argument(
        "--price-in", type=float, default=None, help="USD / 1 triệu token vào"
    )
    ap.add_argument(
        "--price-out", type=float, default=None, help="USD / 1 triệu token ra"
    )
    ap.add_argument(
        "--force", action="store_true", help="chạy lại dù đã có test_results.json"
    )
    args = ap.parse_args()
    if RESULT_PATH.exists() and not args.force:
        raise SystemExit(
            f"{RESULT_PATH} đã có: test chỉ chạy một lần. Dùng --force chỉ để hoàn tất phần LLM lỗi."
        )

    llm.load_env()
    model = os.environ.get("LLM_MODEL", "gpt-5.6-luna")  # cùng mặc định với llm.ask_llm
    config = hybrid.load_config()
    thresholds = config["thresholds"]
    pred_vg = Predictor(config["checkpoint"])
    warns = hybrid.check_config(config, pred_vg)
    if warns:
        raise SystemExit("Cấu hình không khớp, dừng: " + "; ".join(warns))
    dir_v = resolve_model_dir(MODEL_V)
    calibrated_v = (dir_v / "calibration.json").exists()
    pred_v = Predictor(dir_v, calibrated=calibrated_v)
    print(
        f"Model 1 {dir_v.name}: {'có' if calibrated_v else 'không có'} calibration.json; "
        f"model 2 {pred_vg.model_dir.name}; prompt {llm.PROMPT_VERSION}; LLM {model}"
    )
    commit, dirty = git_info()
    if dirty:
        print("Cảnh báo: src/ có thay đổi chưa commit, commit sẽ không khớp mã đã chạy")

    data = [load_vlsp(), load_google()]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = LockedCache(OUT_DIR / f"llm_cache_test_{llm.PROMPT_VERSION}.json")

    print("[1] PhoBERT trên CPU:")
    phobert_ms = {"phobert_v": {}, "phobert_vg": {}}
    for d in data:
        d["p_v"], phobert_ms["phobert_v"][d["name"]] = run_phobert(pred_v, d["segs"])
        d["p_vg"], phobert_ms["phobert_vg"][d["name"]] = run_phobert(pred_vg, d["segs"])
        print(
            f"   {d['name']}: {len(d['segs'])} review, "
            f"{phobert_ms['phobert_v'][d['name']]:.0f} / {phobert_ms['phobert_vg'][d['name']]:.0f} ms mỗi review"
        )
        d["keys"] = lambda i, aspects, d=d: cache_key(
            d["name"], d["ids"][i], aspects, model
        )

    print("[2] Hỏi LLM:")
    jobs = {}
    for d in data:
        for i in range(len(d["ids"])):
            asked = hybrid.uncertain_aspects(d["p_vg"][i], thresholds)
            for aspects in (ASPECTS, asked):
                if aspects:
                    key = d["keys"](i, aspects)
                    jobs.setdefault(key, (key, d["texts"][i], list(aspects)))
    fresh = fetch(list(jobs.values()), cache, args.workers)

    results = {"macro_f1": {}, "macro_f1_by_aspect": {}, "ops": {}, "invalid_cells": {}}
    for d in data:
        n, name, gold = len(d["ids"]), d["name"], d["labels"]

        def ask_fn(i, aspects, d=d):
            key = d["keys"](i, aspects)
            resp = cache.get(key) or fresh.get(key)  # lần lỗi chỉ có trong fresh
            return resp if resp is not None else dict(MISSING)

        lab_llm, reasons, resps_all = llm_only(n, ask_fn)
        lab_hyb, cells = hybrid_run(d["texts"], d["p_vg"], thresholds, ask_fn)
        preds = {
            "phobert_v": d["p_v"].argmax(axis=2),
            "phobert_vg": d["p_vg"].argmax(axis=2),
            "llm_all": lab_llm,
            "hybrid": lab_hyb,
        }
        f1s = {c: macro_f1(p, gold) for c, p in preds.items()}
        results["macro_f1"][name] = {c: f[0] for c, f in f1s.items()}
        results["macro_f1_by_aspect"][name] = {c: f[1] for c, f in f1s.items()}

        # llm_all: ô không hợp lệ theo lý do; hybrid: ô chuyển LLM, ô cần kiểm duyệt theo lý do
        bad = {}
        for row in reasons:
            for r in row.values():
                if r:
                    bad[r] = bad.get(r, 0) + 1
        asked_cells = review_cells = llm_cells = 0
        review_reasons, resps_hyb = {}, []
        for i, row in enumerate(cells):
            asked = hybrid.uncertain_aspects(d["p_vg"][i], thresholds)
            if asked:
                resps_hyb.append(ask_fn(i, asked))
            for c in row.values():
                asked_cells += c["source"] != "phobert"
                llm_cells += c["source"] == "llm"
                if c["source"] == "review":
                    review_cells += 1
                    review_reasons[c["reason"]] = review_reasons.get(c["reason"], 0) + 1
        total = n * 4
        results["invalid_cells"][name] = {
            "llm_all": bad,
            "llm_all_n": sum(bad.values()),
        }
        results["ops"][name] = {
            "llm_all": ops_stats(resps_all, n, args.price_in, args.price_out),
            "hybrid": {
                **ops_stats(resps_hyb, n, args.price_in, args.price_out),
                "cells": total,
                "cells_to_llm": asked_cells,
                "cells_llm_used": llm_cells,
                "cells_review": review_cells,
                "review_reasons": review_reasons,
            },
            "phobert_ms_per_review": {
                c: phobert_ms[c][name] for c in ("phobert_v", "phobert_vg")
            },
        }

        # file dự đoán để phân tích lỗi: không có văn bản
        out = {"id": d["ids"]}
        for k, a in enumerate(ASPECTS):
            out[f"gold_{a}"] = gold[:, k]
            for c, p in preds.items():
                out[f"{c}_{a}"] = p[:, k]
            out[f"hybrid_src_{a}"] = [row[a]["source"] for row in cells]
            out[f"hybrid_reason_{a}"] = [row[a]["reason"] or "" for row in cells]
            for j in range(4):
                out[f"vg_prob_{a}_{j}"] = d["p_vg"][:, k, j].round(5)
        pd.DataFrame(out).to_csv(
            OUT_DIR / f"predictions_{name}.csv", index=False, encoding="utf-8-sig"
        )

    print_report(data, results, args)
    results["meta"] = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "src_dirty": dirty,
        "prompt_version": llm.PROMPT_VERSION,
        "llm_model": model,
        "hybrid_config": config,
        "workers": args.workers,
        "price_usd_per_million": {"in": args.price_in, "out": args.price_out},
        "n_reviews": {d["name"]: len(d["ids"]) for d in data},
    }
    RESULT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(f"\nĐã ghi {RESULT_PATH} và {OUT_DIR}/predictions_*.csv")


def print_report(data, results, args) -> None:
    names = [d["name"] for d in data]
    print("\n(a) Macro-F1 trung bình 4 khía cạnh:")
    print(f"{'':<22}" + "".join(f"{n:>9}" for n in names))
    for c, title in CONFIGS:
        print(
            f"{title:<22}"
            + "".join(f"{results['macro_f1'][n][c]:>9.4f}" for n in names)
        )
    for n in names:
        print(f"\n(b) Từng khía cạnh, tập {n}:")
        print(f"{'':<22}" + "".join(f"{a:>16}" for a in ASPECTS))
        for c, title in CONFIGS:
            per = results["macro_f1_by_aspect"][n][c]
            print(f"{title:<22}" + "".join(f"{per[a]:>16.4f}" for a in ASPECTS))
    print("\n(c) Chỉ số vận hành:")
    for d in data:
        n, name = len(d["ids"]), d["name"]
        ops, bad = results["ops"][name], results["invalid_cells"][name]
        h, a = ops["hybrid"], ops["llm_all"]
        print(f"- {name} ({n} review, {4 * n} ô)")
        print(
            f"  LLM toàn bộ: {a['calls']} lần gọi, lỗi {a['failed_calls']}, ô không hợp lệ "
            f"{bad['llm_all_n']} {bad['llm_all']}"
        )
        print(
            f"  Kết hợp: {pct(h['cells_to_llm'], h['cells'])} ô chuyển LLM, "
            f"{pct(h['cells_review'], h['cells'])} ô cần kiểm duyệt {h['review_reasons']}, "
            f"{h['calls']} lần gọi, lỗi {h['failed_calls']}"
        )
        for title, s in (("LLM toàn bộ", a), ("Kết hợp", h)):
            lat = (
                f"{s['latency_ms_mean']:.0f} ms (p95 {s['latency_ms_p95']:.0f})"
                if s["latency_ms_mean"] is not None
                else "n/a"
            )
            cost = f", chi phí {s['cost_usd']:.4f} USD" if "cost_usd" in s else ""
            print(
                f"  {title}: token vào/ra mỗi review {s['prompt_tokens_per_review']:.0f}/"
                f"{s['completion_tokens_per_review']:.0f}, mỗi lần gọi "
                f"{s['prompt_tokens_per_call'] or 0:.0f}/{s['completion_tokens_per_call'] or 0:.0f}, "
                f"độ trễ mỗi lần gọi {lat} (chạy {args.workers} luồng song song){cost}"
            )
        ms = ops["phobert_ms_per_review"]
        print(
            f"  PhoBERT CPU mỗi review: VLSP {ms['phobert_v']:.0f} ms, VLSP+Google {ms['phobert_vg']:.0f} ms"
        )


if __name__ == "__main__":
    main()
