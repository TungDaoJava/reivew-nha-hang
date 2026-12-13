"""Backend demo ABSA: phân tích review bằng PhoBERT + LLM (src/hybrid.py), lưu kết quả vào SQLite.

DB nằm trong bộ nhớ, nạp từ data/db/seed.sql khi khởi động (nếu có); nút "Xuất seed.sql" ghi toàn bộ
DB hiện tại ra file đó. Khi xuất, review trùng với review Google trong data/raw/google_review/ bị bỏ
(review Google không được đưa lên git). Cấu hình LLM lấy từ .env (xem .env.example).

Endpoint:
    POST /api/analyze      {"text": "..."} -> phân tích, lưu và trả về kết quả
    GET  /api/results      ?limit=50 -> các kết quả gần đây
    GET  /api/review-queue ?limit=50 -> các kết quả có ô cần kiểm duyệt
    POST /api/export       ghi data/db/seed.sql
Nếu có app/frontend/dist (npm run build) thì phục vụ luôn giao diện ở "/".

Chạy từ thư mục gốc của repo (cần Java, models/vncorenlp, models/phobert-vg-lr3e5-b16):
    python app/backend/main.py
Các endpoint là async def để JVM, torch và sqlite luôn chạy tuần tự trên một luồng; chỉ chạy 1 worker.
"""

import logging
import os
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import hybrid  # noqa: E402
import llm  # noqa: E402
from clean_data import clean_text, dup_key  # noqa: E402

ASPECTS = llm.ASPECTS
LABEL_CODES = llm.LABEL_CODES
SEED_PATH = ROOT / "data" / "db" / "seed.sql"
GOOGLE_DIR = ROOT / "data" / "raw" / "google_review"
DIST_DIR = ROOT / "app" / "frontend" / "dist"

# conf luôn là xác suất PhoBERT; source là phobert, llm hoặc review (review: label là gợi ý PhoBERT)
SCHEMA = f"""
CREATE TABLE results (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    {", ".join(f"{a}_label INTEGER" for a in ASPECTS)},
    {", ".join(f"{a}_conf REAL" for a in ASPECTS)},
    {", ".join(f"{a}_source TEXT" for a in ASPECTS)},
    created_at TEXT NOT NULL
);
"""
INSERT_COLUMNS = (
    ["text"]
    + [f"{a}_{k}" for k in ("label", "conf", "source") for a in ASPECTS]
    + ["created_at"]
)
log = logging.getLogger("backend")


def open_db(seed_path=SEED_PATH) -> sqlite3.Connection:
    """DB trong bộ nhớ; có file seed thì nạp, không thì tạo bảng rỗng."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    seed_path = Path(seed_path)
    if seed_path.is_file():
        conn.executescript(seed_path.read_text(encoding="utf-8"))
    else:
        conn.executescript(SCHEMA)
    return conn


def insert_result(conn: sqlite3.Connection, text: str, cells: dict) -> int:
    """Lưu một review cùng kết quả 4 khía cạnh (cells như hybrid.combine trả về), trả về id."""
    values = (
        [text]
        + [cells[a]["label"] for a in ASPECTS]
        + [cells[a]["confidence"] for a in ASPECTS]
        + [cells[a]["source"] for a in ASPECTS]
        + [datetime.now(timezone.utc).isoformat(timespec="seconds")]
    )
    cur = conn.execute(
        f"INSERT INTO results ({', '.join(INSERT_COLUMNS)}) VALUES ({', '.join('?' * len(values))})",
        values,
    )
    conn.commit()
    return cur.lastrowid


def row_to_dict(row: sqlite3.Row) -> dict:
    aspects = {
        a: {
            "label": LABEL_CODES[row[f"{a}_label"]],
            "source": row[f"{a}_source"],
            "confidence": row[f"{a}_conf"],
        }
        for a in ASPECTS
    }
    return {
        "id": row["id"],
        "text": row["text"],
        "created_at": row["created_at"],
        "needs_review": any(v["source"] == "review" for v in aspects.values()),
        "aspects": aspects,
    }


def list_results(conn: sqlite3.Connection, limit=50, only_review=False) -> list[dict]:
    where = (
        " WHERE " + " OR ".join(f"{a}_source = 'review'" for a in ASPECTS)
        if only_review
        else ""
    )
    rows = conn.execute(
        f"SELECT * FROM results{where} ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [row_to_dict(r) for r in rows]


def google_keys(directory=GOOGLE_DIR) -> tuple[set, bool]:
    """Khoá so sánh trùng (dup_key của clean_text) của mọi review Google; cờ False nếu không có dữ liệu."""
    files = sorted(Path(directory).glob("*.csv")) if Path(directory).is_dir() else []
    keys = set()
    for f in files:
        df = pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False)
        keys.update(dup_key(clean_text(t)) for t in df["text"] if str(t).strip())
    return keys, bool(files)


def export_sql(conn, path, skip_keys, checked=True) -> dict:
    """Ghi DB ra file .sql (CREATE TABLE + INSERT), bỏ các dòng có text trùng review Google.

    Ghi vào file tạm cùng thư mục rồi đổi tên, nên file cũ không bị hỏng nếu giữa chừng có lỗi.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = sqlite3.connect(":memory:")
    tmp.executescript(SCHEMA)
    written = skipped = 0
    for row in conn.execute("SELECT * FROM results ORDER BY id"):
        if dup_key(clean_text(row["text"])) in skip_keys:
            skipped += 1
            continue
        tmp.execute(
            f"INSERT INTO results VALUES ({', '.join('?' * len(row))})", tuple(row)
        )
        written += 1
    tmp.commit()
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text("\n".join(tmp.iterdump()) + "\n", encoding="utf-8")
    tmp.close()
    os.replace(tmp_path, path)
    return {"written": written, "skipped_google": skipped, "checked": checked}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    llm.load_env()
    from predict import (
        Predictor,
    )  # nạp torch và transformers ở đây, không phải lúc import file

    log.info("Nạp model PhoBERT ...")
    app.state.predictor = Predictor()
    app.state.predictor.predict(
        "Khởi động"
    )  # làm nóng: bật JVM tách từ và chạy thử model
    app.state.config = hybrid.load_config()
    hybrid.check_config(app.state.config, app.state.predictor)
    app.state.conn = open_db()
    app.state.google_keys, app.state.google_checked = google_keys()
    if not os.environ.get("LLM_API_KEY", "").strip():
        log.warning(
            "Chưa có LLM_API_KEY: ô PhoBERT chưa chắc sẽ chuyển sang kiểm duyệt"
        )
    if not app.state.google_checked:
        log.warning(
            "Không thấy %s: khi xuất seed.sql không lọc được review Google", GOOGLE_DIR
        )
    log.info(
        "Sẵn sàng, DB có %d dòng",
        app.state.conn.execute("SELECT COUNT(*) FROM results").fetchone()[0],
    )
    yield


app = FastAPI(title="ABSA review nhà hàng", lifespan=lifespan)


class AnalyzeIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


@app.post("/api/analyze")
async def analyze(body: AnalyzeIn, request: Request):
    st = request.app.state
    text = body.text.strip()
    if not clean_text(text):
        raise HTTPException(400, "Review rỗng sau khi làm sạch")
    result = hybrid.analyze(text, st.predictor, st.config)
    result_id = insert_result(st.conn, text, result["aspects"])
    row = st.conn.execute("SELECT * FROM results WHERE id = ?", (result_id,)).fetchone()
    out = row_to_dict(row)
    for a, cell in result[
        "aspects"
    ].items():  # thông tin chỉ có lúc phân tích, không lưu DB
        out["aspects"][a]["reason"] = cell["reason"]
        out["aspects"][a]["phobert_label"] = LABEL_CODES[cell["phobert_label"]]
        out["aspects"][a]["llm_confidence"] = cell["llm_confidence"]
    out["llm"] = result["llm"]
    return out


@app.get("/api/results")
async def results(request: Request, limit: int = Query(50, ge=1, le=500)):
    return list_results(request.app.state.conn, limit)


@app.get("/api/review-queue")
async def review_queue(request: Request, limit: int = Query(50, ge=1, le=500)):
    return list_results(request.app.state.conn, limit, only_review=True)


@app.post("/api/export")
async def export(request: Request):
    st = request.app.state
    return export_sql(st.conn, SEED_PATH, st.google_keys, st.google_checked)


# phải đặt sau các route API để "/" không nuốt /api
if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8080)
