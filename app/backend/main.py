"""Backend demo ABSA: phân tích review bằng PhoBERT + LLM (src/llm_hybrid/hybrid.py), lưu kết quả vào SQLite.

DB nằm trong bộ nhớ, nạp từ data/db/seed.sql khi khởi động (nếu có); nút "Xuất seed.sql" ghi toàn bộ
DB hiện tại ra file đó. Khi xuất, review trùng với review Google trong data/raw/google_review/ bị bỏ
(review Google không được đưa lên git). Cấu hình LLM lấy từ .env (xem .env.example).

Endpoint:
    POST /api/analyze      {"restaurant": "...", "text": "..."} -> phân tích, lưu và trả về kết quả
    GET  /api/results      ?page=1&page_size=10&restaurant=... (tên chứa chuỗi) -> {items, total, page, page_size}
    GET  /api/review-queue cùng tham số, chỉ các kết quả có ô cần kiểm duyệt
    GET  /api/restaurants  -> [{name, count}]
    PATCH /api/results/{id} {"aspect": "gia", "label": 1} -> người kiểm duyệt gán nhãn (0 đến 3) cho
                           một ô đang có source "review"; ô đó đổi thành source "nguoi_duyet"
                           (404 không có id, 400 sai khía cạnh hoặc nhãn, 409 ô không còn cần duyệt)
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
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data_prep.clean_data import clean_text, dup_key  # noqa: E402
from llm_hybrid import hybrid, llm  # noqa: E402

ASPECTS = llm.ASPECTS
LABEL_CODES = llm.LABEL_CODES
SEED_PATH = ROOT / "data" / "db" / "seed.sql"
GOOGLE_DIR = ROOT / "data" / "raw" / "google_review"
DIST_DIR = ROOT / "app" / "frontend" / "dist"

# conf luôn là xác suất PhoBERT; source là phobert, llm, review (label là gợi ý PhoBERT, chờ kiểm
# duyệt) hoặc nguoi_duyet (label do người kiểm duyệt gán, conf giữ giá trị cũ)
SCHEMA = f"""
CREATE TABLE results (
    id INTEGER PRIMARY KEY,
    restaurant TEXT NOT NULL,
    text TEXT NOT NULL,
    {", ".join(f"{a}_label INTEGER" for a in ASPECTS)},
    {", ".join(f"{a}_conf REAL" for a in ASPECTS)},
    {", ".join(f"{a}_source TEXT" for a in ASPECTS)},
    created_at TEXT NOT NULL
);
"""
INSERT_COLUMNS = (
    ["restaurant", "text"]
    + [f"{a}_{k}" for k in ("label", "conf", "source") for a in ASPECTS]
    + ["created_at"]
)
log = logging.getLogger("backend")


def nfc(s: str) -> str:
    """Chữ có dấu gõ kiểu tổ hợp (NFD) và dựng sẵn (NFC) phải coi là một."""
    return unicodedata.normalize("NFC", s)


def open_db(seed_path=SEED_PATH) -> sqlite3.Connection:
    """DB trong bộ nhớ; có file seed thì nạp, không thì tạo bảng rỗng."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # LIKE của SQLite chỉ bỏ qua hoa thường với ASCII, nên tự hạ chữ thường để so tiếng Việt có dấu
    conn.create_function(
        "lower_vi", 1, lambda s: nfc(s).lower() if s else s, deterministic=True
    )
    seed_path = Path(seed_path)
    if seed_path.is_file():
        conn.executescript(seed_path.read_text(encoding="utf-8"))
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(results)")]
        if "restaurant" not in cols:  # seed.sql bản cũ chưa có tên nhà hàng
            conn.execute(
                "ALTER TABLE results ADD COLUMN restaurant TEXT NOT NULL DEFAULT 'Chưa rõ'"
            )
    else:
        conn.executescript(SCHEMA)
    return conn


def insert_result(
    conn: sqlite3.Connection, restaurant: str, text: str, cells: dict
) -> int:
    """Lưu một review cùng kết quả 4 khía cạnh (cells như hybrid.combine trả về), trả về id."""
    values = (
        [nfc(restaurant), text]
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
        "restaurant": row["restaurant"],
        "text": row["text"],
        "created_at": row["created_at"],
        "needs_review": any(v["source"] == "review" for v in aspects.values()),
        "aspects": aspects,
    }


def list_results(
    conn: sqlite3.Connection, page=1, page_size=10, only_review=False, restaurant=None
) -> dict:
    """Một trang kết quả (mới nhất trước), page tính từ 1; total là số dòng thỏa bộ lọc."""
    conds, args = [], []
    if only_review:
        conds.append("(" + " OR ".join(f"{a}_source = 'review'" for a in ASPECTS) + ")")
    if (
        restaurant and restaurant.strip()
    ):  # tên chứa chuỗi này, không phân biệt hoa thường
        needle = nfc(restaurant.strip()).lower()
        for ch in ("\\", "%", "_"):
            needle = needle.replace(ch, "\\" + ch)
        conds.append("lower_vi(restaurant) LIKE '%' || ? || '%' ESCAPE '\\'")
        args.append(needle)
    where = " WHERE " + " AND ".join(conds) if conds else ""
    total = conn.execute(f"SELECT COUNT(*) FROM results{where}", args).fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM results{where} ORDER BY id DESC LIMIT ? OFFSET ?",
        [*args, page_size, (page - 1) * page_size],
    ).fetchall()
    return {
        "items": [row_to_dict(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
    }


def review_cell(conn: sqlite3.Connection, result_id: int, aspect, label) -> dict:
    """Người kiểm duyệt gán nhãn cho ô đang chờ duyệt, trả về dòng đã cập nhật.

    Lỗi báo bằng HTTPException: 404 không có id, 400 sai khía cạnh hoặc nhãn, 409 ô không phải "review".
    conf giữ nguyên (vẫn là xác suất PhoBERT cũ).
    """
    row = conn.execute("SELECT * FROM results WHERE id = ?", (result_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"Không có kết quả với id {result_id}")
    if not isinstance(aspect, str) or aspect not in ASPECTS:
        raise HTTPException(400, f"Khía cạnh phải là một trong {', '.join(ASPECTS)}")
    # bool là con của int trong Python nên loại riêng; 1.0 hay "1" cũng không nhận
    if (
        isinstance(label, bool)
        or not isinstance(label, int)
        or not 0 <= label < len(LABEL_CODES)
    ):
        raise HTTPException(
            400, f"Nhãn phải là số nguyên từ 0 đến {len(LABEL_CODES) - 1}"
        )
    # điều kiện source nằm ngay trong UPDATE để không ghi đè nhãn máy đã chắc
    cur = conn.execute(
        f"UPDATE results SET {aspect}_label = ?, {aspect}_source = 'nguoi_duyet' "
        f"WHERE id = ? AND {aspect}_source = 'review'",
        (label, result_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(
            409,
            f"Ô {aspect} đang có nguồn '{row[f'{aspect}_source']}', chỉ sửa được ô 'review'",
        )
    return row_to_dict(
        conn.execute("SELECT * FROM results WHERE id = ?", (result_id,)).fetchone()
    )


def list_restaurants(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT restaurant, COUNT(*) AS n FROM results GROUP BY restaurant ORDER BY restaurant"
    )
    return [{"name": r["restaurant"], "count": r["n"]} for r in rows]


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
    cols = [
        "id"
    ] + INSERT_COLUMNS  # theo tên cột, vì seed cũ có thể xếp cột khác thứ tự
    for row in conn.execute(f"SELECT {', '.join(cols)} FROM results ORDER BY id"):
        if dup_key(clean_text(row["text"])) in skip_keys:
            skipped += 1
            continue
        tmp.execute(
            f"INSERT INTO results ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            tuple(row),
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
    from model.predict import (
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
    restaurant: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    text: str = Field(min_length=1, max_length=5000)


@app.post("/api/analyze")
async def analyze(body: AnalyzeIn, request: Request):
    st = request.app.state
    text = body.text.strip()
    if not clean_text(text):
        raise HTTPException(400, "Review rỗng sau khi làm sạch")
    result = hybrid.analyze(text, st.predictor, st.config)
    result_id = insert_result(st.conn, body.restaurant, text, result["aspects"])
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


class ReviewIn(BaseModel):
    # kiểu Any để sai kiểu hay thiếu trường cũng báo 400 (review_cell kiểm tra), không phải 422
    aspect: Any = None
    label: Any = None


@app.patch("/api/results/{result_id}")
async def review_result(result_id: int, body: ReviewIn, request: Request):
    return review_cell(request.app.state.conn, result_id, body.aspect, body.label)


@app.get("/api/results")
async def results(
    request: Request,
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(10, ge=1, le=100),
    restaurant: str | None = None,
):
    return list_results(request.app.state.conn, page, page_size, restaurant=restaurant)


@app.get("/api/review-queue")
async def review_queue(
    request: Request,
    page: int = Query(1, ge=1, le=1_000_000),
    page_size: int = Query(10, ge=1, le=100),
    restaurant: str | None = None,
):
    return list_results(
        request.app.state.conn, page, page_size, only_review=True, restaurant=restaurant
    )


@app.get("/api/restaurants")
async def restaurants(request: Request):
    return list_restaurants(request.app.state.conn)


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
