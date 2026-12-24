"""Test phần lõi của hệ thống kết hợp: parse_response, combine, load_env.

Không nạp model, không gọi mạng. Chạy từ thư mục gốc của repo:
    python -m unittest tests.test_core
"""

import os
import sys
import tempfile
import unicodedata
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app" / "backend"))

import main as backend  # noqa: E402
from data_prep.clean_data import clean_text, dup_key  # noqa: E402
from evaluation import evaluate_test as et  # noqa: E402
from llm_hybrid import hybrid, llm  # noqa: E402

THRESHOLDS = {"khong_gian": 0.5, "gia": 0.5, "chat_luong_mon": 0.8, "phuc_vu": 0.5}
ASPECTS = llm.ASPECTS


def make_probs(maxes):
    """Xác suất [4, 4]: khía cạnh i có nhãn 1 với xác suất maxes[i], phần còn lại chia đều."""
    probs = np.zeros((4, 4))
    for i, m in enumerate(maxes):
        probs[i] = (1 - m) / 3
        probs[i, 1] = m
    return probs


def fake_ask(answers=None, error=None):
    """ask giả: ghi lại các lần gọi vào .calls."""

    def ask(text, aspects):
        ask.calls.append((text, list(aspects)))
        return {
            "answers": answers,
            "error": error,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "latency_ms": 7,
            "model": "m",
            "raw": "x",
        }

    ask.calls = []
    return ask


class ParseResponseTest(unittest.TestCase):
    asked = ["chat_luong_mon", "phuc_vu"]
    good = '{"chat_luong_mon": {"label": "tieu_cuc", "confidence": "high"}, "phuc_vu": {"label": "tich_cuc", "confidence": "medium"}}'

    def test_clean(self):
        got = llm.parse_response(self.good, self.asked)
        self.assertEqual(got, {"chat_luong_mon": (3, "high"), "phuc_vu": (1, "medium")})

    def test_fence_and_extra_text(self):
        got = llm.parse_response(
            f"Đây là kết quả:\n```json\n{self.good}\n```\nHết.", self.asked
        )
        self.assertEqual(got["chat_luong_mon"], (3, "high"))

    def test_broken_json(self):
        self.assertIsNone(llm.parse_response('{"chat_luong_mon": {"label"', self.asked))
        self.assertIsNone(llm.parse_response("không có json", self.asked))
        self.assertIsNone(llm.parse_response("[1, 2]", self.asked))
        self.assertIsNone(llm.parse_response(None, self.asked))

    def test_unknown_label(self):
        text = '{"chat_luong_mon": {"label": "tot", "confidence": "high"}, "phuc_vu": {"label": "tich_cuc", "confidence": "chac"}}'
        got = llm.parse_response(text, self.asked)
        self.assertEqual(got, {"chat_luong_mon": (None, "high"), "phuc_vu": (1, None)})

    def test_missing_and_unasked_aspect(self):
        text = '{"chat_luong_mon": {"label": "trung_tinh", "confidence": "low"}, "gia": {"label": "tich_cuc", "confidence": "high"}}'
        got = llm.parse_response(text, self.asked)
        self.assertEqual(got, {"chat_luong_mon": (2, "low")})  # phục vụ vắng mặt
        self.assertNotIn("gia", got)

    def test_present_but_invalid_item(self):
        text = '{"chat_luong_mon": "tieu_cuc", "phuc_vu": {"label": "x", "confidence": "y"}}'
        got = llm.parse_response(text, self.asked)
        self.assertEqual(got, {"chat_luong_mon": (None, None), "phuc_vu": (None, None)})

    def test_uppercase(self):
        text = '{"phuc_vu": {"label": " TICH_CUC ", "confidence": "HIGH"}}'
        self.assertEqual(
            llm.parse_response(text, ["phuc_vu"]), {"phuc_vu": (1, "high")}
        )


class CombineTest(unittest.TestCase):
    def test_all_sure_no_call(self):
        ask = fake_ask()
        out = hybrid.combine("x", make_probs([0.9, 0.9, 0.9, 0.9]), THRESHOLDS, ask)
        self.assertEqual(ask.calls, [])
        self.assertIsNone(out["llm"])
        self.assertFalse(out["needs_review"])
        self.assertTrue(all(c["source"] == "phobert" for c in out["aspects"].values()))
        self.assertAlmostEqual(out["aspects"]["gia"]["confidence"], 0.9)

    def test_only_uncertain_sent(self):
        # chất lượng món 0,7 < 0,8 và giá 0,4 < 0,5 là chưa chắc
        ask = fake_ask({"gia": (3, "high"), "chat_luong_mon": (2, "medium")})
        out = hybrid.combine("x", make_probs([0.9, 0.4, 0.7, 0.9]), THRESHOLDS, ask)
        self.assertEqual(ask.calls, [("x", ["gia", "chat_luong_mon"])])
        self.assertEqual(out["llm"]["aspects"], ["gia", "chat_luong_mon"])
        self.assertEqual(out["llm"]["prompt_tokens"], 10)
        self.assertNotIn("raw", out["llm"])

    def test_threshold_boundary_is_sure(self):
        ask = fake_ask()
        hybrid.combine("x", make_probs([0.5, 0.5, 0.8, 0.5]), THRESHOLDS, ask)
        self.assertEqual(ask.calls, [])

    def test_high_and_medium_use_llm(self):
        ask = fake_ask({"gia": (3, "high"), "chat_luong_mon": (2, "medium")})
        out = hybrid.combine("x", make_probs([0.9, 0.4, 0.7, 0.9]), THRESHOLDS, ask)
        gia = out["aspects"]["gia"]
        self.assertEqual((gia["label"], gia["source"]), (3, "llm"))
        self.assertEqual(gia["phobert_label"], 1)
        self.assertEqual(gia["llm_confidence"], "high")
        self.assertAlmostEqual(gia["confidence"], 0.4)  # vẫn là xác suất PhoBERT
        self.assertEqual(out["aspects"]["chat_luong_mon"]["label"], 2)
        self.assertEqual(out["aspects"]["khong_gian"]["source"], "phobert")
        self.assertFalse(out["needs_review"])

    def test_low_confidence_goes_to_review(self):
        ask = fake_ask({"gia": (3, "low")})
        out = hybrid.combine("x", make_probs([0.9, 0.4, 0.9, 0.9]), THRESHOLDS, ask)
        gia = out["aspects"]["gia"]
        self.assertEqual(
            (gia["label"], gia["source"], gia["reason"]),
            (1, "review", "low_confidence"),
        )
        self.assertTrue(out["needs_review"])

    def test_errors_go_to_review(self):
        probs = make_probs([0.9, 0.4, 0.9, 0.9])
        cases = [
            (fake_ask(error="no_api_key"), "no_api_key"),
            (fake_ask(error="http_500"), "api_error"),
            (fake_ask(error="timed out"), "api_error"),
            (fake_ask(error="bad_json"), "bad_json"),
            (fake_ask({}), "missing"),
            (fake_ask({"gia": (None, None)}), "bad_label"),
            (fake_ask({"gia": (None, "high")}), "bad_label"),
            (fake_ask({"gia": (3, None)}), "low_confidence"),
        ]
        for ask, reason in cases:
            out = hybrid.combine("x", probs, THRESHOLDS, ask)
            gia = out["aspects"]["gia"]
            self.assertEqual((gia["source"], gia["reason"]), ("review", reason))
            self.assertEqual(gia["label"], 1)  # gợi ý PhoBERT
            self.assertTrue(out["needs_review"])


class DbRoundTripTest(unittest.TestCase):
    def cells(self, label, source):
        return {
            a: {"label": label, "confidence": 0.75, "source": source} for a in ASPECTS
        }

    def test_insert_export_reload(self):
        with tempfile.TemporaryDirectory() as d:
            seed = Path(d) / "db" / "seed.sql"
            conn = backend.open_db(seed)  # chưa có seed: DB rỗng
            self.assertEqual(backend.list_results(conn)["items"], [])
            backend.insert_result(
                conn, "Quán A", "Quán ngon, giá ổn", self.cells(1, "phobert")
            )
            backend.insert_result(
                conn, "Quán B", "Review trùng Google", self.cells(3, "review")
            )
            self.assertEqual(backend.list_results(conn, only_review=True)["total"], 1)

            skip = {dup_key(clean_text("review  TRÙNG google"))}
            out = backend.export_sql(conn, seed, skip)
            self.assertEqual(out, {"written": 1, "skipped_google": 1, "checked": True})
            self.assertFalse(seed.with_suffix(".tmp").exists())

            again = backend.open_db(seed)
            rows = backend.list_results(again)["items"]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], backend.list_results(conn)["items"][1])
            self.assertEqual(rows[0]["restaurant"], "Quán A")
            self.assertEqual(rows[0]["text"], "Quán ngon, giá ổn")
            self.assertEqual(rows[0]["aspects"]["gia"]["label"], "tich_cuc")
            self.assertEqual(rows[0]["aspects"]["gia"]["confidence"], 0.75)
            self.assertFalse(rows[0]["needs_review"])

    def test_pagination(self):
        conn = backend.open_db(Path("no_such_seed.sql"))
        for i in range(25):
            backend.insert_result(conn, "Quán", f"review {i}", self.cells(1, "phobert"))
        p1 = backend.list_results(conn)
        self.assertEqual((p1["total"], p1["page"], p1["page_size"]), (25, 1, 10))
        self.assertEqual(p1["items"][0]["text"], "review 24")  # mới nhất trước
        p3 = backend.list_results(conn, page=3)
        self.assertEqual(
            [r["text"] for r in p3["items"]], [f"review {i}" for i in (4, 3, 2, 1, 0)]
        )
        self.assertEqual(backend.list_results(conn, page=4)["items"], [])
        self.assertEqual(len(backend.list_results(conn, 1, 100)["items"]), 25)

    def test_filter_restaurant(self):
        conn = backend.open_db(Path("no_such_seed.sql"))
        names = ["Quán BÚN Bò", "Đồi Sim 100%", "Ốc Bờ_Kè", "Cà Phê"]
        for n in names:
            backend.insert_result(conn, n, "review " + n, self.cells(1, "phobert"))
        backend.insert_result(conn, "Quán BÚN Bò", "cần duyệt", self.cells(2, "review"))

        def found(q, **kw):
            res = backend.list_results(conn, restaurant=q, **kw)
            return sorted({r["restaurant"] for r in res["items"]}), res["total"]

        # không phân biệt hoa thường, kể cả chữ có dấu
        self.assertEqual(found("bún"), (["Quán BÚN Bò"], 2))
        self.assertEqual(found("ỐC bờ"), (["Ốc Bờ_Kè"], 1))
        self.assertEqual(found("đồi"), (["Đồi Sim 100%"], 1))
        self.assertEqual(found("  bún  "), (["Quán BÚN Bò"], 2))  # trim
        self.assertEqual(found("quán bún bò", only_review=True), (["Quán BÚN Bò"], 1))
        # % và _ là ký tự thường, không phải ký tự đại diện
        self.assertEqual(found("%"), (["Đồi Sim 100%"], 1))
        self.assertEqual(found("0%"), (["Đồi Sim 100%"], 1))
        self.assertEqual(found("_"), (["Ốc Bờ_Kè"], 1))
        self.assertEqual(found("b_k"), ([], 0))
        self.assertEqual(found("\\"), ([], 0))
        self.assertEqual(found("không có"), ([], 0))
        self.assertEqual(found(""), (sorted(names), 5))  # rỗng: không lọc
        self.assertEqual(
            backend.list_restaurants(conn)[0], {"name": "Cà Phê", "count": 1}
        )

    def test_filter_and_store_unicode_forms(self):
        conn = backend.open_db(Path("no_such_seed.sql"))
        nfd = unicodedata.normalize("NFD", "Quán Bún Bò")
        nfc = unicodedata.normalize("NFC", "Quán Bún Bò")
        self.assertNotEqual(nfd, nfc)
        backend.insert_result(conn, nfd, "a", self.cells(1, "phobert"))
        backend.insert_result(conn, nfc, "b", self.cells(1, "phobert"))
        # tên NFD được lưu dạng NFC, nên không tách thành hai nhà hàng
        self.assertEqual(backend.list_restaurants(conn), [{"name": nfc, "count": 2}])
        for q in (nfd, "BÚN", unicodedata.normalize("NFD", "bún")):
            self.assertEqual(backend.list_results(conn, restaurant=q)["total"], 2)

    def test_old_seed_without_restaurant(self):
        with tempfile.TemporaryDirectory() as d:
            seed = Path(d) / "seed.sql"
            seed.write_text(
                "CREATE TABLE results (id INTEGER PRIMARY KEY, text TEXT NOT NULL, "
                + ", ".join(f"{a}_label INTEGER" for a in ASPECTS)
                + ", "
                + ", ".join(f"{a}_conf REAL" for a in ASPECTS)
                + ", "
                + ", ".join(f"{a}_source TEXT" for a in ASPECTS)
                + ", created_at TEXT NOT NULL);\n"
                + "INSERT INTO results VALUES (1, 'cũ', 1,1,1,1, .9,.9,.9,.9, "
                + "'phobert','phobert','phobert','phobert', 'x');\n",
                encoding="utf-8",
            )
            conn = backend.open_db(seed)
            self.assertEqual(
                backend.list_results(conn)["items"][0]["restaurant"], "Chưa rõ"
            )
            out = Path(d) / "new.sql"
            backend.export_sql(
                conn, out, set()
            )  # cột restaurant nằm cuối vẫn xuất đúng
            row = backend.list_results(backend.open_db(out))["items"][0]
            self.assertEqual((row["restaurant"], row["text"]), ("Chưa rõ", "cũ"))


class LoadEnvTest(unittest.TestCase):
    def test_load_env(self):
        keys = ["ABSA_T_NEW", "ABSA_T_OLD", "ABSA_T_QUOTED"]
        for k in keys:
            os.environ.pop(k, None)
        os.environ["ABSA_T_OLD"] = "giữ nguyên"
        try:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / ".env"
                path.write_text(
                    '# ghi chú\n\nABSA_T_NEW=abc\nABSA_T_OLD=bị bỏ qua\nABSA_T_QUOTED="a b"\nrác không có dấu bằng\n',
                    encoding="utf-8",
                )
                llm.load_env(path)
                llm.load_env(Path(d) / "khong_co")  # không có file thì bỏ qua
            self.assertEqual(os.environ["ABSA_T_NEW"], "abc")
            self.assertEqual(os.environ["ABSA_T_OLD"], "giữ nguyên")
            self.assertEqual(os.environ["ABSA_T_QUOTED"], "a b")
        finally:
            for k in keys:
                os.environ.pop(k, None)


def resp(answers=None, error=None, tin=100, tout=10, lat=1000):
    """Phản hồi LLM giả cho evaluate_test."""
    return {
        "answers": answers,
        "error": error,
        "prompt_tokens": tin,
        "completion_tokens": tout,
        "latency_ms": lat,
        "model": "m",
    }


class MacroF1Test(unittest.TestCase):
    def test_minus_one_is_wrong_not_a_class(self):
        # mỗi cột (khía cạnh) có đủ 4 nhãn, mỗi nhãn một lần
        gold = np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]])
        self.assertEqual(et.macro_f1(gold, gold)[0], 1.0)
        pred = gold.copy()
        pred[0] = -1  # review đầu: cả 4 khía cạnh không có nhãn
        score, per = et.macro_f1(pred, gold)
        # -1 không thành lớp thứ 5, chỉ làm một nhãn mất recall: F1 của nhãn đó 0, còn lại 1
        self.assertAlmostEqual(score, 0.75)
        self.assertEqual(per, dict.fromkeys(ASPECTS, 0.75))


class LlmOnlyAndHybridTest(unittest.TestCase):
    ok = {
        "khong_gian": (1, "high"),
        "gia": (0, "low"),
        "chat_luong_mon": (3, "medium"),
        "phuc_vu": (2, "high"),
    }

    def test_llm_only_labels(self):
        replies = [
            resp(self.ok),
            resp(None, "http_500"),
            resp({"khong_gian": (1, "high"), "gia": (None, "high")}),  # thiếu, nhãn lạ
            resp(None, "bad_json"),
        ]
        labels, reasons, resps = et.llm_only(4, lambda i, aspects: replies[i])
        self.assertEqual(labels[0].tolist(), [1, 0, 3, 2])  # low vẫn nhận
        self.assertEqual(labels[1].tolist(), [-1] * 4)
        self.assertEqual(labels[2].tolist(), [1, -1, -1, -1])
        self.assertEqual(reasons[0], dict.fromkeys(ASPECTS))
        self.assertEqual(reasons[1]["gia"], "api_error")
        self.assertEqual(reasons[2]["gia"], "bad_label")
        self.assertEqual(reasons[2]["phuc_vu"], "missing")
        self.assertEqual(reasons[3]["gia"], "bad_json")
        self.assertEqual(len(resps), 4)

    def test_hybrid_run_asks_only_uncertain(self):
        probs = np.stack(
            [make_probs([0.9, 0.9, 0.9, 0.9]), make_probs([0.9, 0.4, 0.5, 0.9])]
        )
        asked = []

        def ask_fn(i, aspects):
            asked.append((i, list(aspects)))
            return resp({"gia": (3, "high"), "chat_luong_mon": (2, "low")})

        labels, cells = et.hybrid_run(["a", "b"], probs, THRESHOLDS, ask_fn)
        self.assertEqual(asked, [(1, ["gia", "chat_luong_mon"])])
        self.assertEqual(labels[0].tolist(), [1, 1, 1, 1])  # toàn PhoBERT
        self.assertEqual(cells[1]["gia"]["source"], "llm")
        self.assertEqual(labels[1, 1], 3)
        # món: LLM low -> cần kiểm duyệt, nhãn là nhãn PhoBERT (1)
        self.assertEqual(cells[1]["chat_luong_mon"]["source"], "review")
        self.assertEqual(labels[1, 2], 1)

    def test_ops_stats(self):
        rs = [resp(self.ok, lat=l) for l in range(100, 2100, 100)]
        rs.append(resp(None, "http_500", tin=None, tout=None, lat=9))
        s = et.ops_stats(rs, 40, price_in=1.0, price_out=2.0)
        self.assertEqual((s["calls"], s["failed_calls"]), (21, 1))
        self.assertEqual(s["prompt_tokens"], 2000)
        self.assertAlmostEqual(s["prompt_tokens_per_review"], 50)
        self.assertAlmostEqual(s["latency_ms_mean"], 1050)
        self.assertAlmostEqual(s["latency_ms_p95"], 1905)
        self.assertAlmostEqual(s["cost_usd"], 2000 / 1e6 + 2 * 200 / 1e6)
        self.assertNotIn("cost_usd", et.ops_stats(rs, 40))


class LockedCacheTest(unittest.TestCase):
    def test_threads_put_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            cache = et.LockedCache(path)
            keys = [et.cache_key("vlsp", f"r{i}", llm.ASPECTS, "m") for i in range(40)]
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(lambda k: cache.put(k, resp({"gia": (1, "high")})), keys))
            again = et.LockedCache(path)
            self.assertEqual(len(again.data), 40)
            self.assertEqual(again.get(keys[3])["answers"], {"gia": (1, "high")})
            self.assertFalse(path.with_suffix(".tmp").exists())
        self.assertTrue(keys[0].startswith(f"{llm.PROMPT_VERSION}|vlsp|r0|"))


if __name__ == "__main__":
    unittest.main()
