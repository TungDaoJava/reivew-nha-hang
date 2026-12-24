"""Dựng lại data/db/seed.sql: chạy hệ thống thật (PhoBERT + LLM) trên các review demo tự viết.

    .venv/Scripts/python.exe scripts/build_seed.py

Tên nhà hàng đều hư cấu. Review do người viết tay, nhãn do hệ thống sinh ra (ô dưới ngưỡng sẽ gọi
LLM thật, cần LLM_API_KEY trong .env). Ghi đè data/db/seed.sql, vẫn lọc review trùng review Google
như nút "Xuất seed.sql". Cần Java, models/vncorenlp, checkpoint của demo.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app" / "backend"))
import main as backend  # noqa: E402
from llm_hybrid import hybrid, llm  # noqa: E402

BUN = "Bún Bò Nhà Lá"
NUONG = "Nướng Than Đồi Sim"
CAFE = "Cà Phê Hiên Nắng"
COM = "Cơm Tấm Bếp Sáu"
OC = "Ốc Bờ Kè"

REVIEWS = [
    # 4 review đầu là của seed cũ
    (
        BUN,
        "Quán rộng rãi, máy lạnh mát, nhưng nhân viên phục vụ hơi chậm và bún bò thì bình thường.",
    ),
    (NUONG, "Giá hợp lý, phần ăn nhiều, nước chấm đậm đà. Sẽ quay lại."),
    (
        OC,
        "Tối thứ bảy đông kín người, phải chờ gần nửa tiếng mới có bàn. Món lên nhanh, vị tạm ổn.",
    ),
    (CAFE, "Cà phê hơi nhạt, chỗ ngồi chật và ồn, giá thì mắc so với chất lượng."),
    (
        BUN,
        "Nước dùng ngọt thanh từ xương, thịt bò mềm, ăn xong thấy ấm bụng. Chủ quán còn hỏi thăm khách rất thân thiện.",
    ),
    (
        BUN,
        "Đi sáng chủ nhật mà bàn ghế chưa lau, sàn nhớt dầu. Tô bún thì cũng được nhưng ngồi ăn không thoải mái chút nào.",
    ),
    (
        BUN,
        "Bún bò ngon thì ngon, mà đợi hơn 25 phút mới có tô đầu tiên, hỏi nhân viên thì cứ bảo sắp có rồi.",
    ),
    (
        BUN,
        "Phục vụ nhanh thật, nhanh đến mức tô bún chưa kịp nguội đã bị dọn mất khi mình còn ăn dở. Chắc họ sợ khách ngồi lâu.",
    ),
    (
        NUONG,
        "Thịt ba chỉ nướng thơm mùi than, ướp vừa miệng, nhân viên canh bếp giúp nên không bị cháy. Cả nhóm sáu người ăn no nê, tính tiền chưa tới hai trăm mỗi người, rẻ hơn mình tưởng.",
    ),
    (
        NUONG,
        "Quán nướng mà khói mù mịt, về nhà quần áo ám mùi cả ngày. Hút mùi kiểu gì mà ngồi ba mươi phút là cay mắt.",
    ),
    (
        NUONG,
        "Món nướng ngon, sốt chấm đậm vị. Có điều gọi thêm nước lần thứ ba vẫn chưa thấy ai mang ra, phải tự đi lấy.",
    ),
    (
        NUONG,
        "Giá nhìn thì mềm, nhưng phần thịt bé tí, gọi thêm mãi mới đủ no, tính ra đắt hơn chỗ khác.",
    ),
    (
        CAFE,
        "Ngồi ở góc cửa sổ nhìn ra hàng cây rất chill, nhạc nhẹ, wifi mạnh nên làm việc cả buổi chiều rất ổn.",
    ),
    (
        CAFE,
        "Cà phê muối uống ngọt béo vừa phải, thơm, bạn pha chế còn gợi ý đổi ít đường cho mình.",
    ),
    (
        CAFE,
        "Gọi ly latte mà nhận được ly nước nâu nhạt nhẽo, nhân viên bê ra mặt mày cau có. Khen quán đẹp thôi.",
    ),
    (
        CAFE,
        "Công nhận quán yên tĩnh ghê, yên tĩnh đến mức gọi hoài không ai ra order. Chắc họ muốn khách ngồi thiền.",
    ),
    (
        COM,
        "Sườn nướng mềm, mỡ hành thơm, miếng chả trứng dày. Phần cơm hơi nhiều với mình nhưng chủ quán sẵn lòng bớt cơm.",
    ),
    (
        COM,
        "Cơm tấm 45 nghìn một dĩa đầy đủ sườn bì chả, ở khu này thì quá hợp lý.",
    ),
    (
        COM,
        "Sườn khô cứng như đế giày, bì thì nhạt, nước mắm pha loãng. Lần đầu mà cũng là lần cuối.",
    ),
    (
        COM,
        "Quán chật, chỉ khoảng sáu cái bàn, trưa phải ngồi chung với người lạ, quạt thì ì ạch. Nhưng nhân viên vui tính và dọn món nhanh.",
    ),
    (
        OC,
        "Ốc hương xào bơ tỏi thơm lừng, ốc tươi, không có mùi bùn. Chấm với muối ớt xanh thì hết sảy.",
    ),
    (
        OC,
        "Ngồi sát bờ kè gió mát, tối có đèn dây lung linh, rất hợp đi nhóm bạn. Chỉ tiếc muỗi hơi nhiều.",
    ),
    (
        OC,
        "Gọi mười hai món mà chỉ lên được bốn món sau bốn mươi phút, cuối cùng có món phải huỷ vì hết. Quản lý xin lỗi qua loa rồi thôi.",
    ),
    (
        OC,
        "Giá ốc ghi trên menu một đường, tính tiền một nẻo. Mỗi đĩa đắt hơn dự tính nhiều, hỏi thì nhân viên nói giá theo ký.",
    ),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    llm.load_env()
    from model.predict import Predictor  # nạp torch ở đây, không phải lúc import file

    predictor = Predictor()
    predictor.predict("Khởi động")  # làm nóng: bật JVM tách từ
    config = hybrid.load_config()
    hybrid.check_config(config, predictor)

    conn = backend.open_db(ROOT / "no_such_seed.sql")  # DB rỗng, dựng lại từ đầu
    llm_calls = 0
    for restaurant, text in REVIEWS:
        result = hybrid.analyze(text, predictor, config)
        backend.insert_result(conn, restaurant, text, result["aspects"])
        llm_calls += result["llm"] is not None
    keys, checked = backend.google_keys()
    out = backend.export_sql(conn, backend.SEED_PATH, keys, checked)
    print(f"{out}; {len(REVIEWS)} review, {llm_calls} lần gọi LLM")
    print(f"Phân bố nhà hàng: {backend.list_restaurants(conn)}")
    if not checked:
        print(
            "Cảnh báo: không thấy data/raw/google_review, chưa lọc được review Google"
        )


if __name__ == "__main__":
    main()
