BEGIN TRANSACTION;
CREATE TABLE results (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    khong_gian_label INTEGER, gia_label INTEGER, chat_luong_mon_label INTEGER, phuc_vu_label INTEGER,
    khong_gian_conf REAL, gia_conf REAL, chat_luong_mon_conf REAL, phuc_vu_conf REAL,
    khong_gian_source TEXT, gia_source TEXT, chat_luong_mon_source TEXT, phuc_vu_source TEXT,
    created_at TEXT NOT NULL
);
INSERT INTO "results" VALUES(1,'Quán rộng rãi, máy lạnh mát, nhưng nhân viên phục vụ hơi chậm và bún bò thì bình thường.',1,0,2,3,8.946461898464942441e-01,7.589780216847002991e-01,0.899130399472745,8.098257481756352406e-01,'phobert','phobert','phobert','phobert','2026-12-13T06:14:42+00:00');
INSERT INTO "results" VALUES(2,'Giá hợp lý, phần ăn nhiều, nước chấm đậm đà. Sẽ quay lại.',0,1,1,0,9.72781018820283671e-01,9.91413019429341346e-01,9.78090363150145859e-01,9.63358376276828298e-01,'phobert','phobert','phobert','phobert','2026-12-13T06:14:42+00:00');
INSERT INTO "results" VALUES(3,'Tối thứ bảy đông kín người, phải chờ gần nửa tiếng mới có bàn. Món lên nhanh, vị tạm ổn.',0,0,2,2,9.64694472233139865e-01,9.74032341474149521e-01,5.57261623746818091e-01,6.096508056526350749e-01,'phobert','phobert','llm','phobert','2026-12-13T06:14:45+00:00');
INSERT INTO "results" VALUES(4,'Cà phê hơi nhạt, chỗ ngồi chật và ồn, giá thì mắc so với chất lượng.',3,3,3,0,9.42007431485127555e-01,9.22402140887146338e-01,8.58524502412364221e-01,8.788685469536866579e-01,'phobert','phobert','phobert','phobert','2026-12-13T06:14:45+00:00');
COMMIT;
