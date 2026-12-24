# Ánh xạ 12 cột khía cạnh VLSP 2018 sang 4 khía cạnh

Báo cáo này do `src/data_prep/map_aspects.py` sinh ra từ `data/clean/`; kết quả nằm ở `data/aspects/`.

## 1. Bảng ánh xạ

| Khía cạnh | Cột đầu ra | Cột VLSP gộp vào |
| --- | --- | --- |
| Không gian | `khong_gian` | `AMBIENCE#GENERAL` |
| Giá | `gia` | `FOOD#PRICES`, `DRINKS#PRICES`, `RESTAURANT#PRICES` |
| Chất lượng món | `chat_luong_mon` | `FOOD#QUALITY`, `FOOD#STYLE&OPTIONS`, `DRINKS#QUALITY`, `DRINKS#STYLE&OPTIONS` |
| Phục vụ | `phuc_vu` | `SERVICE#GENERAL` |

Các cột VLSP bị bỏ (không thuộc khía cạnh nào trong 4 khía cạnh):

| Cột VLSP | Lý do bỏ |
| --- | --- |
| `RESTAURANT#GENERAL` | đánh giá chung về nhà hàng, không gắn với khía cạnh cụ thể nào |
| `RESTAURANT#MISCELLANEOUS` | nhóm linh tinh (khác), không có nghĩa rõ ràng |
| `LOCATION#GENERAL` | vị trí nhà hàng, nằm ngoài 4 khía cạnh của đồ án |

## 2. Quy ước mã nhãn

Dùng mã nhóm, giống `data/clean/` (không đổi nhãn thêm lần nào):

| Mã | Ý nghĩa |
| --- | --- |
| 0 | không đề cập |
| 1 | tích cực |
| 2 | trung tính |
| 3 | tiêu cực |

## 3. Quy tắc gộp nhiều cột vào một khía cạnh

Áp dụng trên mã nhóm của các cột cùng một khía cạnh:

1. Bỏ các cột bằng 0 (không đề cập). Nếu không còn cột nào thì kết quả là 0.
2. Nếu còn cả tích cực (1) lẫn tiêu cực (3) thì kết quả là trung tính (2).
3. Nếu chỉ có trung tính (2) kèm một cảm xúc khác (1 hoặc 3) thì lấy cảm xúc đó.
4. Các trường hợp còn lại giữ nguyên: cùng một cảm xúc thì giữ cảm xúc đó, chỉ có trung tính thì là 2.

## 4. Số lượng nhãn theo khía cạnh và split

Số dòng: train = 2921, dev = 1290, test = 500.

### train (2921 review)

| Khía cạnh | 0 (không đề cập) | 1 (tích cực) | 2 (trung tính) | 3 (tiêu cực) |
| --- | ---: | ---: | ---: | ---: |
| Không gian (`khong_gian`) | 2190 | 509 | 132 | 90 |
| Giá (`gia`) | 1297 | 862 | 605 | 157 |
| Chất lượng món (`chat_luong_mon`) | 105 | 2492 | 241 | 83 |
| Phục vụ (`phuc_vu`) | 2134 | 601 | 77 | 109 |

### dev (1290 review)

| Khía cạnh | 0 (không đề cập) | 1 (tích cực) | 2 (trung tính) | 3 (tiêu cực) |
| --- | ---: | ---: | ---: | ---: |
| Không gian (`khong_gian`) | 1085 | 149 | 23 | 33 |
| Giá (`gia`) | 522 | 404 | 314 | 50 |
| Chất lượng món (`chat_luong_mon`) | 59 | 1083 | 104 | 44 |
| Phục vụ (`phuc_vu`) | 1062 | 184 | 15 | 29 |

### test (500 review)

| Khía cạnh | 0 (không đề cập) | 1 (tích cực) | 2 (trung tính) | 3 (tiêu cực) |
| --- | ---: | ---: | ---: | ---: |
| Không gian (`khong_gian`) | 245 | 181 | 48 | 26 |
| Giá (`gia`) | 95 | 180 | 191 | 34 |
| Chất lượng món (`chat_luong_mon`) | 10 | 441 | 32 | 17 |
| Phục vụ (`phuc_vu`) | 325 | 128 | 22 | 25 |

## 5. Ca "vừa khen vừa chê"

Đếm số review mà trong cùng một khía cạnh có cả cột tích cực (1) lẫn cột tiêu cực (3) trước khi gộp. Các ca này bị gán trung tính (2) theo quy tắc gộp.

| Khía cạnh | train | dev | test |
| --- | ---: | ---: | ---: |
| Không gian (`khong_gian`) | 0 | 0 | 0 |
| Giá (`gia`) | 3 | 2 | 0 |
| Chất lượng món (`chat_luong_mon`) | 48 | 32 | 12 |
| Phục vụ (`phuc_vu`) | 0 | 0 | 0 |
| Review có ít nhất một ca | 51 | 34 | 12 |
