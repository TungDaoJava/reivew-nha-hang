# Nhật ký train và test

| Lần | Ngày       | Thay đổi chính                  | Kết quả chính                | Kết luận                    |
| --- | ---------- | ------------------------------- | ---------------------------- | --------------------------- |
| 1   | 2026-12-05 | Thêm id quán, lọc review Google | Còn 1.492 review của 30 quán | Sẵn sàng gán thử 298 review |
| 2   | 2026-12-05 | Train PhoBERT chỉ dùng VLSP     | Macro-F1 dev 0,745           | Dùng làm mốc so sánh, chưa tuning |
| 3   | 2026-12-05 | Tăng số epoch tối đa lên 12     | Macro-F1 dev 0,747           | Gần như bằng Lần 2, không cần học lâu hơn |
| 4   | 2026-12-07 | Tính kappa 298 review gán thử   | Kappa 0,886–0,950            | Đạt, sửa hướng dẫn lên bản 2 |
| 5   | 2026-12-11 | Kiểm tra nhãn vòng 2 (1.194 review) | Không lỗi kỹ thuật, đủ 30 quán | Đưa vào bước rà soát và chia tập |
| 6   | 2026-12-11 | Rà soát ngẫu nhiên 50 review vòng 2 | 0 ô sai rõ, 3 ô ranh giới / 200 ô | Nhãn đủ tốt, không gán lại |
| 7   | 2026-12-11 | Kiểm tra nhãn cuối 298 review gán thử | Đủ 49 review đã chốt, 3 ô cần xác nhận | Ghép đủ 1.492 review để chia tập |
| 8   | 2026-12-11 | Chia review Google theo nhà hàng | 998 / 249 / 245 review, 20 / 5 / 5 quán | Sẵn sàng train VLSP + Google |
| 9   | 2026-12-11 | Train VLSP + Google, lưới lr × batch | Tốt nhất lr 3e-5, batch 16: Google val 0,813, VLSP dev 0,752 | Chạy thêm 2 seed để kiểm tra |
| 10  | 2026-12-11 | Cấu hình tốt nhất với seed 13 và 2026 | Google val 0,812 ± 0,001, VLSP dev 0,751 ± 0,002 | Chốt lr 3e-5, batch 16, model seed 42 |
| 11  | 2026-12-11 | Train lại bản chỉ VLSP, cùng cấu hình | Google val 0,754 (VLSP + Google: 0,813), VLSP dev 0,744 | Review Google giúp +0,059, dùng model VLSP + Google |
| 12  | 2026-12-11 | Hiệu chỉnh độ tin cậy, chọn ngưỡng | T 0,72–0,84; ngưỡng 0,50 / 0,50 / 0,80 / 0,50; chuyển 7,3% số ô | Dùng làm cấu hình ban đầu cho hệ thống kết hợp |
| 13  | 2026-12-13 | Vẽ hình hiệu chỉnh và đánh đổi sau khi cài matplotlib | Số liệu trùng Lần 12, có 2 hình trong reports/figures | Dùng hình cho báo cáo, không đổi cấu hình |
| 14  | 2026-12-13 | Kiểm tra code dự đoán CPU trên Google val | Nhãn khớp notebook 100%, tách từ khớp 249/249, macro-F1 0,813 | Code dự đoán đáng tin, gắn LLM |
| 15  | 2026-12-13 | Hệ thống kết hợp PhoBERT + LLM trên Google val | Macro-F1 0,839 (PhoBERT 0,813); món: LLM đúng 81% so với PhoBERT 64% trên ô chuyển | Chốt ngưỡng món 0,65 (kém 0,003, gọi LLM ít hơn 39%), khoá cấu hình cho test |
| 16  | 2026-12-13 | Đánh giá cuối 4 cấu hình trên VLSP test và Google test (v1.0) | Google: ChatGPT toàn bộ 0,912, kết hợp 0,833, PhoBERT 0,822; VLSP: kết hợp 0,718 cao nhất | ChatGPT chính xác nhất trên review Google, kết hợp rẻ hơn khoảng 10 lần; không chỉnh theo test |
| 17  | 2026-12-13 | Phân tích lỗi trên test (t43) | Google: 62 ô sai, 57 do PhoBERT sai mà chắc, ChatGPT đúng 48; VLSP: 169/461 ô khác là món TC→TT | Lỗi chính là sai mà chắc và câu vừa khen vừa chê; ghi hướng cải thiện cho báo cáo |

## Lần 1 · 2026-12-05 · Chuẩn bị review Google để gán nhãn

### Tại sao cần chạy lần này

Model cần học cả cách người ta viết review trên Google Maps, không chỉ dữ liệu VLSP 2018. Hiện có review của 30 nhà hàng, mỗi quán một file, nhưng trong file không có cột nào cho biết review thuộc quán nào. Thiếu id quán thì sau này không chia được tập train/val/test theo nhà hàng. Khi đó review của cùng một quán có thể nằm ở cả tập train lẫn tập test, và điểm test sẽ cao hơn thực tế.

### Chạy như thế nào

Chuẩn bị script `src/clean_google.py` xử lý cả 30 file:

- Id quán lấy từ ngày giờ trong tên file, nên thêm quán mới không làm đổi id cũ.
- Id review tạo từ id của Google bằng hàm băm (biến một chuỗi thành mã ngắn cố định), nên chạy lại vẫn ra id cũ.
- Bỏ tên người viết, review gần như không có dấu tiếng Việt và review trùng. Script chưa làm sạch chữ và chưa xử lý emoji.
- Chọn ngẫu nhiên 20% review để gán thử, seed 42.

### Dự đoán

Dữ liệu có 1.505 review. Qua khảo sát, nhận thấy 2 review viết không dấu và khoảng 11 review trùng, nên chờ còn khoảng 1.492 review, đủ 30 quán.

### Kết quả

| Bước                           | Số review còn lại |
| ------------------------------ | ----------------- |
| Đọc 30 file                    | 1.505             |
| Bỏ review gần như không có dấu | 1.503             |
| Bỏ review trùng                | 1.492             |

Đủ 30 quán, mỗi quán còn 46 đến 50 review. Phần gán thử có 298 review.

| Số sao    | 1   | 2   | 3   | 4   | 5   |
| --------- | --- | --- | --- | --- | --- |
| Số review | 214 | 55  | 113 | 260 | 850 |

File để gán nhãn là `data/raw/google_to_label.csv`, có cột `restaurant_id`. File này không đưa lên GitHub.

### Hiểu kết quả này ra sao

Điều đáng chú ý là dữ liệu lệch về phía khen: 1.110 trên 1.492 review (74%) có 4 hoặc 5 sao. Do đó, số lượng mã tiêu cực và trung tính cũng sẽ ít, nhưng số sao là điểm chung cho cả quán, không phải cho từng khía cạnh. Phải gán nhãn xong và đếm từng nhãn mới biết chắc.

### Điều chỉnh tiếp theo và lý do

Bước tiếp theo là hai người cùng gán 298 review, làm riêng, rồi tính Cohen's kappa (độ đồng thuận giữa hai người, đã trừ phần trùng do may rủi).

## Lần 2 · 2026-12-05 · Train PhoBERT chỉ dùng VLSP

### Tại sao cần chạy lần này

Review Google chưa gán nhãn xong, còn dữ liệu VLSP 2018 đã có nhãn. Train trước với VLSP để có một model làm mốc so sánh. Sau này thêm review Google vào, so với mốc này sẽ biết dữ liệu Google giúp được bao nhiêu.

### Chạy như thế nào

Dữ liệu train có 2.921 review. Sau mỗi epoch (một lượt đọc hết dữ liệu train), model được chấm trên tập dev gồm 1.290 review không dùng để học. Tập test không được dùng ở lần này.

| Tham số                                   | Giá trị                     |
| ----------------------------------------- | --------------------------- |
| Model                                     | `vinai/phobert-base-v2`     |
| Số review mỗi bước học (batch)            | 16                          |
| Tốc độ học (lr)                           | 2e-5                        |
| Số epoch tối đa                           | 8                           |
| Dừng sớm                                  | Sau 2 epoch không tăng điểm |
| Độ dài tối đa                             | 256 token                   |
| Seed (số cố định để kết quả ít thay đổi)  | 42                          |
| GPU                                       | T4 trên Google Colab        |

Code nằm ở `notebooks/train_phobert.ipynb`. Lý do chọn cách train này:

- **Dùng PhoBERT:** model này đã đọc rất nhiều văn bản tiếng Việt, nên chỉ cần dạy thêm cách chấm review, không phải học tiếng Việt từ đầu.
- **Một model trả lời cả 4 khía cạnh:** chỉ cần đọc review một lần, gọn hơn train 4 model riêng.
- **Học chậm và dừng sớm:** học nhanh quá dễ làm hỏng kiến thức PhoBERT đã có. Học lâu quá thì model thuộc lòng tập train và đoán kém với review mới.
- **Tăng trọng số cho nhãn hiếm:** 2.492 trên 2.921 review khen món ăn, chỉ 83 review chê. Nếu các nhãn có trọng số như nhau, model dễ đoán "khen" cho xong. Trọng số chỉ tăng ở mức vừa phải (căn bậc hai), vì nhãn VLSP có chỗ gán sai, tăng mạnh thì model học theo cả chỗ sai.
- **Chọn model theo macro-F1:** macro-F1 là điểm trung bình của các nhãn, nhãn hiếm cũng được tính ngang nhãn phổ biến. Nếu chỉ đếm tỷ lệ đoán đúng, model luôn đoán "khen" vẫn được điểm cao.

### Kết quả

Model đạt macro-F1 0,745 trên 1.290 review dev. Nếu luôn đoán nhãn phổ biến nhất thì chỉ được 0,207. Train mất khoảng 5 phút.

Bảng dưới là điểm F1 (từ 0 đến 1, càng cao càng tốt) của từng nhãn. Số trong ngoặc là số review dev có nhãn đó.

| Khía cạnh      | Macro-F1 | Không đề cập  | Tích cực      | Trung tính  | Tiêu cực   |
| -------------- | -------- | ------------- | ------------- | ----------- | ---------- |
| Không gian     | 0,763    | 0,976 (1.085) | 0,844 (149)   | 0,414 (23)  | 0,820 (33) |
| Giá            | 0,833    | 0,976 (522)   | 0,881 (404)   | 0,797 (314) | 0,678 (50) |
| Chất lượng món | 0,596    | 0,390 (59)    | 0,941 (1.083) | 0,480 (104) | 0,571 (44) |
| Phục vụ        | 0,787    | 0,985 (1.062) | 0,932 (184)   | 0,452 (15)  | 0,780 (29) |

Bản tốt nhất là epoch 8, epoch cuối cùng. Model và log nằm trong `models/phobert-vlsp/`, không đưa lên GitHub.

Lần train đầu tiên chạy đủ 8 epoch (macro-F1 0,745) nhưng bị ngắt khi đang lưu model, nên phải train lại với cùng cấu hình. Các số ở trên là của lần train lại.

### Hiểu kết quả này ra sao

Model đoán tốt về giá, phục vụ và không gian. Yếu nhất là chất lượng món, ở hai chỗ:

- **"Không đề cập" bị đoán thành khen:** 41 trên 59 review. Xem thử 10 review thì có vài review thật ra có khen món (ví dụ "trà thơm mát"), tức là nhãn VLSP gán sai. Chưa đếm được bao nhiêu phần trăm lỗi do nhãn.
- **"Trung tính" bị đoán thành khen:** 49 trên 104 review. Nhiều review vừa khen vừa chê, và model nghiêng về phần khen.

Điểm của các nhãn rất hiếm chưa đáng tin. Ví dụ "phục vụ, trung tính" chỉ có 15 review dev, đoán đúng thêm một hai câu là điểm đổi nhiều.

### Điều chỉnh tiếp theo và lý do

Chưa cần tuning. Model này đã đủ làm mốc so sánh, và điểm yếu lớn nhất có một phần do nhãn, chỉnh tham số không sửa được. Bước tiếp theo là gán nhãn xong review Google rồi train thêm với dữ liệu đó.

Hai hướng khác đã cân nhắc:

- **Train nhiều epoch hơn:** epoch tốt nhất là epoch cuối, nên có thể còn tăng. Tuy vậy từ epoch 6 đến 8 điểm chỉ tăng từ 0,736 lên 0,745. Nên thử cùng lúc với dữ liệu Google.
- **Tăng mạnh trọng số nhãn hiếm:** dễ làm model học theo cả nhãn sai.

Nếu thêm dữ liệu Google mà chất lượng món vẫn dưới 0,65, cần xem lại nhãn và trọng số trước khi đổi tham số khác.

## Lần 3 · 2026-12-05 · Train VLSP với tối đa 12 epoch

### Tại sao cần chạy lần này

Ở Lần 2, epoch tốt nhất là epoch 8, cũng là epoch cuối cùng. Có thể model chưa học xong thì đã hết lượt. Lần này kiểm tra xem cho học lâu hơn thì điểm có tăng không.

### Chạy như thế nào

Chỉ đổi số epoch tối đa từ 8 lên 12. Dữ liệu, model, lr 2e-5, batch 16, seed 42 và GPU T4 giữ nguyên như Lần 2. Chỉ đổi một thứ thì khi điểm thay đổi sẽ biết là do đâu.

Tốc độ học giảm dần về 0 ở epoch cuối, nên khi có 12 epoch thì tốc độ học cũng giảm chậm hơn. Đây là một phần của thay đổi này.

### Kết quả

| Khía cạnh      | Lần 2 (8 epoch) | Lần 3 (tối đa 12 epoch) |
| -------------- | --------------- | ----------------------- |
| Không gian     | 0,763           | 0,722                   |
| Giá            | 0,833           | 0,849                   |
| Chất lượng món | 0,596           | 0,622                   |
| Phục vụ        | 0,787           | 0,794                   |
| **Trung bình** | **0,745**       | **0,747**               |

Epoch tốt nhất là epoch 6. Epoch 7 và 8 không tăng điểm nên model tự dừng ở epoch 8, sau khoảng 5 phút. Model nằm trong `models/phobert-vlsp-e12/`.

### Hiểu kết quả này ra sao

Cho học lâu hơn không giúp gì đáng kể: điểm trung bình chỉ hơn 0,002. Điểm của không gian giảm, ba khía cạnh còn lại tăng nhẹ. Mỗi lần chỉ có một seed, và nhãn hiếm của không gian chỉ có 23 đến 33 review dev, nên chưa thể nói lần nào thật sự tốt hơn.

### Điều chỉnh tiếp theo và lý do

Giữ model Lần 2 làm mốc so sánh. Không tăng thêm epoch, vì model đã dừng trước khi dùng hết 12 epoch. Cách có khả năng cải thiện nhiều hơn là thêm review Google. Các giá trị lr và batch khác sẽ thử khi đã có dữ liệu đó, để không phải thử lại hai lần.

## Lần 4 · 2026-12-07 · Tính Cohen's kappa trên 298 review gán thử

### Tại sao cần chạy lần này

Trước khi chia nhau gán hết phần review Google còn lại, cần biết hướng dẫn gán nhãn bản 1 đã đủ rõ chưa. Nếu hai người đọc cùng một review mà chọn nhãn khác nhau nhiều, nhãn đó không đáng tin để dạy model, và model cũng không thể đạt điểm cao hơn mức đồng thuận của chính người gán. Cohen's kappa đo mức hai người đồng ý với nhau, sau khi đã trừ phần trùng do may rủi. Từ 0,65 trở lên được coi là đủ dùng.

### Chạy như thế nào

- Dữ liệu: 298 review Google chọn ở Lần 1, hai người gán độc lập trên hai Google Sheet riêng (sheet "Gán nhãn", cột Không gian, Giá, Chất lượng món, Phục vụ). Hai người không trao đổi khi gán.
- Ghép hai bảng theo "Mã review", kiểm tra hai bên có cùng tập review và không có ô trống.
- Tính `sklearn.metrics.cohen_kappa_score` riêng cho từng khía cạnh, kèm tỷ lệ trùng nhãn thô và ma trận nhầm lẫn (bảng đếm "người 1 chọn nhãn này, người 2 chọn nhãn kia").
- Lọc các review hai người chọn khác nhau, xếp theo kiểu bất đồng, để bổ sung ví dụ vào hướng dẫn bản 2.
- Không train model nên không có GPU, seed hay checkpoint. Code chạy trên commit 9511d11.

#### Cách tính Cohen's kappa

Kappa trả lời câu hỏi: hai người đồng ý với nhau nhiều hơn mức đoán bừa bao nhiêu? Công thức:

κ = (p_o − p_e) / (1 − p_e)

- p_o: tỷ lệ review hai người chọn cùng nhãn, gọi là đồng thuận quan sát được.
- p_e: tỷ lệ trùng nhãn nếu mỗi người chọn ngẫu nhiên nhưng vẫn giữ đúng tần suất nhãn của riêng mình, gọi là đồng thuận do may rủi.

Ví dụ tính tay cho khía cạnh Giá, 298 review:

1. Đếm số review hai người chọn cùng nhãn: 190 (không đề cập) + 57 (tích cực) + 20 (trung tính) + 22 (tiêu cực) = 289. Vậy p_o = 289 / 298 = 0,970.
2. Đếm số lần mỗi người dùng từng nhãn:

| Người gán | Không đề cập | Tích cực | Trung tính | Tiêu cực |
| --------- | ------------ | -------- | ---------- | -------- |
| Người 1   | 190          | 57       | 26         | 25       |
| Người 2   | 194          | 60       | 21         | 23       |

3. Xác suất hai người cùng chọn "không đề cập" do tình cờ là (190 / 298) × (194 / 298). Làm như vậy cho cả 4 nhãn rồi cộng lại: p_e = (190×194 + 57×60 + 26×21 + 25×23) / 298² = 41.401 / 88.804 = 0,466.
4. κ = (0,970 − 0,466) / (1 − 0,466) = 0,504 / 0,534 = 0,943. Số này khớp với kết quả của sklearn trong bảng bên dưới.

Không dùng luôn tỷ lệ trùng 97%, vì khoảng hai phần ba số ô của Giá là "không đề cập". Hai người chỉ cần cùng hay chọn nhãn này là đã trùng khoảng 47% do tình cờ, và kappa trừ phần đó đi. Cách đọc kết quả: κ = 1 là trùng hoàn toàn, κ = 0 là ngang mức đoán bừa. Thang thường dùng coi 0,61–0,80 là tốt, trên 0,80 là gần như hoàn toàn. Kế hoạch của nhóm lấy ngưỡng 0,65.

Trong code, hai bảng được ghép theo "Mã review" trước khi tính, để mỗi dòng so đúng cùng một review:

```python
from sklearn.metrics import cohen_kappa_score

m = sheet1.merge(sheet2, on="Mã review", suffixes=("_1", "_2"))
for a in ["Không gian", "Giá", "Chất lượng món", "Phục vụ"]:
    print(a, cohen_kappa_score(m[a + "_1"], m[a + "_2"]))
```

### Kết quả

Hai bảng có cùng 298 mã review, cùng thứ tự, cùng nội dung, không có ô trống hay nhãn lạ.

| Khía cạnh      | Cohen's kappa | Tỷ lệ trùng nhãn | Số review khác nhãn |
| -------------- | ------------- | ---------------- | ------------------- |
| Không gian     | 0,950         | 97,0%            | 9                   |
| Giá            | 0,943         | 97,0%            | 9                   |
| Chất lượng món | 0,886         | 93,0%            | 21                  |
| Phục vụ        | 0,928         | 95,0%            | 15                  |

Có 49 trong 298 review khác nhãn ở ít nhất một khía cạnh. Kiểu bất đồng hay gặp nhất là một người chọn tích cực, người kia chọn trung tính ở chất lượng món (13 trong 21 review khác nhãn của khía cạnh này), khi review vừa khen món này vừa nói món khác "bình thường". Kiểu thứ hai là một người chọn "không đề cập", người kia gán một cảm xúc, thường vì không chắc chi tiết đó thuộc khía cạnh nào: chỗ đỗ xe, biểu diễn, quán đông phải ghép bàn, tính tiền món phụ. Danh sách đầy đủ được lưu ngoài repo, trong scratchpad của phiên làm việc.

### Hiểu kết quả này ra sao

Cả bốn khía cạnh đều trên ngưỡng 0,65 khá xa, nên hướng dẫn bản 1 đã đủ rõ và không cần gán lại. Chất lượng món thấp nhất vì review hay nhắc nhiều món với nhận xét khác nhau, và bản 1 chưa nói "bình thường" có được coi là chê hay không. Mức đồng thuận cao một phần cũng vì phần lớn ô là "không đề cập", loại ô dễ đồng ý. Kappa đã trừ phần may rủi này, nên con số vẫn đáng tin.

Kappa cao chưa có nghĩa là nhãn đúng: hai người có thể cùng hiểu sai một luật. Lần rà soát 50 review ở tuần 2 sẽ kiểm tra điều này.

### Điều chỉnh tiếp theo và lý do

- Hướng dẫn được nâng lên bản 2 trên Google Docs: thêm mục "Bổ sung ở bản 2" với 13 luật, mỗi luật kèm một review thật bị bất đồng, và mở rộng định nghĩa ba khía cạnh (không khí, nhạc thuộc Không gian; mang món đúng và đủ thuộc Phục vụ; phí tính thêm thuộc Giá).
- Luật "khen kèm nhận xét bình thường thì chọn tích cực" được chọn vì khớp với quy tắc gộp nhãn VLSP đã dùng ở bước ánh xạ (trung tính đi kèm một cảm xúc thì lấy cảm xúc đó). Hướng khác là luôn chọn trung tính, nhưng khi đó nhãn Google và nhãn VLSP sẽ theo hai quy ước khác nhau.
- 49 review bất đồng cần chốt một nhãn cuối theo bản 2 trước khi đưa vào tập train. Nếu khi gán phần còn lại, câu tô vàng vẫn tập trung ở cùng các kiểu này, nghĩa là luật bản 2 chưa đủ rõ và cần sửa tiếp.

## Lần 5 · 2026-12-11 · Kiểm tra nhãn vòng 2 của 1.194 review Google

### Tại sao cần chạy lần này

Phần review Google còn lại (1.194 review, ngoài 298 review gán thử ở Lần 4) đã gán xong trên Google Sheet "Gán nhãn review nhà hàng (round 2)", theo hướng dẫn bản 2. Trước khi đưa vào tập train cần chắc rằng bảng nhãn không có lỗi kỹ thuật: thiếu hoặc thừa review, mã review bị sửa, ô trống, nhãn viết sai chính tả. Một lỗi như vậy lọt vào thì model học sai mà không ai biết. Cũng cần đếm số nhãn của từng khía cạnh để biết nhãn hiếm hiếm đến mức nào, vì điều này quyết định có cần trọng số nhãn như với VLSP hay không.

### Chạy như thế nào

- Dữ liệu: sheet "Gán nhãn" (1.194 dòng, cột Mã review, Mã quán, Nội dung review và bốn cột nhãn), tải về dạng CSV. Bản tải về lưu ngoài repo vì là review Google.
- So với `data/raw/google_to_label.csv`, phần `gan_thu = 0`: cùng tập mã review, mã quán và nội dung review khớp từng dòng.
- Kiểm tra mọi ô nhãn đều thuộc 4 giá trị: Không đề cập, Tích cực, Trung tính, Tiêu cực.
- Đếm số nhãn theo từng khía cạnh và số review theo từng quán. So tỷ lệ nhãn với 298 review gán thử để xem hai phần có cùng kiểu dữ liệu không.
- Không train model nên không có GPU, seed hay checkpoint. Code chạy trên commit d5a574e.

### Kết quả

Không tìm thấy lỗi kỹ thuật nào:

| Kiểm tra                                                    | Kết quả |
| ----------------------------------------------------------- | ------- |
| Số dòng trên sheet so với số review `gan_thu = 0`           | 1.194 / 1.194 |
| Mã review trùng, thiếu, thừa, hoặc lẫn với 298 review gán thử | 0 |
| Mã quán khác với file gốc                                   | 0 |
| Nội dung review khác với file gốc                           | 0 |
| Ô trống, nhãn ngoài 4 giá trị, nhãn có dấu cách thừa          | 0 |

Đủ 30 quán, mỗi quán 35 đến 45 review. Số nhãn theo từng khía cạnh (số trong ngoặc là tỷ lệ trên 1.194 review):

| Khía cạnh      | Không đề cập | Tích cực    | Trung tính  | Tiêu cực    |
| -------------- | ------------ | ----------- | ----------- | ----------- |
| Không gian     | 664 (55,6%)  | 337 (28,2%) | 54 (4,5%)   | 139 (11,6%) |
| Giá            | 770 (64,5%)  | 240 (20,1%) | 74 (6,2%)   | 110 (9,2%)  |
| Chất lượng món | 131 (11,0%)  | 725 (60,7%) | 198 (16,6%) | 140 (11,7%) |
| Phục vụ        | 459 (38,4%)  | 433 (36,3%) | 58 (4,9%)   | 244 (20,4%) |

Có 13 review được gán "không đề cập" ở cả bốn khía cạnh. Đọc lại cả 13 thì phần lớn là khen chung chung ("trải nghiệm lần đầu ok"), câu hỏi ("Quán có bún chó ko các bác?") hoặc nội dung không liên quan, nên nhãn hợp lý. Có hai trường hợp đáng xem lại: một review nói "ok trong tầm giá" (có thể là Giá tích cực), và một review bị cắt cụt ngay từ lúc lấy từ Google Maps nên không đủ nội dung để gán.

Với 298 review gán thử, chỉ có sẵn số nhãn Giá của người gán thứ nhất (Lần 4): 63,8% không đề cập, 19,1% tích cực, 8,7% trung tính, 8,4% tiêu cực. Tỷ lệ này gần với phần vòng 2. Ba khía cạnh còn lại chưa so được.

### Hiểu kết quả này ra sao

Bảng nhãn vòng 2 sạch về mặt kỹ thuật, có thể đưa vào bước chia tập. Kiểm tra này chỉ cho biết bảng không bị hỏng, chưa cho biết nhãn có đúng hay không. Phần đó thuộc bước rà soát 50 review.

So với VLSP, review Google chê nhiều hơn hẳn: tiêu cực chiếm 11,7% ở chất lượng món và 20,4% ở phục vụ, trong khi ở VLSP train chỉ 83 trên 2.921 review (2,8%) chê món ăn. Đây là điều đã thấy trong số liệu. Phỏng đoán là thêm dữ liệu Google sẽ giúp model đoán nhãn tiêu cực tốt hơn, và sẽ kiểm tra bằng F1 của nhãn tiêu cực khi train ở các lần sau. Nhãn hiếm nhất vẫn là trung tính ở không gian, giá và phục vụ (dưới 7%), nên vẫn giữ trọng số nhãn như khi train VLSP.

### Điều chỉnh tiếp theo và lý do

Không phải sửa gì trong bảng. Bước tiếp theo là rà soát ngẫu nhiên 50 review để ước lượng tỷ lệ gán sai. Sau đó ghép với 298 review gán thử (đã chốt nhãn cho 49 review bất đồng) rồi chia tập theo nhà hàng.

## Lần 6 · 2026-12-11 · Rà soát ngẫu nhiên 50 review vòng 2

### Tại sao cần chạy lần này

Lần 5 chỉ cho thấy bảng nhãn không bị hỏng về kỹ thuật, chưa cho biết nhãn có đúng không. Kappa cao ở Lần 4 cũng chưa đủ, vì hai người có thể cùng hiểu sai một luật, và ở vòng 2 mỗi review chỉ có một người gán nên không còn ai đối chiếu. Rà soát một mẫu ngẫu nhiên cho biết tỷ lệ gán sai ước chừng bao nhiêu, và lỗi hay rơi vào kiểu nào.

### Chạy như thế nào

- Lấy ngẫu nhiên 50 trong 1.194 review vòng 2 bằng `DataFrame.sample(50, random_state=42)`, tức 200 ô nhãn.
- Người rà soát đọc từng review và nhãn đã gán, đối chiếu với hướng dẫn bản 2. Ô nào sai thì ghi nhãn đề xuất và lý do.
- Chú ý hai lỗi kế hoạch đã nêu: nhầm "không đề cập" với "trung tính", và các kiểu bất đồng hay gặp ở Lần 4 (khen kèm "bình thường" ở chất lượng món, chi tiết khó xếp khía cạnh như chỗ đỗ xe hay phí tính thêm).
- Lần rà soát này do Claude làm, chưa có người trong nhóm kiểm lại, nên các ô bị đánh dấu sai là đề xuất, chờ nhóm duyệt rồi mới sửa trong dữ liệu.

### Kết quả

Trong 200 ô nhãn của 50 review, không có ô nào sai rõ ràng. Có 3 ô nằm ở ranh giới, đọc theo cách nào cũng bảo vệ được, nên giữ nguyên:

| Mã review   | Ô    | Nhãn đã gán | Lý do còn phân vân |
| ----------- | ---- | ----------- | ------------------ |
| gc94921852e | Không gian | Tích cực | Chỉ dựa vào "dụng cụ ăn uống sạch sẽ". Dụng cụ ăn có thể coi là vệ sinh của quán (Không gian) hoặc không thuộc khía cạnh nào. |
| gcb9886a4db | Giá | Tiêu cực | "Phí tiền" là chê bánh dở chứ không nói giá cao. Có thể chọn "không đề cập". |
| g03527b5de8 | Không gian | Không đề cập | "Ngon, sạch sẽ đồ tươi sống": chữ "sạch sẽ" có thể nói về quán hoặc về đồ ăn. |

Các kiểu khó ở Lần 4 đều được gán theo cùng một cách trong mẫu:

- Review vừa khen vừa chê món rõ ràng (ví dụ "mỳ tương đen 5/5, mỳ lạnh 0/5") được gán trung tính ở chất lượng món. Có 6 review như vậy.
- Review chỉ ghi số tiền mà không khen chê ("hai người hết khoảng 470.000₫", "50k/phần") được gán Giá trung tính, khớp cách VLSP gán.
- Nhạc và biểu diễn được xếp vào Không gian, lên món chậm hoặc xếp bàn sai được xếp vào Phục vụ, chỗ đỗ xe được để "không đề cập".
- Không thấy ô nào nhầm "không đề cập" với "trung tính".

Không thấy lỗi nào trong mẫu không có nghĩa là tỷ lệ lỗi bằng 0. Với 0 lỗi trên 50 review, theo quy tắc "ba trên n" (cận trên khoảng tin cậy 95% khi không gặp lỗi nào là khoảng 3/n), tỷ lệ review có ít nhất một ô sai có thể vẫn tới khoảng 6%, tính theo ô là khoảng 1,5%.

### Hiểu kết quả này ra sao

Nhãn vòng 2 đủ tốt để train, không cần gán lại phần nào. Điều này khớp với kappa cao ở Lần 4: luật bản 2 đã gỡ được các kiểu bất đồng hay gặp, và người gán áp dụng chúng đều tay.

Có hai giới hạn cần nói rõ khi trình bày:

- Người rà soát là Claude, đối chiếu theo luật bản 2 như đã tóm tắt ở Lần 4 chứ không đọc toàn văn tài liệu trên Google Docs. Nếu có luật nào trong tài liệu khác với tóm tắt đó thì có thể đã bỏ sót lỗi. Cách kiểm tra là một thành viên trong nhóm đọc lại cùng 50 review này (danh sách lưu ngoài repo) và so kết quả.
- 50 review chỉ phát hiện được kiểu lỗi xảy ra khá thường xuyên. Lỗi hiếm, ví dụ chỉ dưới 2% review, rất có thể không xuất hiện trong mẫu.

### Điều chỉnh tiếp theo và lý do

Không sửa ô nào. Ba ô ranh giới có thể thêm vào hướng dẫn thành luật rõ hơn (dụng cụ ăn, "phí tiền", "sạch sẽ" không rõ chủ ngữ), nhưng chỉ chiếm 1,5% số ô nên không đáng gán lại dữ liệu. Bước tiếp theo là ghép 1.194 review này với 298 review gán thử rồi chia tập theo nhà hàng.

## Lần 7 · 2026-12-11 · Kiểm tra nhãn cuối của 298 review gán thử

### Tại sao cần chạy lần này

Ở Lần 4, hai người gán khác nhau ở 49 trong 298 review gán thử, và các review này cần chốt một nhãn cuối theo hướng dẫn bản 2 trước khi vào tập train. Nhóm đã chốt trên sheet "Gán nhãn review nhà hàng (round 1) - final". Cần xác nhận sheet này đủ 298 review, không có ô trống hay nhãn lạ, và mọi ô bất đồng đã được chọn một trong hai nhãn hoặc một nhãn khác có lý do.

### Chạy như thế nào

- Tải sheet "final" và hai sheet gốc của hai người gán (round 1 - Nguyên, round 1 - Dũng) dạng CSV, lưu ngoài repo.
- Kiểm tra giống Lần 5: so mã review, mã quán và nội dung với phần `gan_thu = 1` của `data/raw/google_to_label.csv`; mọi ô nhãn thuộc 4 giá trị.
- So nhãn cuối với hai bản gốc: ô hai người giống nhau thì nhãn cuối phải giữ nguyên; ô hai người khác nhau thì đếm nhãn cuối theo người nào hoặc là nhãn thứ ba.

### Kết quả

Sheet "final" sạch về mặt kỹ thuật: đủ 298 review, không trùng mã, mã quán và nội dung khớp file gốc, không có ô trống hay nhãn ngoài 4 giá trị.

Đối chiếu với hai bản gốc:

| Loại ô                                   | Số ô | Nhãn cuối |
| ---------------------------------------- | ---- | --------- |
| Hai người khác nhau (thuộc 49 review)    | 54   | 32 theo Nguyên, 21 theo Dũng, 1 nhãn thứ ba |
| Hai người giống nhau                     | 1.138 | 1.136 giữ nguyên, 2 bị đổi |

Như vậy cả 49 review bất đồng đều đã được chốt nhãn. Ba ô có nhãn cuối khác cả hai bản gốc hoặc khác nhãn hai người đã thống nhất:

| Mã review   | Ô              | Bản gốc                   | Nhãn cuối | Nội dung liên quan |
| ----------- | -------------- | ------------------------- | --------- | ------------------ |
| g3d9fbdd87a | Chất lượng món | Cả hai: Trung tính        | Tiêu cực  | "mắm tôm khá đậm và mặn", "dồi thì ăn cũng được", "nói chung ăn được", "6.75/10" |
| gbc36dcfd9b | Phục vụ        | Cả hai: Trung tính        | Tích cực  | "Đồ khai vị ra hơi chậm", "mang ồ ạt cả chồng", "Nhân viên ngoan, lễ phép" |
| gd52515ff35 | Giá            | Không đề cập / Trung tính | Tiêu cực  | "bát 40" rồi chê phần ăn ít, không chê giá trực tiếp |

Số nhãn cuối của 298 review:

| Khía cạnh      | Không đề cập | Tích cực | Trung tính | Tiêu cực |
| -------------- | ------------ | -------- | ---------- | -------- |
| Không gian     | 160          | 89       | 18         | 31       |
| Giá            | 191          | 60       | 20         | 27       |
| Chất lượng món | 39           | 167      | 57         | 35       |
| Phục vụ        | 106          | 114      | 23         | 55       |

### Hiểu kết quả này ra sao

Phần gán thử đã sẵn sàng. Ghép với 1.194 review vòng 2 (Lần 5) là đủ 1.492 review Google có nhãn, của 30 quán.

Ba ô ở bảng trên có thể là quyết định có chủ ý khi chốt nhãn, nhưng chưa thấy ghi lý do. Ô gbc36dcfd9b có vẻ ngược quy tắc gộp nhãn: review vừa chê lên món chậm vừa khen nhân viên lễ phép, theo quy tắc "vừa khen vừa chê thì trung tính" thì nên là trung tính như hai người đã gán. Hai ô kia đọc theo cách nào cũng bảo vệ được. Ba ô trên 1.192 ô nên không ảnh hưởng đáng kể đến việc train. Chỉ đáng sửa nếu người chốt nhãn thấy đó là nhầm lẫn.

### Điều chỉnh tiếp theo và lý do

Giữ nguyên nhãn cuối cho tới khi người chốt nhãn xác nhận ba ô trên. Bước tiếp theo là ghép hai phần thành một bảng 1.492 review và chia train/val/test 70/15/15 theo nhà hàng.

## Lần 8 · 2026-12-11 · Chia 1.492 review Google theo nhà hàng

### Tại sao cần chạy lần này

Review Google cần được chia thành ba tập: train để model học, val để chọn cấu hình và epoch tốt nhất, test để chấm điểm một lần duy nhất ở cuối. Nếu chia ngẫu nhiên từng review, review của cùng một quán sẽ nằm ở cả train lẫn test. Review cùng quán hay nhắc cùng món, cùng tên nhân viên, cùng kiểu chê, nên model có thể "nhớ" quán thay vì hiểu câu, và điểm test sẽ cao hơn thực tế. Vì vậy chia theo nhà hàng: mỗi quán chỉ nằm trong đúng một tập. Đây là lý do cột `restaurant_id` được thêm từ Lần 1.

### Chạy như thế nào

- Dữ liệu: 298 review gán thử (nhãn cuối, Lần 7) và 1.194 review vòng 2 (Lần 5), xuất từ Google Sheet ra `data/raw/google_labeled/`.
- Script `src/split_google.py` kiểm tra lại hai file với `data/raw/google_to_label.csv` (đủ mã review, mã quán và nội dung khớp, nhãn hợp lệ), đổi nhãn chữ sang số theo quy ước của nhóm (0 không đề cập, 1 tích cực, 2 trung tính, 3 tiêu cực), rồi làm sạch và tách từ bằng đúng hàm `clean_text` và VnCoreNLP đã dùng cho VLSP. Dùng chung hàm để model đọc review Google giống hệt cách đọc review VLSP.
- Chia bằng `GroupShuffleSplit` của sklearn, nhóm theo `restaurant_id`, seed 42. Bước 1 tách 15% số quán làm test, bước 2 tách 15/85 số quán còn lại làm val. Tỷ lệ tính theo số quán chứ không theo số review.
- Đầu ra `data/raw/google_split/google_{train,val,test}.csv` và `label_counts.csv`, nằm trong `data/raw` nên không lên GitHub. Code chưa commit, chạy trên commit d5a574e cộng script mới.

### Kết quả

Chạy hai lần cho ra file giống hệt nhau (cùng mã md5). Không quán nào nằm ở hai tập.

| Tập   | Số review | Tỷ lệ  | Số quán |
| ----- | --------- | ------ | ------- |
| Train | 998       | 66,9%  | 20      |
| Val   | 249       | 16,7%  | 5       |
| Test  | 245       | 16,4%  | 5       |

Phân bố nhãn (tỷ lệ trên số review của từng tập):

| Tập   | Khía cạnh      | Không đề cập | Tích cực    | Trung tính  | Tiêu cực    |
| ----- | -------------- | ------------ | ----------- | ----------- | ----------- |
| Train | Không gian     | 540 (54,1%)  | 284 (28,5%) | 53 (5,3%)   | 121 (12,1%) |
| Train | Giá            | 651 (65,2%)  | 176 (17,6%) | 65 (6,5%)   | 106 (10,6%) |
| Train | Chất lượng món | 112 (11,2%)  | 569 (57,0%) | 188 (18,8%) | 129 (12,9%) |
| Train | Phục vụ        | 398 (39,9%)  | 329 (33,0%) | 51 (5,1%)   | 220 (22,0%) |
| Val   | Không gian     | 123 (49,4%)  | 86 (34,5%)  | 11 (4,4%)   | 29 (11,6%)  |
| Val   | Giá            | 134 (53,8%)  | 75 (30,1%)  | 21 (8,4%)   | 19 (7,6%)   |
| Val   | Chất lượng món | 23 (9,2%)    | 158 (63,5%) | 40 (16,1%)  | 28 (11,2%)  |
| Val   | Phục vụ        | 84 (33,7%)   | 104 (41,8%) | 20 (8,0%)   | 41 (16,5%)  |
| Test  | Không gian     | 161 (65,7%)  | 56 (22,9%)  | 8 (3,3%)    | 20 (8,2%)   |
| Test  | Giá            | 176 (71,8%)  | 49 (20,0%)  | 8 (3,3%)    | 12 (4,9%)   |
| Test  | Chất lượng món | 35 (14,3%)   | 165 (67,3%) | 27 (11,0%)  | 18 (7,3%)   |
| Test  | Phục vụ        | 83 (33,9%)   | 114 (46,5%) | 10 (4,1%)   | 38 (15,5%)  |

### Hiểu kết quả này ra sao

Tỷ lệ 67/17/16 lệch nhẹ so với 70/15/15 vì chỉ có 30 quán: 15% của 30 là 4,5, sklearn làm tròn lên 5 quán cho mỗi tập val và test. Đây là cái giá của việc chia theo quán, chấp nhận được.

Điều cần nhớ khi đọc kết quả train sau này:

- Val và test mỗi tập chỉ có 5 quán, nên điểm phụ thuộc nhiều vào việc 5 quán đó là quán nào. Ví dụ test có ít review chê hơn train (tiêu cực ở phục vụ 15,5% so với 22,0%), và nhiều "không đề cập" hơn ở không gian (65,7% so với 54,1%). Đây là khác biệt giữa các quán, không phải lỗi chia.
- Nhãn trung tính ở test rất ít: 8 review ở không gian, 8 ở giá, 10 ở phục vụ. Đoán đúng hay sai thêm một hai câu là F1 của nhãn này đổi nhiều, nên điểm test ở các ô đó chỉ nên đọc như con số tham khảo.
- Val có nhiều trung tính hơn test một chút (11 đến 40 review mỗi khía cạnh), nên dùng val để chọn cấu hình vẫn đáng tin hơn.

### Điều chỉnh tiếp theo và lý do

Giữ cách chia này, không chia lại để "đẹp" hơn. Chia lại nhiều lần rồi chọn cách có test dễ là một dạng nhìn trước đề thi. Hướng khác đã cân nhắc là chia theo số review và cân bằng nhãn giữa các tập (StratifiedGroupKFold), nhưng với 30 quán thì cải thiện không nhiều, và seed 42 đã được chốt trong kế hoạch từ trước.

Bước tiếp theo là train PhoBERT trên VLSP train cộng Google train (998 review), chọn checkpoint theo macro-F1 trên Google val, đồng thời theo dõi VLSP dev để so với mốc 0,745.

## Lần 9 · 2026-12-11 · Train VLSP + Google, thử 4 cấu hình lr và batch

### Tại sao cần chạy lần này

Từ Lần 2 và Lần 3, kết luận là chỉnh tham số trên VLSP không giúp được bao nhiêu, và hướng có khả năng cải thiện nhiều hơn là thêm review Google. Giờ đã có 998 review Google train (Lần 8). Lần này trả lời hai câu hỏi: thêm review Google thì model đoán review Google tốt đến đâu, và trong 4 cấu hình tốc độ học và batch, cấu hình nào tốt nhất. Lần 3 đã hoãn việc thử lr và batch đến khi có dữ liệu Google để không phải thử hai lần.

### Chạy như thế nào

- Dữ liệu train: VLSP train (2.921 review) cộng Google train (998 review), tổng 3.919 review.
- Chọn epoch tốt nhất theo macro-F1 trên Google val (249 review, 5 quán). Lý do: model sẽ dùng cho review Google Maps, nên điểm trên review Google là điều quan trọng nhất.
- Mỗi epoch vẫn chấm thêm VLSP dev (1.290 review) để so với mốc 0,745 của Lần 2, nhưng điểm này không dùng để chọn epoch. Notebook được sửa để chấm thêm tập theo dõi này (khoá `monitor_files`).
- Tập test VLSP và Google test không được tải lên máy Colab.
- Lưới 4 cấu hình: lr (tốc độ học) ∈ {2e-5, 3e-5} và batch ∈ {16, 32}. Mọi thứ khác giữ như Lần 2: `vinai/phobert-base-v2`, tối đa 8 epoch, dừng sớm sau 2 epoch không tăng điểm, độ dài tối đa 256 token, warmup 10%, trọng số nhãn căn bậc hai, seed 42. Trọng số nhãn được tính lại trên dữ liệu train mới.
- Lý do chọn lưới này: lr 2e-5 là giá trị đã dùng, 3e-5 là giá trị phổ biến tiếp theo khi fine-tune PhoBERT. Batch 32 làm mỗi bước học ổn định hơn nhưng số bước giảm một nửa. Mỗi cấu hình đổi một hoặc hai thứ so với cấu hình gốc (2e-5, 16), nên so từng cặp sẽ thấy ảnh hưởng của từng tham số.
- GPU T4 trên Colab, chạy từ notebook `notebooks/train_phobert.ipynb` bản chưa commit (commit d5a574e cộng thay đổi `monitor_files`). Tên các lần chạy: `phobert-vg-lr2e5-b16`, `phobert-vg-lr2e5-b32`, `phobert-vg-lr3e5-b16`, `phobert-vg-lr3e5-b32`.
- Mỗi cấu hình chỉ chạy một seed, nên chênh lệch dưới khoảng 0,01 chưa nói lên được cấu hình nào tốt hơn. Cấu hình tốt nhất sẽ được chạy thêm 2 seed ở lần sau.

### Kết quả

Lần chạy đầu tiên (`phobert-vg-lr2e5-b16`) dừng trước khi train, ngay ở bước tải model gốc. Dữ liệu đã tải lên đúng (mã md5 của 5 file khớp với bản trên máy) và đọc được: train 3.919 review, Google val 249 review, VLSP dev 1.290 review. Mốc "luôn đoán nhãn phổ biến nhất" là macro-F1 0,170 trên Google val và 0,207 trên VLSP dev.

Lỗi: Hugging Face trả về 401 vì `vinai/phobert-base-v2` nay là repo có kiểm soát truy cập (gated), phải đăng nhập bằng tài khoản đã chấp nhận điều khoản mới tải được. Ở Lần 2 và Lần 3 repo chưa yêu cầu điều này. Máy Colab điều khiển từ xa không đọc được token trong mục Secrets của Colab (Secrets chỉ đọc được khi chạy từ giao diện Colab). Máy Colab đã được xóa sau khi lấy log.

Không dùng bản `models/phobert-base` có sẵn trên máy để chạy thay, vì đó là PhoBERT bản 1, khác bản 2 đã dùng ở Lần 2 và Lần 3. Đổi model gốc cùng lúc với thêm dữ liệu thì không biết điểm thay đổi là do dữ liệu hay do model.

Sau khi đã tải được bản 2 (tài khoản nhóm được VinAI cấp quyền, tải đúng revision 86cd7fd về `models/phobert-base-v2`, file `bpe.codes` và `vocab.txt` trùng mã md5 với bản lưu từ Lần 2), model gốc được tải lên máy Colab mới và notebook đọc model từ thư mục đó. Lần chạy thứ hai của `phobert-vg-lr2e5-b16` bị ngắt ở epoch 7: lệnh gọi từ xa hết thời gian chờ và việc huỷ lệnh làm dừng luôn tiến trình train. Kết quả 6 epoch đầu (macro-F1 Google val 0,567 → 0,692 → 0,738 → 0,783 → 0,792 → 0,788) không dùng, vì lần chạy chưa xong. Từ đây việc train chạy nền trên Colab bằng một script, ghi log ra file, và phiên làm việc chỉ đọc log định kỳ, nên không còn bị ngắt khi lệnh gọi hết thời gian.

Lần chạy nền đầu tiên chết sau epoch 1, không báo lỗi: tiến trình train được khởi động từ một phiên notebook, và khi phiên đó bị đóng thì tiến trình bị dừng theo. Lần thứ hai chạy trong một phiên riêng (`setsid`). Lần này xong 2 cấu hình rồi máy Colab bị thu hồi khi đang chạy cấu hình thứ ba, khoảng một giờ sau khi tạo. Nguyên nhân chưa rõ: có thể Colab coi máy là không có người dùng vì phiên làm việc chỉ đọc log qua HTTP. Toàn bộ file trên máy mất, kể cả checkpoint. Số liệu của 2 cấu hình đã xong chỉ còn trong log theo dõi:

| Cấu hình            | Epoch tốt nhất | Macro-F1 Google val | Macro-F1 VLSP dev |
| ------------------- | -------------- | ------------------- | ----------------- |
| lr 2e-5, batch 16   | 4              | 0,797               | 0,736             |
| lr 2e-5, batch 32   | 7              | 0,786               | 0,733             |

Hai số này không dùng làm kết quả chính thức vì không còn checkpoint và log đầy đủ. Lần chạy lại tải kết quả về máy ngay khi mỗi cấu hình xong, và chạy một lệnh ngắn trên máy Colab vài phút một lần để máy không bị coi là bỏ không.

Lần chạy thứ ba, trên máy Colab mới, chạy xong cả 4 cấu hình. Kết quả mỗi cấu hình được tải về `models/<tên lần chạy>/` ngay khi xong, và mã md5 của từng file khớp với bản trên Colab.

Macro-F1 tại epoch tốt nhất (chọn theo Google val). Mỗi lần chạy mất khoảng 6 phút cho tối đa 8 epoch:

| Cấu hình          | Epoch tốt nhất | Google val | Không gian | Giá   | Chất lượng món | Phục vụ | VLSP dev |
| ----------------- | -------------- | ---------- | ---------- | ----- | -------------- | ------- | -------- |
| lr 2e-5, batch 16 | 7 / 8          | 0,798      | 0,724      | 0,871 | 0,777          | 0,819   | 0,747    |
| lr 2e-5, batch 32 | 8 / 8          | 0,776      | 0,725      | 0,868 | 0,712          | 0,799   | 0,732    |
| **lr 3e-5, batch 16** | 6 / 8 (dừng sớm) | **0,813** | 0,760  | 0,898 | 0,755          | 0,839   | **0,752** |
| lr 3e-5, batch 32 | 6 / 8 (dừng sớm) | 0,802    | 0,737      | 0,866 | 0,779          | 0,827   | 0,731    |

Mốc "luôn đoán nhãn phổ biến nhất" trên Google val là 0,170.

So với model chỉ học VLSP ở Lần 2, trên VLSP dev:

| Khía cạnh      | Lần 2 (chỉ VLSP) | lr 3e-5, batch 16 (VLSP + Google) |
| -------------- | ---------------- | --------------------------------- |
| Không gian     | 0,763            | 0,737                             |
| Giá            | 0,833            | 0,828                             |
| Chất lượng món | 0,596            | 0,627                             |
| Phục vụ        | 0,787            | 0,817                             |
| **Trung bình** | **0,745**        | **0,752**                         |

F1 từng nhãn của cấu hình tốt nhất trên Google val (số trong ngoặc là số review val có nhãn đó):

| Khía cạnh      | Không đề cập | Tích cực    | Trung tính | Tiêu cực   |
| -------------- | ------------ | ----------- | ---------- | ---------- |
| Không gian     | 0,955 (123)  | 0,942 (86)  | 0,400 (11) | 0,741 (29) |
| Giá            | 0,964 (134)  | 0,910 (75)  | 0,829 (21) | 0,889 (19) |
| Chất lượng món | 0,703 (23)   | 0,926 (158) | 0,659 (40) | 0,731 (28) |
| Phục vụ        | 0,930 (84)   | 0,951 (104) | 0,585 (20) | 0,889 (41) |

Cấu hình lr 2e-5, batch 16 đã chạy hai lần với cùng seed (lần trên máy bị thu hồi và lần này): lần trước tốt nhất ở epoch 4 với 0,797, lần này ở epoch 7 với 0,798. Điểm gần như bằng nhau nhưng đường đi khác nhau, vì một số phép tính trên GPU không cho kết quả giống hệt nhau giữa các lần chạy.

### Hiểu kết quả này ra sao

Cấu hình lr 3e-5, batch 16 tốt nhất trên Google val (0,813), hơn cấu hình gốc lr 2e-5, batch 16 khoảng 0,015. Đây là điều thấy trong số liệu, nhưng mới là một seed. Chênh lệch giữa các cấu hình (0,776 đến 0,813) chỉ lớn hơn độ lệch giữa hai lần chạy cùng cấu hình một chút, nên Lần 10 chạy thêm 2 seed để kiểm tra.

Hai xu hướng thấy ở cả hai mức lr:

- **Batch 16 tốt hơn batch 32** ở lr 2e-5 (0,798 so với 0,776). Ở lr 3e-5 thì gần bằng nhau (0,813 so với 0,802). Phỏng đoán: với 3.919 review, batch 32 chỉ có khoảng 123 bước học mỗi epoch, ít hơn một nửa so với batch 16, nên trong 8 epoch model học chưa đủ. Dấu hiệu ủng hộ: cấu hình lr 2e-5, batch 32 vẫn tăng điểm đến epoch cuối.
- **lr 3e-5 tốt hơn lr 2e-5** ở cả hai batch. Học nhanh hơn một chút bù được số epoch ít.

Thêm review Google không làm model kém đi trên VLSP: điểm VLSP dev trung bình 0,752, nhỉnh hơn 0,745 của Lần 2, dù model lần này được chọn theo Google val chứ không phải theo VLSP dev như Lần 2. Chất lượng món tăng từ 0,596 lên 0,627 và phục vụ từ 0,787 lên 0,817. Phỏng đoán là review Google có nhiều câu chê hơn hẳn VLSP (Lần 5), nên model học được nhãn tiêu cực tốt hơn. Không gian lại giảm từ 0,763 xuống 0,737. Cách kiểm tra chắc chắn là Lần 11: train cùng cấu hình chỉ với VLSP, chấm trên cùng hai tập.

Điểm yếu còn lại vẫn là nhãn trung tính: chỉ 0,400 ở không gian và 0,585 ở phục vụ trên Google val. Nhãn này rất hiếm (11 và 20 review val), nên đoán đúng thêm một hai câu là điểm đổi nhiều.

### Điều chỉnh tiếp theo và lý do

Chọn lr 3e-5, batch 16 làm cấu hình chính, và chạy lại với seed 13 và 2026 (Lần 10) để xem điểm 0,813 có ổn định không. Nếu điểm trung bình 3 seed rơi xuống dưới khoảng 0,80, tức ngang cấu hình gốc, thì chọn lr 3e-5 là nhờ may mắn của seed 42.

Chưa thử lr cao hơn nữa hay batch nhỏ hơn: lưới trong kế hoạch là 4 cấu hình, và nhãn trung tính hiếm là vấn đề dữ liệu, chỉnh lr không giải quyết được. Cũng chưa tăng số epoch, vì cấu hình tốt nhất đã tự dừng sớm ở epoch 8.

## Lần 10 · 2026-12-11 · Chạy lại cấu hình tốt nhất với seed 13 và 2026

### Tại sao cần chạy lần này

Mỗi cấu hình ở Lần 9 chỉ chạy một seed (số cố định cho phần ngẫu nhiên, như thứ tự xáo dữ liệu và khởi tạo lớp phân loại). Ở Lần 3, hai lần chạy gần như giống nhau mà điểm từng khía cạnh lệch tới 0,04, nên một seed chưa đủ để chắc cấu hình thắng là thắng thật. Chạy thêm 2 seed cho biết điểm dao động bao nhiêu chỉ do may rủi.

### Chạy như thế nào

Cấu hình có macro-F1 Google val cao nhất ở Lần 9 được chạy lại với seed 13 và seed 2026, mọi thứ khác giữ nguyên. Script tự chọn cấu hình này ngay sau khi 4 lần chạy của Lần 9 xong. Cùng máy T4, cùng dữ liệu, cùng notebook.

### Kết quả

Macro-F1 tại epoch tốt nhất của cấu hình lr 3e-5, batch 16 với 3 seed. Kết quả lưu trong `models/phobert-vg-lr3e5-b16`, `models/phobert-vg-lr3e5-b16-s13` và `models/phobert-vg-lr3e5-b16-s2026`, mã md5 khớp với bản trên Colab.

Trên Google val:

| Seed            | Epoch tốt nhất | Trung bình | Không gian | Giá   | Chất lượng món | Phục vụ |
| --------------- | -------------- | ---------- | ---------- | ----- | -------------- | ------- |
| 42              | 6              | 0,813      | 0,760      | 0,898 | 0,755          | 0,839   |
| 13              | 7              | 0,812      | 0,720      | 0,850 | 0,834          | 0,842   |
| 2026            | 7              | 0,811      | 0,728      | 0,891 | 0,800          | 0,823   |
| **Trung bình ± độ lệch chuẩn** | | **0,812 ± 0,001** | 0,736 ± 0,021 | 0,880 ± 0,026 | 0,796 ± 0,040 | 0,835 ± 0,010 |

Trên VLSP dev:

| Seed            | Trung bình | Không gian | Giá   | Chất lượng món | Phục vụ |
| --------------- | ---------- | ---------- | ----- | -------------- | ------- |
| 42              | 0,752      | 0,737      | 0,828 | 0,627          | 0,817   |
| 13              | 0,753      | 0,737      | 0,852 | 0,622          | 0,802   |
| 2026            | 0,749      | 0,741      | 0,848 | 0,589          | 0,817   |
| **Trung bình ± độ lệch chuẩn** | **0,751 ± 0,002** | 0,738 ± 0,002 | 0,843 ± 0,013 | 0,613 ± 0,021 | 0,812 ± 0,009 |

### Hiểu kết quả này ra sao

Điểm trung bình rất ổn định: 3 seed cho 0,811 đến 0,813 trên Google val và 0,749 đến 0,753 trên VLSP dev. Vì vậy 0,813 của Lần 9 không phải nhờ may mắn của seed 42. Điểm trung bình 3 seed (0,812) vẫn hơn cấu hình gốc lr 2e-5, batch 16 (0,798) khoảng 0,014, gấp nhiều lần độ lệch giữa các seed. Phải lưu ý cấu hình gốc chỉ có một seed, nên khoảng cách này là ước lượng.

Điểm từng khía cạnh dao động nhiều hơn hẳn điểm trung bình: chất lượng món trên Google val đi từ 0,755 đến 0,834, độ lệch chuẩn 0,040. Lý do là Google val chỉ có 249 review và các nhãn hiếm chỉ vài chục review. Model đoán đúng thêm vài câu ở khía cạnh này thì lại sai thêm vài câu ở khía cạnh khác, nên điểm trung bình gần như không đổi. Khi so khía cạnh giữa hai model, chênh lệch dưới khoảng 0,04 chưa nói lên được gì.

### Điều chỉnh tiếp theo và lý do

Chốt cấu hình lr 3e-5, batch 16. Chọn checkpoint seed 42 (`models/phobert-vg-lr3e5-b16`) làm model chính cho các bước hiệu chỉnh độ tin cậy và chọn ngưỡng, vì đó là seed đã định trước trong kế hoạch. Không chọn seed có điểm val cao nhất: chọn theo val giữa các seed chỉ là chọn theo may rủi, và ba seed gần như bằng nhau. Hướng khác là lấy trung bình dự đoán của cả 3 seed (ensemble), nhưng khi chạy demo phải chạy 3 model, chậm gấp 3 lần trên laptop, nên chưa làm.

## Lần 11 · 2026-12-11 · Train lại bản chỉ dùng VLSP với cùng cấu hình

### Tại sao cần chạy lần này

Để biết review Google giúp được bao nhiêu, cần một model chỉ học VLSP nhưng được chọn và chấm giống hệt model VLSP + Google. Model Lần 2 không dùng làm mốc được, vì nó được chọn theo VLSP dev, khác cấu hình, và chưa được chấm trên Google val.

### Chạy như thế nào

Train chỉ trên VLSP train (2.921 review), với cấu hình tốt nhất của Lần 9 và seed 42. Chọn epoch theo macro-F1 trên Google val, theo dõi VLSP dev, giống Lần 9. So với model VLSP + Google cùng cấu hình, cùng seed thì chỉ khác dữ liệu train, nên chênh lệch là do review Google.

### Kết quả

Kết quả lưu ở `models/phobert-v-lr3e5-b16`, mã md5 khớp với bản trên Colab. Log đầy đủ của cả 7 lần chạy ở Lần 9, 10 và 11 lưu ở `models/colab-grid-2026-12-11/`. Máy Colab đã được xóa sau khi tải xong.

Cùng cấu hình lr 3e-5, batch 16, seed 42, cùng cách chọn epoch theo Google val, chỉ khác dữ liệu train:

| Tập        | Khía cạnh      | Chỉ VLSP (2.921 review) | VLSP + Google (3.919 review) | Chênh lệch |
| ---------- | -------------- | ----------------------- | ---------------------------- | ---------- |
| Google val | Không gian     | 0,685                   | 0,760                        | +0,075     |
| Google val | Giá            | 0,878                   | 0,898                        | +0,020     |
| Google val | Chất lượng món | 0,660                   | 0,755                        | +0,095     |
| Google val | Phục vụ        | 0,793                   | 0,839                        | +0,046     |
| Google val | **Trung bình** | **0,754**               | **0,813**                    | **+0,059** |
| VLSP dev   | Không gian     | 0,739                   | 0,737                        | −0,002     |
| VLSP dev   | Giá            | 0,836                   | 0,828                        | −0,008     |
| VLSP dev   | Chất lượng món | 0,617                   | 0,627                        | +0,010     |
| VLSP dev   | Phục vụ        | 0,785                   | 0,817                        | +0,032     |
| VLSP dev   | **Trung bình** | **0,744**               | **0,752**                    | **+0,008** |

Cả hai model đều tốt nhất ở epoch 6 trên 8.

Những nhãn tăng nhiều nhất trên Google val khi thêm review Google: chất lượng món "không đề cập" từ 0,571 lên 0,703, chất lượng món tiêu cực từ 0,588 lên 0,731, không gian tiêu cực từ 0,667 lên 0,741, và giá trung tính từ 0,723 lên 0,829.

### Hiểu kết quả này ra sao

Thêm 998 review Google làm macro-F1 trên Google val tăng 0,059, từ 0,754 lên 0,813. Mức tăng này gấp hơn 50 lần độ lệch giữa các seed đo ở Lần 10 (0,001), nên review Google thật sự giúp model đoán review Google tốt hơn. Tăng nhiều nhất ở chất lượng món (+0,095) và không gian (+0,075). Phỏng đoán là review Google có cách viết khác VLSP (ngắn hơn, nhiều tiếng lóng, chê thẳng hơn) và có nhiều câu chê hơn (Lần 5), nên model học thêm được nhiều kiểu câu chê. Số liệu ủng hộ phỏng đoán này: các nhãn tiêu cực tăng rõ.

Trên VLSP dev, hai model gần như ngang nhau (0,744 và 0,752). Review Google không làm model quên cách đọc review VLSP. Model chỉ dùng VLSP lần này đạt 0,744 trên VLSP dev, gần bằng 0,745 của Lần 2, dù được chọn theo Google val chứ không theo VLSP dev, nên cấu hình mới (lr 3e-5) không làm kết quả trên VLSP kém đi.

Giới hạn của so sánh: mỗi bên chỉ có một seed, và Google val chỉ có 5 quán. Mức tăng trên Google val vẫn có thể co lại khi đo trên Google test (5 quán khác), nhưng khó biến mất hẳn vì nó lớn hơn nhiều so với độ dao động giữa các seed.

### Điều chỉnh tiếp theo và lý do

Dùng model VLSP + Google (`models/phobert-vg-lr3e5-b16`) làm model chính. Giữ model chỉ VLSP (`models/phobert-v-lr3e5-b16`) làm cấu hình (1) cho bảng đánh giá cuối trên tập test ở tuần 4, theo kế hoạch t41. Không tuning thêm trước bước hiệu chỉnh và chọn ngưỡng (Lần 12), vì điểm yếu còn lại là nhãn trung tính rất hiếm, cần thêm dữ liệu chứ chỉnh tham số không giải quyết được.

## Lần 12 · 2026-12-11 · Hiệu chỉnh độ tin cậy và chọn ngưỡng cho từng khía cạnh

### Tại sao cần chạy lần này

Hệ thống sẽ giữ dự đoán của PhoBERT khi model đủ chắc chắn, và chuyển các khía cạnh không chắc sang ChatGPT. Muốn vậy, con số "độ tin cậy" của model phải đáng tin: khi model nói 80% thì phải đúng khoảng 8 trên 10 lần. Model mạng nơ-ron thường quá tự tin hoặc thiếu tự tin, nên cần hiệu chỉnh trước (temperature scaling: chia đầu ra của model cho một số T rồi mới tính xác suất. T > 1 làm model bớt tự tin, T < 1 làm model tự tin hơn). Sau đó mới đặt ngưỡng: độ tin cậy trên ngưỡng thì tin PhoBERT, dưới ngưỡng thì hỏi ChatGPT.

### Chạy như thế nào

- Model: `models/phobert-vg-lr3e5-b16` (seed 42, Lần 9 và 10). Dữ liệu: dự đoán của model trên Google val (249 review, `val_logits.npz` lưu ở epoch tốt nhất). Không dùng tập test.
- Script `src/calibrate.py`. Mỗi khía cạnh có một T riêng, chọn sao cho NLL nhỏ nhất (NLL: trung bình của −log xác suất model gán cho nhãn đúng, càng nhỏ càng tốt). Đo ECE trước và sau (ECE: chia dự đoán thành 15 nhóm theo độ tin cậy, rồi lấy trung bình độ chênh giữa độ tin cậy và tỷ lệ đúng thật của từng nhóm, càng nhỏ càng tốt).
- Chọn ngưỡng theo kế hoạch: thử từ 0,50 đến 0,95, bước 0,05. Chọn ngưỡng nhỏ nhất sao cho phần PhoBERT giữ lại đúng ít nhất 90%, và phần chuyển sang ChatGPT không quá 30%. Chọn ngưỡng nhỏ nhất để gọi ChatGPT ít nhất có thể, vì mỗi lần gọi tốn tiền và thời gian.
- Chưa có matplotlib trong `.venv` nên lần này chưa vẽ reliability diagram và đồ thị đánh đổi. Số liệu đầy đủ vẫn lưu trong `models/phobert-vg-lr3e5-b16/calibration.json`.
- T và ngưỡng được chọn trên chính Google val, tập đã dùng để chọn epoch và cấu hình. Vì vậy các con số dưới đây lạc quan hơn thực tế. Đánh giá thật làm trên Google test ở tuần 4.

### Kết quả

Temperature scaling trên Google val (249 review). Kết quả lưu ở `models/phobert-vg-lr3e5-b16/calibration.json`:

| Khía cạnh      | T     | NLL trước | NLL sau | ECE trước | ECE sau | Accuracy |
| -------------- | ----- | --------- | ------- | --------- | ------- | -------- |
| Không gian     | 0,817 | 0,371     | 0,357   | 0,060     | 0,025   | 0,900    |
| Giá            | 0,723 | 0,303     | 0,270   | 0,088     | 0,043   | 0,932    |
| Chất lượng món | 0,843 | 0,459     | 0,449   | 0,054     | 0,057   | 0,843    |
| Phục vụ        | 0,793 | 0,328     | 0,311   | 0,068     | 0,040   | 0,904    |

Ngưỡng đã chọn:

| Khía cạnh      | Ngưỡng | PhoBERT giữ lại | Đúng trong phần giữ lại | Chuyển ChatGPT | Đạt mục tiêu |
| -------------- | ------ | --------------- | ----------------------- | -------------- | ------------ |
| Không gian     | 0,50   | 245 (98,4%)     | 90,6%                   | 1,6%           | có           |
| Giá            | 0,50   | 244 (98,0%)     | 94,7%                   | 2,0%           | có           |
| Chất lượng món | 0,80   | 190 (76,3%)     | 90,5%                   | 23,7%          | có           |
| Phục vụ        | 0,50   | 244 (98,0%)     | 91,8%                   | 2,0%           | có           |

Tính chung cả 4 khía cạnh, khoảng 7,3% số ô (review × khía cạnh) được chuyển sang ChatGPT.

Đánh đổi ở chất lượng món, khía cạnh duy nhất cần ngưỡng cao:

| Ngưỡng | Đúng trong phần giữ lại | Macro-F1 phần giữ lại | Chuyển ChatGPT |
| ------ | ----------------------- | --------------------- | -------------- |
| 0,50   | 85,4%                   | 0,770                 | 3,6%           |
| 0,65   | 89,0%                   | 0,836                 | 12,0%          |
| 0,70   | 89,3%                   | 0,834                 | 17,3%          |
| 0,75   | 89,6%                   | 0,833                 | 19,3%          |
| 0,80   | 90,5%                   | 0,849                 | 23,7%          |
| 0,85   | 90,4%                   | 0,821                 | 33,3%          |
| 0,90   | 94,2%                   | 0,865                 | 45,0%          |

### Hiểu kết quả này ra sao

T nhỏ hơn 1 ở cả 4 khía cạnh, tức model đang thiếu tự tin chứ không quá tự tin: nó đoán đúng nhiều hơn mức độ tin cậy nó báo. Điều này hợp với việc train có tăng trọng số cho nhãn hiếm, vì trọng số đó kéo xác suất về phía các nhãn hiếm, làm xác suất của nhãn được chọn thấp đi. Sau hiệu chỉnh, ECE giảm khoảng một nửa ở không gian, giá và phục vụ. Ở chất lượng món ECE gần như không đổi (0,054 thành 0,057), dù NLL vẫn giảm. Với 249 review chia vào 15 nhóm, mỗi nhóm có ít mẫu, nên thay đổi ECE nhỏ như vậy chưa đáng tin.

Ba khía cạnh không gian, giá, phục vụ đã đúng trên 90% ngay ở ngưỡng thấp nhất, nên gần như không cần ChatGPT. Chất lượng món là khía cạnh khó nhất (accuracy 84,3%, thấp nhất trong 4 khía cạnh), và phải chuyển gần một phần tư số review mới đạt 90%. Bảng đánh đổi cho thấy từ ngưỡng 0,65 đến 0,85, tỷ lệ đúng chỉ tăng từ 89,0% lên khoảng 90,5%, trong khi số review phải chuyển tăng gần gấp đôi. Mục tiêu 90% nằm đúng ở chỗ đường cong gần như phẳng, nên ngưỡng 0,80 rất nhạy với vài review: ở 0,85 tỷ lệ đúng còn giảm nhẹ so với 0,80.

Mọi con số ở đây đo trên cùng tập val dùng để chọn model, T và ngưỡng, và tập này chỉ có 5 quán. Tỷ lệ đúng trên test có thể thấp hơn vài phần trăm.

### Điều chỉnh tiếp theo và lý do

Dùng 4 ngưỡng trên làm cấu hình ban đầu cho hệ thống kết hợp (0,50 / 0,50 / 0,80 / 0,50). Với chất lượng món, có thể hạ ngưỡng xuống 0,65 (đúng 89,0%, chỉ chuyển 12%) nếu chi phí ChatGPT quan trọng hơn 1,5 điểm phần trăm độ chính xác. Quyết định này nên đưa ra ở bước t34, khi đã đo ChatGPT trả lời đúng bao nhiêu trên chính những review bị chuyển. Nếu ChatGPT đúng không hơn 85% trên các review đó thì chuyển sang nó cũng không lợi gì.

Chưa có reliability diagram và đồ thị đánh đổi vì thiếu matplotlib. Sau khi cài matplotlib vào `.venv`, chạy lại `python src/calibrate.py --run models/phobert-vg-lr3e5-b16` sẽ ra cùng số liệu và thêm 2 hình trong `reports/figures/`.

## Lần 13 · 2026-12-13 · Vẽ reliability diagram và đồ thị đánh đổi cho Lần 12

### Tại sao cần chạy lần này

Lần 12 chưa vẽ được hai hình vì `.venv` thiếu matplotlib. Hai hình này giúp trình bày bằng mắt điều mà bảng số đã nói: reliability diagram (biểu đồ so độ tin cậy model báo với tỷ lệ đúng thật, model hiệu chỉnh tốt thì các cột nằm sát đường chéo) cho thấy model thiếu tự tin trước hiệu chỉnh và sát đường chéo hơn sau hiệu chỉnh; đồ thị đánh đổi cho thấy ngưỡng tăng thì tỷ lệ đúng phần giữ lại và tỷ lệ chuyển ChatGPT thay đổi thế nào, nhất là ở chất lượng món.

### Chạy như thế nào

Đã cài matplotlib 3.11.2 vào `.venv`. Chạy lại `python src/calibrate.py --run models/phobert-vg-lr3e5-b16`, không đổi gì khác: cùng model seed 42, cùng `val_logits.npz` trên Google val (249 review), cùng cách chọn T và ngưỡng. Không train lại và không dùng tập test. Số liệu T, ECE và ngưỡng phải trùng Lần 12; nếu lệch thì có lỗi trong script hoặc dữ liệu.

### Kết quả

Script chạy xong không lỗi, ra hai hình:

- `reports/figures/phobert-vg-lr3e5-b16_reliability.png`: reliability diagram của 4 khía cạnh, hàng trên trước hiệu chỉnh, hàng dưới sau hiệu chỉnh.
- `reports/figures/phobert-vg-lr3e5-b16_thresholds.png`: đồ thị đánh đổi, trục ngang là tỷ lệ chuyển sang ChatGPT, trục dọc là accuracy phần PhoBERT giữ lại, vòng tròn đánh dấu ngưỡng đã chọn.

`calibration.json` mới trùng hoàn toàn với bản của Lần 12 (so từng khoá sau khi sắp xếp). T, ECE và ngưỡng giữ nguyên: T 0,817 / 0,723 / 0,843 / 0,793, ngưỡng 0,50 / 0,50 / 0,80 / 0,50.

### Hiểu kết quả này ra sao

Hình reliability cho thấy điều bảng số đã nói. Trước hiệu chỉnh, ở các nhóm độ tin cậy từ 0,6 trở lên, phần lớn cột cao hơn đường chéo, tức model đúng nhiều hơn mức nó báo (thiếu tự tin). Sau hiệu chỉnh, các cột ở vùng 0,8–1,0 nằm sát đường chéo hơn. Các cột ở vùng độ tin cậy thấp nhảy lên xuống rất mạnh (có cột 1,0 cạnh cột 0,3) vì mỗi nhóm chỉ có vài review; đó là nhiễu do mẫu ít, không phải dấu hiệu model hỏng.

Hình đánh đổi cho thấy đường của chất lượng món nằm thấp hơn hẳn ba khía cạnh kia và có một đoạn phẳng từ khoảng 12% đến 33% tỷ lệ chuyển. Đây là lý do ngưỡng 0,80 nhạy: dịch ngưỡng trong đoạn này làm số review phải chuyển thay đổi nhiều nhưng accuracy gần như không đổi.

### Điều chỉnh tiếp theo và lý do

Không đổi cấu hình. Hai hình được dùng cho báo cáo (mục t25, t26 của kế hoạch). Bước tiếp theo vẫn như Lần 12: đo ChatGPT trên các review bị chuyển để quyết ngưỡng chất lượng món.

## Lần 14 · 2026-12-13 · Kiểm tra code dự đoán mới trên Google val, chưa gọi LLM

### Tại sao cần chạy lần này

Từ đây model chạy trong chương trình qua `src/predict.py` (CPU), chứ không qua notebook trên Colab (GPU). Trước khi gắn ChatGPT vào, cần chắc code mới đọc review giống hệt lúc train: nạp đúng trọng số, tách từ giống, chia đúng T từng khía cạnh. Nếu code dự đoán lệch thì mọi số đo của hệ thống kết hợp phía sau đều sai, mà lỗi kiểu này không báo lỗi, chỉ làm điểm thấp đi một cách khó hiểu.

### Chạy như thế nào

- Lệnh: `python src/evaluate_hybrid.py --no-llm` trên `models/phobert-vg-lr3e5-b16` (seed 42), Google val 249 review. Máy tính cá nhân, CPU, không gọi mạng. Không dùng tập test.
- Kiểm tra 1: tính lại xác suất từ cột `Review_segmented` rồi so với `val_logits.npz` mà notebook lưu lúc train. Tiêu chí: nhãn đoán khớp ít nhất 99% số ô ở mỗi khía cạnh. Không đòi khớp tuyệt đối, vì lúc train tính bằng fp16 trên GPU, giờ tính bằng fp32 trên CPU, nên vài ô sát ranh giới có thể đổi.
- Kiểm tra 2: lấy văn bản gốc (`text_raw`), chạy lại làm sạch và tách từ, so với `Review_segmented`. Kiểm tra này cho biết web demo, vốn nhận văn bản gốc, có đọc review giống lúc train không.
- Với `--no-llm` và chưa có cache, mọi ô dưới ngưỡng bị tính là "cần kiểm duyệt" và giữ nhãn PhoBERT, nên macro-F1 kết hợp lúc này bằng macro-F1 PhoBERT. Con số cần xem là macro-F1 PhoBERT, phải xấp xỉ 0,813 của Lần 9, và số ô bị chuyển, phải khớp 7,3% của Lần 12.

### Kết quả

Chạy trên CPU khoảng 1 phút. Kết quả lưu ở `models/phobert-vg-lr3e5-b16/hybrid_val.json`.

Kiểm tra 1, so với `val_logits.npz` sau khi chia T:

| Khía cạnh      | Nhãn đoán khớp | Lệch xác suất lớn nhất |
| -------------- | -------------- | ---------------------- |
| Không gian     | 100%           | 0,00103                |
| Giá            | 100%           | 0,00196                |
| Chất lượng món | 100%           | 0,00143                |
| Phục vụ        | 100%           | 0,00125                |

Kiểm tra 2: tách từ lại văn bản gốc ra đúng `Review_segmented` ở cả 249/249 review.

Macro-F1 PhoBERT trên Google val: không gian 0,760, giá 0,898, chất lượng món 0,755, phục vụ 0,839, trung bình **0,813**, trùng Lần 9.

Số ô dưới ngưỡng (sẽ hỏi LLM): không gian 4, giá 5, chất lượng món 59, phục vụ 4, tổng 72 ô trong 70 review. Nếu hạ ngưỡng chất lượng món xuống 0,65 thì còn 43 ô, và chỉ 43 review phải gọi LLM. Vùng [0,65; 0,80) của chất lượng món có 29 ô.

### Hiểu kết quả này ra sao

Code dự đoán mới cho ra cùng kết quả với notebook: mọi nhãn trùng và xác suất chỉ lệch ở chữ số thứ ba, đúng mức chênh do fp16 trên GPU so với fp32 trên CPU. Bước tách từ trong chương trình cũng giống hệt lúc chuẩn bị dữ liệu, nên web demo nhận văn bản gốc vẫn đọc review như lúc train.

Lần 12 đếm 73 ô dưới ngưỡng, lần này 72: phục vụ còn 4 thay vì 5. Một ô có xác suất rất sát 0,50 đã nhích qua ngưỡng do mức lệch 0,001 nói trên. Chênh một ô không ảnh hưởng kết luận, nhưng cho thấy ngưỡng tính trên val vốn nhạy với những ô sát ranh giới.

### Điều chỉnh tiếp theo và lý do

Code đã đáng tin, chuyển sang Lần 15: gọi LLM thật cho 72 ô này. Không cần sửa gì trong code dự đoán.

## Lần 15 · 2026-12-13 · Hệ thống kết hợp PhoBERT + LLM trên Google val

### Tại sao cần chạy lần này

Lần 12 chọn ngưỡng chỉ dựa trên PhoBERT, với giả định rằng ChatGPT xử lý các ô khó tốt hơn PhoBERT. Giả định này chưa được đo. Lần này trả lời ba câu hỏi: hệ thống kết hợp có hơn PhoBERT đơn thuần không; trên đúng các ô bị chuyển, LLM đúng bao nhiêu so với PhoBERT; và với chất lượng món, nên giữ ngưỡng 0,80 hay hạ xuống 0,65 (Lần 12 đã nêu: nếu LLM đúng không hơn khoảng 85% trên các ô đó thì chuyển sang nó không lợi gì).

### Chạy như thế nào

- Lệnh: `python src/evaluate_hybrid.py` (có gọi LLM), cùng model, cùng 249 review Google val, cùng ngưỡng 0,50 / 0,50 / 0,80 / 0,50 trong `src/hybrid_config.json`. Không dùng tập test.
- LLM: model `gpt-5.6-luna` qua API yescale, temperature 0, prompt phiên bản v1 trong `src/llm.py`. System prompt gồm định nghĩa 4 nhãn, phạm vi 4 khía cạnh và bảng ca khó từ hướng dẫn gán nhãn; thêm 4 ví dụ mẫu (few-shot: cho model xem vài cặp câu hỏi và câu trả lời đúng trước khi hỏi thật) lấy từ hướng dẫn gán nhãn, không lấy từ Google val. Mỗi review chỉ gọi một lần, hỏi gộp các khía cạnh dưới ngưỡng, gửi văn bản gốc chưa tách từ.
- LLM trả nhãn kèm mức chắc chắn high / medium / low. Nhận high và medium; low, JSON hỏng, nhãn lạ hoặc lỗi API thì ô thành "cần kiểm duyệt" và khi chấm điểm lấy nhãn PhoBERT.
- Ngưỡng 0,65 cho chất lượng món được tính từ cùng các lần gọi: ô món có xác suất trong [0,65; 0,80) giữ nhãn PhoBERT. Đây là xấp xỉ, vì nếu chạy thật ở 0,65 thì prompt sẽ không hỏi món cho các review đó, câu trả lời cho khía cạnh khác có thể hơi khác.
- Khoảng 70 lần gọi. Kết quả LLM được cache để chạy lại không tốn thêm.
- Lưu ý phương pháp: Google val đã dùng để chọn epoch, T và ngưỡng; giờ dùng tiếp để chọn 0,80 hay 0,65. Số liệu lần này vì vậy lạc quan hơn thực tế, số chính thức sẽ lấy từ test ở tuần 4.

### Kết quả

70 lần gọi LLM, không lần nào lỗi, không ô nào bị đánh "cần kiểm duyệt" (LLM không trả mức low lần nào). Tổng 89.618 token vào, 5.756 token ra; độ trễ trung bình 2,35 giây, lâu nhất 4,34 giây. Kết quả lưu ở `models/phobert-vg-lr3e5-b16/hybrid_val.json` và cache `llm_cache_val_v1.json` cùng thư mục.

Macro-F1 trên Google val:

| Khía cạnh      | PhoBERT | Kết hợp (món 0,80) | Kết hợp (món 0,65) |
| -------------- | ------- | ------------------ | ------------------ |
| Không gian     | 0,760   | 0,759              | 0,759              |
| Giá            | 0,898   | 0,904              | 0,904              |
| Chất lượng món | 0,755   | **0,850**          | 0,838              |
| Phục vụ        | 0,839   | 0,844              | 0,844              |
| **Trung bình** | 0,813   | **0,839**          | 0,836              |

Trên đúng các ô bị chuyển sang LLM:

| Khía cạnh      | Số ô | LLM đúng | PhoBERT đúng |
| -------------- | ---- | -------- | ------------ |
| Không gian     | 4    | 50%      | 50%          |
| Giá            | 5    | 60%      | 20%          |
| Chất lượng món | 59   | 81,4%    | 64,4%        |
| Phục vụ        | 4    | 50%      | 25%          |

Riêng chất lượng món, vùng độ tin cậy [0,65; 0,80): 29 ô, LLM đúng 79,3%, PhoBERT cũng đúng 79,3%.

Số review phải gọi LLM: 70 với ngưỡng món 0,80, 43 với ngưỡng 0,65.

### Hiểu kết quả này ra sao

Hệ thống kết hợp hơn PhoBERT đơn thuần 0,026 macro-F1 (0,813 lên 0,839), và gần như toàn bộ phần tăng đến từ chất lượng món (0,755 lên 0,850). Trên 59 ô món bị chuyển, LLM đúng 81,4% trong khi PhoBERT chỉ đúng 64,4%: đúng như kỳ vọng, các ô PhoBERT không chắc là các ô nó hay sai, và LLM sửa được một phần. Ba khía cạnh còn lại chỉ có 4–5 ô bị chuyển, nên tỷ lệ đúng ở đó (50%, 60%) là con số trên quá ít mẫu, chưa nói lên được LLM tốt hay kém ở các khía cạnh đó.

Mức 81,4% thấp hơn mốc 85% nêu ở Lần 12, nhưng vẫn hơn hẳn PhoBERT trên cùng ô, nên chuyển sang LLM vẫn có lợi. Mốc 85% ở Lần 12 đặt ra khi chưa biết PhoBERT đúng bao nhiêu trên chính các ô này; so trực tiếp trên cùng ô là cách so công bằng hơn.

Câu hỏi 0,80 hay 0,65: trong vùng [0,65; 0,80), LLM và PhoBERT đúng bằng nhau (79,3%). Phần lợi của LLM nằm ở các ô món dưới 0,65, nơi PhoBERT kém hơn nhiều. Hạ ngưỡng xuống 0,65 chỉ mất 0,003 macro-F1 trung bình (0,839 xuống 0,836), chênh lệch tương đương một hai ô trên 249 review, trong khi số review phải gọi LLM giảm từ 70 xuống 43 (ít hơn 39%). Đây là điều thấy trong số liệu; với 29 ô, kết luận "LLM không hơn PhoBERT trong vùng này" vẫn có thể đổi khi thêm dữ liệu.

Lưu ý: số liệu tính trên val đã dùng để chọn mọi thứ trước đó, nên 0,839 là lạc quan. Cột 0,65 còn là xấp xỉ, vì các câu trả lời LLM được sinh khi prompt có hỏi cả món.

### Điều chỉnh tiếp theo và lý do

Đề xuất hạ ngưỡng chất lượng món xuống 0,65 theo tiêu chí đã đặt trước khi chạy: giữ 0,80 chỉ khi nó hơn 0,65 ít nhất 0,005 macro-F1 **và** LLM đúng hơn PhoBERT trong vùng [0,65; 0,80). Cả hai điều kiện đều không đạt (chênh 0,003, và hai bên bằng nhau 79,3%). Chờ nhóm xác nhận rồi mới sửa `src/hybrid_config.json`; sau đó cấu hình được chốt cho tuần 4, không chỉnh thêm.

Chưa đổi prompt hay ngưỡng của ba khía cạnh kia: mỗi khía cạnh chỉ có 4–5 ô bị chuyển, quá ít để biết thay đổi có giúp không, và thử nhiều phiên bản prompt trên cùng val chỉ làm số liệu val lạc quan thêm.

Cập nhật 2026-12-13: nhóm đã xác nhận ngưỡng chất lượng món 0,65. `src/hybrid_config.json` giờ là 0,50 / 0,50 / 0,65 / 0,50, prompt v1, model `gpt-5.6-luna`. Đây là cấu hình chốt cho đánh giá trên tập test ở tuần 4; từ đây không chỉnh ngưỡng, prompt hay model nữa.

## Lần 16 · 2026-12-13 · Đánh giá cuối trên tập test (VLSP test và Google test)

### Tại sao cần chạy lần này

Mọi con số trước đây đều đo trên Google val và VLSP dev, hai tập đã dùng để chọn epoch, cấu hình, T, ngưỡng và cả ngưỡng 0,65 ở Lần 15, nên chúng lạc quan. Tập test chưa được đụng tới lần nào, nên điểm trên test mới cho biết hệ thống làm tốt đến đâu với review chưa từng thấy. Lần này cũng trả lời câu hỏi chính của đồ án: hệ thống kết hợp có đáng hơn dùng một mình PhoBERT hoặc một mình ChatGPT không.

### Chạy như thế nào

- Cấu hình được khoá trước khi chạy: commit có tag `v1.0`, `src/hybrid_config.json` với ngưỡng 0,50 / 0,50 / 0,65 / 0,50, prompt v1, model LLM `gpt-5.6-luna`. Chạy đúng một lần; sau khi thấy kết quả không chỉnh gì nữa. Nếu có lần gọi LLM lỗi mạng thì chỉ chạy lại để gọi bù đúng các ô đó (cache giữ các câu trả lời đã có), không đổi cấu hình.
- Lệnh: `python src/evaluate_test.py --workers 4`.
- Hai tập: VLSP test 500 review (`data/aspects/vlsp2018_test.csv`) và Google test 245 review của 5 quán chưa xuất hiện ở train hay val (`data/raw/google_split/google_test.csv`).
- Bốn cấu hình:
  1. PhoBERT chỉ học VLSP (`models/phobert-v-lr3e5-b16`).
  2. PhoBERT học VLSP + Google (`models/phobert-vg-lr3e5-b16`).
  3. ChatGPT xử lý toàn bộ: mỗi review một lần gọi, hỏi cả 4 khía cạnh, dùng nhãn ChatGPT trả về bất kể mức chắc chắn; ô không có nhãn hợp lệ tính là sai.
  4. Hệ thống kết hợp: PhoBERT (cấu hình 2) giữ các ô đủ chắc, các ô dưới ngưỡng hỏi ChatGPT; ô "cần kiểm duyệt" chấm bằng nhãn PhoBERT.
- PhoBERT đọc cột đã tách từ như lúc train. ChatGPT đọc văn bản gốc với Google, và cột `Review` đã làm sạch với VLSP (bộ VLSP trong repo không giữ bản gốc).
- Chỉ số vận hành (t42): tỷ lệ ô chuyển ChatGPT, tỷ lệ ô cần kiểm duyệt, số token, độ trễ mỗi lần gọi (đo khi chạy 4 luồng song song nên có thể cao hơn khi một người dùng gọi lẻ), thời gian PhoBERT mỗi review trên CPU (chỉ tính model, không tính tách từ).
- Khoảng 745 lần gọi cho cấu hình 3, cộng một phần cho cấu hình 4 (các review hỏi đủ 4 khía cạnh dùng chung câu trả lời).
- Ghi chú: trong lúc viết script, một lệnh kiểm tra đã in số dòng, tên cột và phân bố nhãn của hai file test (không in văn bản, không tính điểm). Việc này không ảnh hưởng cấu hình, vì cấu hình đã chốt từ Lần 15 dựa trên val.

### Kết quả

Chạy xong không lỗi: 842 lần gọi LLM (500 + 245 của cấu hình 3, cộng 97 lần riêng của cấu hình 4), không lần nào lỗi, không ô nào có nhãn không hợp lệ, không ô nào bị đánh "cần kiểm duyệt". Chạy trên commit `d789b1c` (tag `v1.0`), `src/` không có thay đổi chưa commit. Số liệu tổng hợp lưu ở `reports/test_results.json`; dự đoán từng ô (không có văn bản) ở `models/test_eval/predictions_{vlsp,google}.csv`.

Macro-F1 trung bình 4 khía cạnh:

| Cấu hình                 | VLSP test (500) | Google test (245) |
| ------------------------ | --------------- | ----------------- |
| 1. PhoBERT chỉ VLSP      | 0,712           | 0,751             |
| 2. PhoBERT VLSP + Google | 0,690           | 0,822             |
| 3. ChatGPT toàn bộ       | 0,692           | **0,912**         |
| 4. Kết hợp               | **0,718**       | 0,833             |

Từng khía cạnh, Google test:

| Cấu hình                 | Không gian | Giá   | Chất lượng món | Phục vụ |
| ------------------------ | ---------- | ----- | -------------- | ------- |
| 1. PhoBERT chỉ VLSP      | 0,723      | 0,823 | 0,733          | 0,726   |
| 2. PhoBERT VLSP + Google | 0,807      | 0,864 | 0,862          | 0,755   |
| 3. ChatGPT toàn bộ       | 0,847      | 0,901 | 0,935          | 0,967   |
| 4. Kết hợp               | 0,807      | 0,864 | 0,908          | 0,754   |

Từng khía cạnh, VLSP test:

| Cấu hình                 | Không gian | Giá   | Chất lượng món | Phục vụ |
| ------------------------ | ---------- | ----- | -------------- | ------- |
| 1. PhoBERT chỉ VLSP      | 0,727      | 0,788 | 0,588          | 0,747   |
| 2. PhoBERT VLSP + Google | 0,712      | 0,757 | 0,556          | 0,734   |
| 3. ChatGPT toàn bộ       | 0,706      | 0,801 | 0,578          | 0,685   |
| 4. Kết hợp               | 0,717      | 0,770 | 0,633          | 0,751   |

Chỉ số vận hành (t42). Độ trễ đo khi chạy 4 luồng song song; thời gian PhoBERT chỉ tính model trên CPU, không tính tách từ:

| Chỉ số                              | Kết hợp, VLSP | ChatGPT toàn bộ, VLSP | Kết hợp, Google | ChatGPT toàn bộ, Google |
| ----------------------------------- | ------------- | --------------------- | --------------- | ----------------------- |
| Ô chuyển sang ChatGPT               | 4,0%          | 100%                  | 2,6%            | 100%                    |
| Số lần gọi                          | 74 / 500 review | 500                 | 23 / 245 review | 245                     |
| Token vào / ra trung bình mỗi review | 212 / 14     | 1.407 / 214           | 119 / 8         | 1.209 / 133             |
| Độ trễ mỗi lần gọi, trung bình (p95) | 2,5 s (3,2 s) | 3,2 s (4,3 s)        | 2,4 s (2,8 s)   | 2,6 s (3,4 s)           |
| Ô cần kiểm duyệt                    | 0%            | –                     | 0%              | –                       |

PhoBERT trên CPU mất khoảng 120 ms mỗi review VLSP và 55–65 ms mỗi review Google (review Google ngắn hơn).

### Hiểu kết quả này ra sao

**Trên Google test, ChatGPT xử lý toàn bộ tốt nhất, hơn hệ thống kết hợp 0,079.** Đây là điều thấy rõ trong số liệu và đi ngược giả định ban đầu của đồ án, rằng ChatGPT chỉ cần cho các ô khó. Chênh lệch lớn nhất ở phục vụ (0,967 so với 0,754) và không gian (0,847 so với 0,807). Hệ thống kết hợp chỉ chuyển 2,6% số ô, nên gần như giữ nguyên điểm của PhoBERT ở ba khía cạnh ngưỡng 0,50; phần tăng duy nhất là chất lượng món (0,862 lên 0,908), khía cạnh có ngưỡng cao hơn. Lý do: PhoBERT thường sai mà vẫn rất chắc. Ví dụ thấy trong lúc thử demo: câu mỉa mai "phục vụ nhanh đến mức tô bún chưa kịp nguội đã bị dọn mất" được PhoBERT gán tích cực với độ tin cậy trên ngưỡng, nên không bao giờ được chuyển sang ChatGPT. Ngưỡng chỉ cứu được những ô PhoBERT tự biết mình không chắc.

**Trên VLSP test, kết quả ngược lại:** ChatGPT toàn bộ chỉ 0,692, thấp hơn cả PhoBERT chỉ VLSP (0,712), và hệ thống kết hợp cao nhất (0,718). Phỏng đoán: nhãn VLSP theo quy ước riêng của bộ dữ liệu (12 khía cạnh chi tiết, gộp lại thành 4 bằng quy tắc của nhóm) và có nhiễu (đã ghi trong các lần trước), nên ChatGPT đọc theo nghĩa thông thường sẽ lệch quy ước; còn PhoBERT học thẳng từ nhãn VLSP nên khớp quy ước hơn. Cách kiểm tra: lấy các ô ChatGPT và nhãn VLSP khác nhau, đọc lại xem bên nào hợp hướng dẫn gán nhãn của nhóm hơn (phân tích lỗi t43).

**PhoBERT VLSP + Google kém PhoBERT chỉ VLSP trên VLSP test** (0,690 so với 0,712), trong khi trên VLSP dev hai bản gần như ngang nhau (Lần 11: 0,752 so với 0,744). Thêm review Google giúp mạnh trên Google (+0,071) nhưng làm giảm nhẹ trên VLSP test. Chưa rõ nguyên nhân; có thể do chọn epoch theo Google val. Chênh 0,02 trên 500 review với một seed chưa đủ để kết luận chắc.

**Chi phí:** hệ thống kết hợp tốn khoảng 10 lần ít token hơn ChatGPT toàn bộ (119 so với 1.209 token vào mỗi review Google), và chỉ khoảng 1 trong 10 review phải chờ gọi mạng 2–3 giây; phần còn lại trả lời trong khoảng 0,1 giây trên CPU. Đó là lợi thế thật của hệ thống kết hợp, nhưng phải đánh đổi khoảng 0,08 macro-F1 trên review Google.

**Một thiếu sót trong cách làm:** ở Lần 15 chỉ so hệ thống kết hợp với PhoBERT, chưa đo ChatGPT toàn bộ trên Google val. Nếu đo ở bước đó thì đã thấy ChatGPT mạnh hơn và có thể chọn ngưỡng cao hơn hoặc đổi thiết kế ngay trên val. Giờ đã thấy kết quả test nên không được chỉnh cấu hình theo test nữa; số liệu trên là kết quả cuối của cấu hình v1.0.

### Điều chỉnh tiếp theo và lý do

Không chỉnh cấu hình: kết quả test là kết quả cuối. Các việc còn lại:

- Phân tích lỗi (t43) trên Google test: nhóm các ô hệ thống kết hợp sai theo loại (mỉa mai, phủ định, so sánh, nhầm "không đề cập" với "trung tính", nhãn có thể sai), và xem riêng các ô PhoBERT sai mà vẫn chắc ở phục vụ.
- Trên VLSP: so các ô ChatGPT và nhãn VLSP khác nhau để kiểm tra phỏng đoán về quy ước nhãn.
- Hướng cải tiến nên nêu trong báo cáo, kèm lý do, không thực hiện trên test hiện tại: (1) đo ChatGPT toàn bộ trên val rồi chọn lại ngưỡng theo tiêu chí chi phí và độ chính xác; (2) ngưỡng riêng cao hơn cho phục vụ, khía cạnh PhoBERT kém nhất trên Google; (3) nếu chi phí không phải ràng buộc chính thì ChatGPT toàn bộ là lựa chọn chính xác nhất cho review Google Maps.

## Lần 17 · 2026-12-13 · Phân tích lỗi trên tập test

### Tại sao cần chạy lần này

Lần 16 cho thấy hai điều cần giải thích: trên Google test, ChatGPT toàn bộ hơn hệ thống kết hợp 0,079 (lệch nhiều nhất ở phục vụ), và trên VLSP test thì ngược lại. Phân tích lỗi trả lời: hệ thống kết hợp sai vì những kiểu câu nào, có bao nhiêu lỗi là do PhoBERT sai mà vẫn chắc (ngưỡng không bắt được), và phần chênh trên VLSP có phải do ChatGPT lệch quy ước nhãn VLSP không. Đây là việc t43 của kế hoạch, dùng cho mục phân tích lỗi của báo cáo. Không chỉnh model hay cấu hình theo kết quả này.

### Chạy như thế nào

- Dữ liệu: `models/test_eval/predictions_{google,vlsp}.csv` của Lần 16, nối với văn bản review (Google: `text_raw`; VLSP: cột `Review`). Không gọi lại model hay ChatGPT.
- Google test: lấy mọi ô hệ thống kết hợp sai (nhãn dự đoán khác nhãn người gán), đếm theo khía cạnh, theo cặp (nhãn đúng → nhãn đoán), theo nguồn (PhoBERT hay ChatGPT) và theo độ tin cậy PhoBERT. Đọc khoảng 50 ô sai, gán mỗi ô vào một nhóm lỗi: mỉa mai, phủ định, so sánh, nhiều khía cạnh trong câu, nhầm "không đề cập" với "trung tính", thiếu ngữ cảnh, nhãn người gán có thể sai.
- VLSP test: lấy các ô ChatGPT khác nhãn VLSP, đọc một mẫu khoảng 30 ô, xếp vào: ChatGPT sai, nhãn VLSP theo quy ước khác hướng dẫn của nhóm, nhãn VLSP có thể sai.
- Bản có trích review Google đặt ở `models/test_eval/error_analysis.md` (không đưa lên git vì review Google không được đưa lên repo). Nhật ký này chỉ ghi số đếm và kết luận.

### Kết quả

Bản đầy đủ có ví dụ: `models/test_eval/error_analysis.md` (không đưa lên git). Việc xếp nhóm do một người đọc, nên mang tính chủ quan.

**Google test: 62 ô hệ thống kết hợp sai trên 980 ô.** Không gian 23, phục vụ 21, chất lượng món 11, giá 7. 57 ô sai là do PhoBERT giữ lại vì đủ chắc (18 ô có độ tin cậy từ 0,9, 27 ô từ 0,7 đến 0,9), chỉ 5 ô sai do ChatGPT. ChatGPT toàn bộ đoán đúng 48 trong 62 ô này. Phục vụ có 10 ô trung tính trong test và hệ thống sai 8 ô trong số đó.

| Nhóm lỗi | Số ô |
| --- | --- |
| Vừa khen vừa chê (theo hướng dẫn là trung tính, PhoBERT chọn một phía, hoặc ngược lại) | 23 |
| Gán cảm xúc cho khía cạnh không được nhắc (cảm xúc của khía cạnh khác lan sang) | 18 |
| Bỏ sót khía cạnh nói gián tiếp (giá qua số tiền, không gian qua nhạc to hay kín chỗ) | 12 |
| Mỉa mai, biểu tượng cảm xúc như "=))", góp ý gián tiếp | 4 |
| Khác (văn bản dài kiểu quảng cáo, lỗi chính tả) | 5 |

Khoảng 4–5 ô có nhãn người gán có thể chưa đúng (vẫn tính là lỗi).

**VLSP test: ChatGPT toàn bộ khác nhãn VLSP ở 461 ô trên 2.000.** Cặp nhiều nhất là chất lượng món VLSP tích cực → ChatGPT trung tính (169 ô). PhoBERT chỉ VLSP đúng 313 trong 461 ô đó. Đọc mẫu 30 ô: 10 ô ChatGPT theo đúng hướng dẫn của nhóm nhưng VLSP gán theo quy ước khác (thường là câu khen kèm chê nhẹ), 16 ô ChatGPT sai, 4 ô nhãn VLSP có thể sai.

### Hiểu kết quả này ra sao

Lỗi chính của hệ thống kết hợp trên review Google là "PhoBERT sai mà vẫn chắc": 45 trong 62 ô sai có độ tin cậy từ 0,7 trở lên, nên ngưỡng 0,50–0,65 không chuyển chúng sang ChatGPT, dù ChatGPT đúng phần lớn các ô đó. Đây là lý do chính khiến hệ thống kết hợp thua ChatGPT toàn bộ ở Lần 16. Nhóm lỗi lớn nhất là câu vừa khen vừa chê, đúng nhãn trung tính vốn hiếm trong dữ liệu train; vì macro-F1 tính đều 4 nhãn, vài ô trung tính sai đã kéo điểm phục vụ xuống mạnh.

Trên VLSP, phỏng đoán ở Lần 16 đúng một phần: phần lớn khác biệt nằm ở quy ước "vừa khen vừa chê là trung tính" của nhóm khác cách VLSP gán, nhưng ChatGPT cũng tự sai nhiều với review VLSP dài, nhất là gán cảm xúc cho khía cạnh không được nhắc. Điểm thấp của ChatGPT trên VLSP vì vậy do cả hai nguyên nhân.

### Điều chỉnh tiếp theo và lý do

Không chỉnh model hay cấu hình (đã thấy test). Các hướng cải thiện ghi để đưa vào báo cáo: chọn ngưỡng cao hơn cho phục vụ và không gian trên val, lấy ChatGPT toàn bộ làm mốc so sánh; thêm dữ liệu câu vừa khen vừa chê hoặc tăng trọng số nhãn trung tính; thêm ví dụ ranh giới phạm vi khía cạnh và các ca emoticon, góp ý gián tiếp vào hướng dẫn và few-shot.
