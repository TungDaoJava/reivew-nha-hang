# Nhật ký train và test

| Lần | Ngày       | Thay đổi chính                  | Kết quả chính                | Kết luận                    |
| --- | ---------- | ------------------------------- | ---------------------------- | --------------------------- |
| 1   | 2026-12-05 | Thêm id quán, lọc review Google | Còn 1.492 review của 30 quán | Sẵn sàng gán thử 298 review |
| 2   | 2026-12-05 | Train PhoBERT chỉ dùng VLSP     | Macro-F1 dev 0,745           | Dùng làm mốc so sánh, chưa tuning |
| 3   | 2026-12-05 | Tăng số epoch tối đa lên 12     | Macro-F1 dev 0,747           | Gần như bằng Lần 2, không cần học lâu hơn |
| 4   | 2026-12-07 | Tính kappa 298 review gán thử   | Kappa 0,886–0,950            | Đạt, sửa hướng dẫn lên bản 2 |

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
