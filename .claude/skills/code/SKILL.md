---
name: code
description: Viết hoặc sửa code bằng subagent coder (Sonnet 5.5, high), rồi review bằng subagent reviewer (Opus 5.5, medium). Dùng khi có việc cần thay đổi code.
argument-hint: "[việc cần làm]"
---

Việc cần làm: $ARGUMENTS

Nếu dòng trên trống, lấy việc từ cuộc trò chuyện, chẳng hạn kế hoạch vừa được duyệt.

1. Chạy `git status --short` để biết những thay đổi có sẵn từ trước.
2. Gọi subagent `coder`. Nó không thấy cuộc trò chuyện này, nên ghi đủ yêu cầu, kế hoạch nếu có, file liên quan, tiêu chí hoàn thành và các file đang có thay đổi của việc khác.
3. Khi `coder` xong, gọi subagent `reviewer` với yêu cầu gốc và danh sách file `coder` đã đổi.
4. Nếu có lỗi đúng, gửi lại cho `coder` sửa rồi cho `reviewer` xem lại phần sửa. Tối đa hai vòng, còn lỗi thì báo người dùng.
5. Báo người dùng: đã đổi gì, kiểm tra ra sao, review tìm thấy gì. Chỉ commit khi người dùng yêu cầu.
