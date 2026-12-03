---
name: review
description: Review code bằng subagent reviewer riêng (Opus 5.5, medium). Dùng khi cần review thay đổi chưa commit, một commit, nhánh hoặc file.
argument-hint: "[file, commit hoặc nhánh]"
---

Phạm vi review: $ARGUMENTS

Nếu dòng trên trống, review mọi thay đổi chưa commit, gồm cả file mới chưa được git theo dõi.

Gọi subagent `reviewer` với phạm vi trên và mục đích của thay đổi nếu cuộc trò chuyện có nói. Báo lại các lỗi theo thứ tự nặng trước. Không sửa code, trừ khi người dùng yêu cầu: khi đó giao cho `coder`.
