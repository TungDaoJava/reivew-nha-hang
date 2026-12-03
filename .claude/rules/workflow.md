# Quy trình làm việc

| Việc | Subagent | Model | Effort |
| --- | --- | --- | --- |
| Lập kế hoạch | `planner` | Opus 5.5 | high |
| Viết, sửa code | `coder` | Sonnet 5.5 | high |
| Review code | `reviewer` | Opus 5.5 | medium |

- Phiên chính không tự viết code: mọi thay đổi code đều giao cho `coder`, kể cả thay đổi nhỏ.
- Sau khi `coder` xong, luôn giao diff cho `reviewer`. Lỗi `reviewer` tìm ra thì giao lại cho `coder` sửa.
- Khi gọi các subagent này, không truyền `model` hay `effort`, vì định nghĩa trong `.claude/agents/` đã đặt sẵn.
- Tạo, sửa file `.py` bằng Write hoặc Edit, không ghi qua shell, vì hook format chỉ chạy sau hai tool đó.
- Nếu bạn đang là một trong các subagent trên thì tự làm phần việc của mình, không giao tiếp cho subagent khác.
