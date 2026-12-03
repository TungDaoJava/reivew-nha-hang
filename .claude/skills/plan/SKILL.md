---
name: plan
description: Lập kế hoạch bằng subagent planner (Opus 5.5, high) trước khi viết code. Dùng khi việc cần nhiều bước hoặc chưa rõ cách làm.
argument-hint: "[việc cần lập kế hoạch]"
---

Việc cần lập kế hoạch: $ARGUMENTS

Nếu dòng trên trống, lấy việc từ cuộc trò chuyện.

Gọi subagent `planner`. Nó không thấy cuộc trò chuyện này, nên ghi đủ yêu cầu và các ràng buộc người dùng đã nêu. Trình bày kế hoạch cho người dùng và chờ họ duyệt. Chưa viết code. Khi được duyệt, làm tiếp theo skill `code`.
