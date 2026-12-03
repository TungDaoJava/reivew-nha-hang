"""Hook PostToolUse của Claude Code: format file .py vừa Write/Edit bằng `ruff format`.

Claude Code gọi: python .claude/hooks/format_python.py, JSON qua stdin
(đường dẫn file ở tool_input.file_path). Chỉ dùng thư viện chuẩn vì hook có thể
chạy bằng bất kỳ Python nào trên PATH, không nhất thiết là .venv.

Bỏ qua im lặng (exit 0) nếu không phải .py, file không còn, hoặc nằm ngoài repo / trong .venv.
Không có ruff hoặc ruff báo lỗi (ví dụ lỗi cú pháp): in lý do ra stderr và exit 2
để Claude thấy (với PostToolUse việc ghi file không bị hoàn tác).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_ruff() -> str | None:
    # ưu tiên ruff trong .venv của repo, sau đó mới tới PATH
    for rel in (".venv/Scripts/ruff.exe", ".venv/Scripts/ruff", ".venv/bin/ruff"):
        cand = ROOT / rel
        if cand.is_file():
            return str(cand)
    return shutil.which("ruff")


def fail(msg: str) -> None:
    # ghi thẳng UTF-8, không phụ thuộc codepage của console
    sys.stderr.buffer.write((msg.rstrip() + "\n").encode("utf-8"))
    sys.stderr.flush()
    sys.exit(2)


def main() -> None:
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        raw = data["tool_input"]["file_path"]
    except (ValueError, KeyError, TypeError):
        return
    if not isinstance(raw, str) or not raw.lower().endswith(".py"):
        return

    # resolve() trên Windows trả về đúng chữ hoa/thường thật của file
    path = Path(raw).resolve()
    if not path.is_file() or not path.is_relative_to(ROOT):
        return
    if any(part.lower() == ".venv" for part in path.relative_to(ROOT).parts):
        return

    ruff = find_ruff()
    if ruff is None:
        fail("format_python: không tìm thấy ruff (.venv hoặc PATH), bỏ qua format.")

    try:
        proc = subprocess.run(
            [ruff, "format", "--force-exclude", str(path)],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        # ruff có mặt nhưng không chạy được (hỏng, sai kiến trúc, không có quyền...)
        fail(f"format_python: không chạy được ruff ({ruff}): {e}")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"mã thoát {proc.returncode}"
        fail(f"format_python: ruff format lỗi với {path.relative_to(ROOT)}:\n{detail}")


if __name__ == "__main__":
    main()
