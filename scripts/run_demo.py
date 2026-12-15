"""Chạy demo ABSA bằng một lệnh, trên Windows và macOS/Linux. Chỉ dùng thư viện chuẩn.

    python scripts/run_demo.py            # Windows
    python3 scripts/run_demo.py           # macOS
    python scripts/run_demo.py --build    # build giao diện rồi chỉ chạy backend (cổng 8080)

Mặc định (dev): chạy backend (python của .venv, cổng 8080) và Vite dev server (cổng 5173), in
http://127.0.0.1:5173 khi backend sẵn sàng. Ctrl+C tắt cả hai tiến trình. Script không đọc .env;
backend tự nạp nó (xem .env.example).
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

for _s in (
    sys.stdout,
    sys.stderr,
):  # stdout chuyển hướng trên Windows mặc định là cp1252
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "app" / "frontend"
BACKEND_PORT, FRONT_PORT = 8080, 5173
READY_URL = f"http://127.0.0.1:{BACKEND_PORT}/api/results"
WAIT_SECONDS = 120
WIN = os.name == "nt"


def fail(msg: str):
    raise SystemExit(f"Lỗi: {msg}")


def venv_python() -> Path:
    p = ROOT / ".venv" / ("Scripts/python.exe" if WIN else "bin/python")
    if not p.is_file():
        fail(
            f"không thấy {p}. Tạo môi trường ảo theo README (mục Cài đặt):\n"
            "  python3 -m venv .venv && .venv/bin/pip install torch -r requirements.txt  (macOS)\n"
            "  python -m venv .venv  rồi cài torch và requirements.txt  (Windows)"
        )
    return p


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start(cmd, cwd) -> subprocess.Popen:
    """Mỗi tiến trình con một nhóm riêng, để Ctrl+C trên terminal chỉ tới script này."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    if WIN:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP
        return subprocess.Popen(cmd, cwd=cwd, env=env, creationflags=flags)
    return subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)


def stop(p: subprocess.Popen) -> None:
    """Tắt cả cây tiến trình con (taskkill /T trên Windows, killpg trên macOS/Linux)."""
    if p.poll() is not None:
        return
    if WIN:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True
        )
    else:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        if not WIN:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.wait()


def backend_ready() -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(READY_URL, timeout=2):
            return True
    except urllib.error.HTTPError:
        return True  # backend đã trả lời
    except (urllib.error.URLError, OSError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--build", action="store_true", help="build giao diện, chỉ chạy backend"
    )
    args = ap.parse_args()

    if sys.version_info < (3, 10):
        fail("cần Python 3.10 trở lên để chạy script này")
    py = venv_python()
    if not (ROOT / ".env").exists():
        print(
            "Cảnh báo: chưa có .env. Chép .env.example thành .env và điền LLM_API_KEY. "
            "Vẫn chạy được, nhưng ô PhoBERT chưa chắc sẽ thành 'Cần kiểm duyệt'."
        )
    missing = [t for t in ("node", "npm") if not shutil.which(t)]
    # macOS có sẵn stub /usr/bin/java khi chưa cài Java, nên chạy thử thay vì chỉ tìm trên PATH
    try:
        java_ok = (
            subprocess.run(["java", "-version"], capture_output=True).returncode == 0
        )
    except OSError:
        java_ok = False
    if not java_ok:
        missing.insert(0, "java")
    if missing:
        fail(
            f"không thấy {', '.join(missing)} trên PATH (cần Java 8 trở lên và Node 22.12 trở lên, hoặc 20.19+)"
        )
    ports = [BACKEND_PORT] if args.build else [BACKEND_PORT, FRONT_PORT]
    busy = [p for p in ports if port_busy(p)]
    if busy:
        fail(
            f"cổng {', '.join(map(str, busy))} đang bận, tắt chương trình đang dùng nó"
        )

    npm = shutil.which("npm")  # trên Windows là npm.cmd
    if not (FRONT / "node_modules").is_dir():
        print("Cài thư viện giao diện (npm install)...", flush=True)
        if subprocess.run([npm, "install"], cwd=FRONT).returncode:
            fail("npm install thất bại")
    if args.build:
        print("Build giao diện (npm run build)...", flush=True)
        if subprocess.run([npm, "run", "build"], cwd=FRONT).returncode:
            fail("npm run build thất bại")

    # SIGTERM (macOS) và CTRL_BREAK (Windows) cũng tắt sạch như Ctrl+C
    def interrupt(*_):
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)

    procs = {"backend": start([str(py), "app/backend/main.py"], ROOT)}
    try:
        if not args.build:
            vite = FRONT / "node_modules" / "vite" / "bin" / "vite.js"
            # gọi thẳng node, không qua npm, để tắt tiến trình con không sót trên Windows
            procs["vite"] = start([shutil.which("node"), str(vite)], FRONT)
        print(f"Chờ backend nạp model (tối đa {WAIT_SECONDS} giây)...", flush=True)
        deadline = time.time() + WAIT_SECONDS
        while not backend_ready():
            dead = [n for n, p in procs.items() if p.poll() is not None]
            if dead:
                fail(
                    f"{dead[0]} đã thoát (mã {procs[dead[0]].returncode}), xem log ở trên"
                )
            if time.time() > deadline:
                fail(f"backend chưa sẵn sàng sau {WAIT_SECONDS} giây")
            time.sleep(1)
        url = f"http://127.0.0.1:{BACKEND_PORT if args.build else FRONT_PORT}"
        print(f"\nDemo sẵn sàng: {url}  (Ctrl+C để dừng)", flush=True)
        while all(p.poll() is None for p in procs.values()):
            time.sleep(1)
        dead = [n for n, p in procs.items() if p.poll() is not None][0]
        print(f"{dead} đã thoát (mã {procs[dead].returncode}), tắt phần còn lại.")
    except KeyboardInterrupt:
        print("\nĐang dừng...")
    finally:
        for p in procs.values():
            stop(p)


if __name__ == "__main__":
    main()
