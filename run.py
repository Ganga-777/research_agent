"""Starts the backend and the dashboard together. Stop both with Ctrl+C.

Used on Windows, on an Oracle Cloud VM and on Render. Settings (all optional, also read from .env):
  PORT           dashboard port, default 8501 (Render sets this itself)
  FRONTEND_HOST  dashboard address, default 127.0.0.1 (this computer only)
  BACKEND_PORT   API port, default 8000. The API always stays on 127.0.0.1.
"""

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
PORT = os.getenv("PORT", "8501")
FRONTEND_HOST = os.getenv("FRONTEND_HOST", "127.0.0.1")
BACKEND_PORT = os.getenv("BACKEND_PORT", "8000")
BACKEND_URL = f"http://127.0.0.1:{BACKEND_PORT}"

BACKEND = [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", BACKEND_PORT]
FRONTEND = [
    sys.executable, "-m", "streamlit", "run", "frontend/app.py",
    "--server.port", PORT, "--server.address", FRONTEND_HOST, "--server.headless", "true",
]  # fmt: skip


def wait_for_backend(process: subprocess.Popen) -> None:
    for _ in range(120):
        if process.poll() is not None:
            sys.exit(f"The backend stopped while starting. Is port {BACKEND_PORT} already in use?")
        try:
            urllib.request.urlopen(f"{BACKEND_URL}/health", timeout=2).close()
            return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    sys.exit("The backend did not start within a minute.")


def frontend_environment() -> dict[str, str]:
    """The dashboard never needs the API keys, so its process does not get them."""
    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "TAVILY_API_KEY")}
    return {**environment, "BACKEND_URL": BACKEND_URL}


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how Render and systemd stop the app
    processes: list[subprocess.Popen] = []
    try:
        processes.append(subprocess.Popen(BACKEND, cwd=ROOT))
        wait_for_backend(processes[0])
        processes.append(subprocess.Popen(FRONTEND, cwd=ROOT, env=frontend_environment()))
        print(f"\nAI Research Assistant: http://localhost:{PORT}  (Ctrl+C to stop)\n", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(1)
        sys.exit("Part of the app stopped, so the rest was stopped too.")
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
