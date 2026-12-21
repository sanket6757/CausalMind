"""Start CausalMind with one command:  python run.py   (then open http://localhost:8000)."""
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
os.chdir(BACKEND)                       # default SQLite database and storage live here
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT))
PORT = int(os.environ.get("PORT", "8000"))

try:
    import uvicorn
    import fastapi  # noqa: F401
except ImportError:
    sys.exit("Missing packages. Run:  pip install -r backend/requirements.txt")

if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    threading.Thread(target=lambda: (time.sleep(2.5), webbrowser.open(url)), daemon=True).start()
    print(f"\n  CausalMind is starting at {url}\n  Keep this window open. Press Ctrl+C to stop.\n")
    uvicorn.run("app.main:app", host="127.0.0.1", port=PORT, log_level="warning")
