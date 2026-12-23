"""Day 4: one JSON line per request. It never stores the question, only what happened to it."""
import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path


class RequestLog:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()

    def write(self, **fields):
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "id": uuid.uuid4().hex[:12]}
        text = json.dumps(line | fields) + "\n"
        try:
            with self.lock:                              # two requests must not mix their lines
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(text)
        except OSError as e:                             # a full disk must not stop customers getting answers
            print(f"request log not writable: {e}", file=sys.stderr)
