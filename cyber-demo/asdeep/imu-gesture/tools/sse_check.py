import json, threading, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8765"
body = Path("data/real/subj01_t001_swipe_up.csv").read_bytes()

events = []
def reader():
    req = urllib.request.Request(BASE + "/api/stream")
    with urllib.request.urlopen(req, timeout=8) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if line.startswith("data:"):
                ev = json.loads(line[5:].strip())
                if ev.get("kind") in ("detect", "start", "stop"):
                    events.append(ev)
                if ev.get("kind") == "detect":
                    return

t = threading.Thread(target=reader, daemon=True); t.start()
time.sleep(0.5)
req = urllib.request.Request(BASE + "/api/replay_csv", data=body, method="POST")
urllib.request.urlopen(req, timeout=10).read()
t.join(timeout=6)
print("events:", events)
