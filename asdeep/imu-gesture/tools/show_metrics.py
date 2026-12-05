import json
from pathlib import Path

m = json.loads(Path("runs/20261105-234911/metrics.json").read_text(encoding="utf-8"))
for k, v in m.items():
    if k not in ("history", "per_class"):
        print(f"{k} = {v}")
print()
for name, d in m["per_class"].items():
    print(f'{name:<18} F1={d["f1"]:.3f}  P={d["precision"]:.3f}  R={d["recall"]:.3f}  n={d["support"]}')
