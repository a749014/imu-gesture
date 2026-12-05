import os
from pathlib import Path

ROOT = Path('.').resolve()
SKIP = {'.git', '__pycache__'}


def count(p: Path) -> tuple[int, int]:
    files = 0
    size = 0
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = [d for d in dirnames
                       if d not in SKIP and not os.path.isjunction(os.path.join(dirpath, d))]
        for f in filenames:
            try:
                size += (Path(dirpath) / f).stat().st_size
                files += 1
            except OSError:
                pass
    return files, size


def walk(d: Path, depth: int, prefix: str = '') -> None:
    try:
        entries = list(d.iterdir())
    except OSError:
        return
    dirs = sorted([x for x in entries if x.is_dir() and x.name not in SKIP],
                  key=lambda x: (x.name in {'data', 'runs'} and 0 or 1, x.name))
    for i, sub in enumerate(dirs):
        last = i == len(dirs) - 1
        files, size = count(sub)
        mb = size / 1024 / 1024
        tag = f'{files} files, {mb:.0f} MB' if files else '空/链接'
        print(f'{prefix}{"└─ " if last else "├─ "}{sub.name}/  ({tag})')
        if depth > 1:
            walk(sub, depth - 1, prefix + ('   ' if last else '│  '))


print(f'{ROOT.name}/')
walk(ROOT, 2)
