"""Restore model weights from the ``weights_backup`` manifest.

The fine-tune pipeline moves the original ``model.pt`` / ``*.pth`` /
``*.joblib`` to ``weights_backup/<model_id>/...`` before writing new weights.
This module copies the latest backup back and keeps a safety copy of the
current weights under ``weights_backup/_restore_previous/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .adjust import MODELS_JSON, resolve_model_id


def model_weight_files(model_id: str, config: dict, root: str | Path) -> list[Path]:
    """Return the concrete weight files referenced by one ``models.json`` entry.

    Parameters:
        model_id: Registry id.
        config: Parsed ``models.json``.
        root: Repository root.

    Returns:
        Existing-or-expected weight paths: ``<run>/model.pt`` for directory
        entries, the file itself for ``*.pth`` / ``*.joblib`` entries.

    Example:
        model_weight_files("dxz_seqonly", config, ROOT)
        # [ROOT / "dxz/moe_seqonly_best.pth"]
    """
    spec = config["models"][model_id]
    items = spec["path"] if isinstance(spec["path"], list) else [spec["path"]]
    files: list[Path] = []
    for item in items:
        path = Path(item)
        path = path if path.is_absolute() else Path(root) / path
        files.append(path / "model.pt" if path.is_dir() else path)
    return files


def restore_model(
    target: str | Path,
    *,
    backup_dir: str | Path = "weights_backup",
    root: str | Path = ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Restore the latest backup of every weight file of one model.

    Parameters:
        target: Registry id or weight/run path.
        backup_dir: Root containing ``manifest.json`` and the ``_bak`` files.
        root: Repository root.
        dry_run: Report what would be restored without copying.

    Returns:
        ``{"model_id", "restored", "no_backup", "dry_run"}``.

    Example:
        restore_model("dxz_seqonly", dry_run=True)
    """
    config = json.loads(Path(MODELS_JSON).read_text(encoding="utf-8-sig"))
    model_id = resolve_model_id(target, config, root)
    originals = model_weight_files(model_id, config, root)
    backup_root = Path(backup_dir)
    if not backup_root.is_absolute():
        backup_root = Path(root) / backup_root
    manifest_path = backup_root / "manifest.json"
    entries: list[dict[str, Any]] = []
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = list(payload.get("entries", []))
        except json.JSONDecodeError:
            entries = []

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    restored: list[dict[str, str]] = []
    no_backup: list[str] = []
    for original in originals:
        candidates = [
            entry
            for entry in entries
            if entry.get("model_id") == model_id
            and Path(str(entry.get("original", ""))) == original
        ]
        if not candidates:
            no_backup.append(str(original))
            continue
        latest = max(candidates, key=lambda entry: str(entry.get("timestamp", "")))
        backup = Path(str(latest.get("backup", "")))
        if not backup.is_absolute():
            backup = Path(root) / backup
        if not backup.is_file():
            no_backup.append(str(original))
            continue
        safety = ""
        if not dry_run:
            if original.exists():
                safety_path = (
                    backup_root
                    / "_restore_previous"
                    / model_id
                    / f"{original.stem}_{stamp}{original.suffix}"
                )
                safety_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, safety_path)
                safety = str(safety_path)
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, original)
        restored.append(
            {"original": str(original), "backup": str(backup), "safety_copy": safety}
        )
    return {
        "model_id": model_id,
        "restored": restored,
        "no_backup": no_backup,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    """Parse the CLI and restore one or more models.

    Parameters:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success).

    Example:
        main(["--model", "dxz_seqonly", "--dry-run"])
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", default=[], help="model id or weight/run path")
    parser.add_argument("--all", action="store_true", help="restore every registered model")
    parser.add_argument("--backup-dir", default="weights_backup")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    config = json.loads(Path(MODELS_JSON).read_text(encoding="utf-8-sig"))
    targets = list(config.get("models", {})) if args.all else args.model
    if not targets:
        parser.error("pass --model ID [ID ...] or --all")

    results = [
        restore_model(
            target,
            backup_dir=args.backup_dir,
            root=ROOT,
            dry_run=args.dry_run,
        )
        for target in targets
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if all(not result["restored"] for result in results):
        print(
            "没有找到可恢复的 _bak 备份；当前权重保持原样。",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
