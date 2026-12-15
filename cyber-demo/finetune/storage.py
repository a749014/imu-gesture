"""Atomic weight replacement with ``_bak`` backups and a JSON manifest."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of one file.

    Parameters:
        path: File to hash.

    Returns:
        Lower-case hex digest, or an empty string when the file is absent.

    Example:
        digest = sha256_file("dxz/moe_seqonly_best.pth")
    """
    path = Path(path)
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup_target(
    original: str | Path, backup_root: str | Path, model_id: str, root: str | Path
) -> Path:
    """Build the ``_bak`` destination for one original weight file.

    The original path relative to the repository root is preserved under
    ``backup_root/model_id/``.  If a backup already exists, a timestamp is
    appended so old backups are never overwritten silently.

    Parameters:
        original: Weight file that will be replaced.
        backup_root: Destination root, e.g. ``weights_backup``.
        model_id: Registry id used as a sub-folder.
        root: Repository root for relativising ``original``.

    Returns:
        Backup path ending in ``<stem>_bak<.suffix>``.

    Example:
        backup_target(ROOT / "dxz/moe_seqonly_best.pth",
                      ROOT / "weights_backup", "dxz_seqonly", ROOT)
        # .../weights_backup/dxz_seqonly/dxz/moe_seqonly_best_bak.pth
    """
    original = Path(original)
    root = Path(root)
    try:
        relative = original.resolve().relative_to(root.resolve())
    except ValueError:
        # Outside the repository: keep the last few components so several
        # ``model.pt`` files from different run directories cannot collide.
        relative = Path(*original.parts[-3:]) if len(original.parts) >= 3 else Path(original.name)
    target = (
        Path(backup_root)
        / model_id
        / relative.parent
        / f"{original.stem}_bak{original.suffix}"
    )
    if target.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = target.with_name(f"{original.stem}_bak_{stamp}{original.suffix}")
    return target


class WeightTransaction:
    """Stage new weight files, move the originals to backups, then install.

    The transaction never destroys the original before the replacement exists:
    every new file is written to a ``.fttmp`` sibling first.  If any step fails,
    :meth:`rollback` restores the originals.

    Example:
        tx = WeightTransaction()
        tx.stage(original, lambda tmp: torch.save(payload, tmp))
        tx.commit({original: backup})
    """

    def __init__(self) -> None:
        self._staged: list[tuple[Path, Path]] = []
        self._moved: list[tuple[Path, Path]] = []
        self._installed: list[Path] = []

    def stage(self, original: str | Path, writer: Callable[[Path], None]) -> None:
        """Write a replacement next to ``original`` without touching it.

        Parameters:
            original: Existing weight path.
            writer: Callable receiving the temporary path and writing the new
                file there.

        Returns:
            None.

        Example:
            tx.stage(path, lambda tmp: torch.save(state, tmp))
        """
        original = Path(original)
        original.parent.mkdir(parents=True, exist_ok=True)
        temporary = original.with_name(original.name + ".fttmp")
        if temporary.exists():
            temporary.unlink()
        try:
            writer(temporary)
        except Exception:
            if temporary.exists():
                temporary.unlink()
            raise
        self._staged.append((original, temporary))

    def commit(self, backups: dict[Path, Path]) -> None:
        """Move originals to backups, then install the staged files.

        Parameters:
            backups: ``{original: backup_path}`` for every staged file.

        Raises:
            Exception: Re-raises the first failure after rolling back.

        Example:
            tx.commit({path: backup_target(path, "weights_backup", "m", ROOT)})
        """
        try:
            for original, _temporary in self._staged:
                backup = Path(backups[original])
                backup.parent.mkdir(parents=True, exist_ok=True)
                if original.exists():
                    shutil.move(str(original), str(backup))
                    self._moved.append((original, backup))
            for original, temporary in self._staged:
                os.replace(temporary, original)
                self._installed.append(original)
        except Exception:
            self.rollback()
            raise
        self._staged.clear()
        self._moved.clear()
        self._installed.clear()

    def rollback(self) -> None:
        """Remove installed files and restore every moved original.

        Example:
            try:
                tx.commit(backups)
            except Exception:
                raise
        """
        for original in reversed(self._installed):
            if original.exists():
                original.unlink()
        for original, backup in reversed(self._moved):
            if backup.exists():
                shutil.move(str(backup), str(original))
        for _original, temporary in self._staged:
            if temporary.exists():
                temporary.unlink()
        self._staged.clear()
        self._moved.clear()
        self._installed.clear()


def append_manifest(path: str | Path, entries: list[dict]) -> None:
    """Append fine-tuning entries to the backup manifest atomically.

    Parameters:
        path: ``weights_backup/manifest.json``.
        entries: JSON-serialisable records.

    Returns:
        None.

    Example:
        append_manifest("weights_backup/manifest.json", [{"model_id": "dxz"}])
    """
    path = Path(path)
    data: dict = {"entries": []}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {"entries": []}
    data.setdefault("entries", []).extend(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
