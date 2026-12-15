"""Optional ``models.json`` policies after fine-tuning.

The default policy is ``none``: the new weights keep the original file name and
path, so the existing entries already load them.  ``append`` and ``replace``
are available when the user wants an explicit ``<model_id>_ft`` entry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def apply_policy(
    models_json: str | Path,
    model_id: str,
    policy: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Apply one ``models.json`` policy and return what was done.

    Parameters:
        models_json: Path to ``models.json``.
        model_id: Existing registry id.
        policy: ``"none"``, ``"append"`` or ``"replace"``.
        metadata: Fine-tuning summary stored under ``fine_tuned``.

    Returns:
        ``{"policy": ..., "model_id": ..., "new_id": ...}`` describing the
        change; ``none`` performs no file write.

    Raises:
        KeyError: If ``model_id`` is not present.
        ValueError: If ``policy`` is unknown.

    Example:
        apply_policy("models.json", "dxz_seqonly", "none", {"epochs": 10})
    """
    if policy == "none":
        return {"policy": "none", "model_id": model_id, "new_id": model_id}
    path = Path(models_json)
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    models = config.get("models", {})
    if model_id not in models:
        raise KeyError(f"models.json has no entry {model_id!r}")
    entry = dict(models[model_id])
    entry["fine_tuned"] = metadata

    if policy == "append":
        new_id = f"{model_id}_ft"
        entry["name"] = f"{entry.get('name', model_id)} (FT)"
        models[new_id] = entry
        result = {"policy": "append", "model_id": model_id, "new_id": new_id}
    elif policy == "replace":
        models[model_id] = entry
        result = {"policy": "replace", "model_id": model_id, "new_id": model_id}
    else:
        raise ValueError(f"unknown json policy: {policy}")

    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    return result
