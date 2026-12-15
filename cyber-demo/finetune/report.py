"""Fine-tuning report writer."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def write_report(
    report_dir: str | Path, model_id: str, payload: dict
) -> Path:
    """Write one timestamped JSON report.

    Parameters:
        report_dir: Destination folder, e.g. ``finetune_reports``.
        model_id: Registry id used in the file name.
        payload: JSON-serialisable report.

    Returns:
        The report path.

    Example:
        path = write_report("finetune_reports", "dxz_seqonly", {"metrics": {}})
    """
    folder = Path(report_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = folder / f"{model_id}_{stamp}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return path
