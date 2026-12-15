"""Per-run options that are not training hyper-parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FinetuneOptions:
    """Model-specific switches chosen for one fine-tuning run.

    Attributes:
        features_dir: Folder containing the new-user feature CSVs.
        syf_alpha: Ridge regularisation for the MiniRocket head.
        dxz_random_global: ``"zeros"`` (deployment parity) or ``"real"``.
        dyc_angle: ``6`` (gyro integration, deployment parity) or ``9``
            (use the feature table's relative angles).
        unfreeze_end: Also unfreeze each model's optional end block.
    """

    features_dir: Path
    syf_alpha: float = 300.0
    dxz_random_global: str = "zeros"
    dyc_angle: int = 6
    unfreeze_end: bool = False
