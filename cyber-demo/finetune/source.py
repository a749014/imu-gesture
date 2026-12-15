"""Feature-table source: the only layer that knows the CSV layout.

``FeatureCsvSource`` reads the blank-line-grouped feature CSVs and turns them
into a model-agnostic :class:`WindowSource`:

* ``raw``        - ``(N, 400, 6)`` in m/s^2 + rad/s,
* ``angles_deg`` - ``(N, 400, 3)`` relative angles in degrees (optional),
* ``masks``      - ``active`` / ``loss`` masks,
* ``channels``   - every resolved sequence channel, and
* ``globals``    - every scalar column from the ``global_*`` files.

Model-specific input builders only consume this object, so a future feature
format change is isolated to this module plus ``feature_contract.json``.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .contracts import ChannelSpec, FeatureContract, FeatureContractError

G = 9.80665  # m/s^2 per g


@dataclass
class WindowSource:
    """Model-agnostic windows plus their labels and masks."""

    raw: np.ndarray
    labels: np.ndarray
    channels: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    globals: dict[str, np.ndarray]
    angles_deg: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Return the number of windows.

        Example:
            len(source)                         # 96
        """
        return int(len(self.labels))


class FeatureCsvSource:
    """Read a feature folder described by :class:`FeatureContract`.

    Parameters:
        folder: Directory containing the 11 feature CSV files.
        contract: Parsed contract; when omitted the default
            ``feature_contract.json`` next to the ``cyber-demo`` root is used.

    Example:
        source = FeatureCsvSource("features_new_user").load()
        source.raw.shape                        # (96, 400, 6)
    """

    def __init__(self, folder: str | Path, contract: FeatureContract) -> None:
        self.folder = Path(folder)
        self.contract = contract
        self._frames: dict[str, pd.DataFrame] = {}
        self._labels: np.ndarray | None = None

    def load(self) -> WindowSource:
        """Read the folder and return all windows.

        Returns:
            A :class:`WindowSource` with raw windows, labels, channels, masks,
            relative angles and global scalars.

        Raises:
            FeatureContractError: If the folder is missing, a required channel
                cannot be resolved, or row alignment/NaN checks fail.

        Example:
            source = FeatureCsvSource("features_new_user",
                                      FeatureContract.load("feature_contract.json")).load()
        """
        if not self.folder.is_dir():
            raise FeatureContractError(
                f"feature folder not found: {self.folder}. "
                "Run run_new_user_pipeline.py first or pass --features."
            )

        channels: dict[str, np.ndarray] = {}
        for name, spec in self.contract.channels.items():
            try:
                channels[name] = self._resolve(spec, name)
            except FeatureContractError:
                if name in self.contract.required_channels:
                    raise
                # Optional channels are simply absent; builders decide whether
                # they really need them (e.g. angle channels for dyc direct).
                continue

        labels = self._load_labels()
        self._check_alignment(channels, labels)

        window = self.contract.window
        if not channels:
            raise FeatureContractError("no sequence channels could be resolved")
        lin = np.stack(
            [channels[name] for name in ("lin_acc_x", "lin_acc_y", "lin_acc_z")],
            axis=2,
        ).astype(np.float64)
        gyro = np.stack(
            [channels[name] for name in ("gyro_x", "gyro_y", "gyro_z")],
            axis=2,
        ).astype(np.float64)
        # The adapters consume m/s^2 + rad/s; the tables store g + deg/s.
        raw = np.concatenate([lin * G, np.deg2rad(gyro)], axis=2).astype(np.float32)

        angles = None
        angle_names = ("angle_rel_x", "angle_rel_y", "angle_rel_z")
        if all(name in channels for name in angle_names):
            angles = np.stack([channels[name] for name in angle_names], axis=2).astype(
                np.float32
            )

        masks: dict[str, np.ndarray] = {}
        for name, spec in self.contract.masks.items():
            try:
                masks[name] = self._resolve(spec, name)
            except FeatureContractError:
                continue
        n = len(labels)
        masks.setdefault("active", np.ones((n, window), dtype=np.float32))
        masks.setdefault("loss", np.zeros((n, window), dtype=np.float32))

        globals_ = self._load_globals(n)
        meta = {
            "features_dir": str(self.folder.resolve()),
            "schema_version": self.contract.schema_version,
            "window": window,
            "fs": self.contract.fs,
            "n": n,
            "channels": sorted(channels),
            "global_columns": len(globals_),
        }
        return WindowSource(
            raw=raw,
            labels=labels,
            channels=channels,
            masks=masks,
            globals=globals_,
            angles_deg=angles,
            meta=meta,
        )

    # ------------------------------------------------------------------ #
    # CSV plumbing
    # ------------------------------------------------------------------ #
    def _frame(self, stem: str) -> pd.DataFrame:
        """Load one CSV once and cache it.

        Parameters:
            stem: File stem without ``.csv``, e.g. ``seq_lin_acc``.

        Returns:
            The frame with stripped column names.

        Raises:
            FeatureContractError: If the file is missing or has no
                ``MovementId`` column.

        Example:
            frame = source._frame("seq_lin_acc")
        """
        if stem in self._frames:
            return self._frames[stem]
        path = self.folder / f"{stem}.csv"
        if not path.is_file():
            raise FeatureContractError(f"missing feature file: {path.name}")
        frame = pd.read_csv(path, skip_blank_lines=True, encoding="utf-8-sig")
        frame.columns = [str(column).strip() for column in frame.columns]
        if "MovementId" not in frame.columns:
            raise FeatureContractError(f"{path.name} has no MovementId column")
        self._frames[stem] = frame
        return frame

    def _resolve(self, spec: ChannelSpec, name: str) -> np.ndarray:
        """Resolve one logical channel to an ``(N, window)`` array.

        Files and patterns are tried in order, so a renamed file only needs a
        new candidate in ``feature_contract.json``.

        Parameters:
            spec: Candidate files/patterns for the channel.
            name: Logical name used in error messages.

        Returns:
            Float32 matrix ``(N, window)``.

        Raises:
            FeatureContractError: If no candidate matches.

        Example:
            values = source._resolve(spec, "lin_acc_x")
        """
        attempts: list[str] = []
        closest_frame: pd.DataFrame | None = None
        closest_stem = ""
        for stem, pattern in zip(spec.files, spec.patterns):
            path = self.folder / f"{stem}.csv"
            if not path.is_file():
                attempts.append(f"{path.name} (missing file)")
                continue
            frame = self._frame(stem)
            if closest_frame is None:
                closest_frame = frame
                closest_stem = stem
            columns = self.contract.expand(pattern)
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                attempts.append(
                    f"{path.name} :: {pattern} (missing {missing[0]} .. {missing[-1]})"
                )
                continue
            return frame[columns].to_numpy(np.float32)

        available = sorted(path.stem for path in self.folder.glob("*.csv"))
        hint = ""
        if closest_frame is not None:
            bases = sorted({column.rsplit("_", 1)[0] for column in closest_frame.columns})
            close = difflib.get_close_matches(name, bases, n=3, cutoff=0.5)
            if close:
                hint = f"; closest columns in {closest_stem}.csv: {close}"
        raise FeatureContractError(
            f"cannot resolve channel {name!r}. Tried: " + ", ".join(attempts)
            + f". Available files: {available}{hint}"
        )

    def _load_labels(self) -> np.ndarray:
        """Read ``MovementId`` from the first sequence frame.

        Returns:
            Integer labels ``(N,)``.

        Raises:
            FeatureContractError: If no sequence file exists or labels are
                empty/non-positive.

        Example:
            labels = source._load_labels()
        """
        if self._labels is not None:
            return self._labels
        for stem in ("seq_lin_acc", "seq_gyro", "seq_angle_rel"):
            path = self.folder / f"{stem}.csv"
            if path.is_file():
                labels = self._frame(stem)["MovementId"].to_numpy(np.int64)
                if len(labels) == 0:
                    raise FeatureContractError(f"{path.name} contains no rows")
                if (labels < 1).any():
                    raise FeatureContractError(
                        f"{path.name} has MovementId < 1; expected 1..10"
                    )
                self._labels = labels
                return labels
        raise FeatureContractError(
            "no sequence CSV found (need seq_lin_acc.csv or seq_gyro.csv)"
        )

    def _check_alignment(
        self, channels: dict[str, np.ndarray], labels: np.ndarray
    ) -> None:
        """Verify every resolved channel has the expected row count.

        Parameters:
            channels: Resolved ``{name: (N, window)}`` arrays.
            labels: Reference labels.

        Raises:
            FeatureContractError: If a channel length disagrees.

        Example:
            source._check_alignment(channels, labels)
        """
        for name, values in channels.items():
            if len(values) != len(labels):
                raise FeatureContractError(
                    f"channel {name!r} has {len(values)} rows but MovementId has "
                    f"{len(labels)}; check the CSV row alignment"
                )
            if values.ndim != 2 or values.shape[1] != self.contract.window:
                raise FeatureContractError(
                    f"channel {name!r} has shape {values.shape}; expected "
                    f"(N, {self.contract.window})"
                )

    def _load_globals(self, n: int) -> dict[str, np.ndarray]:
        """Read every scalar column from the ``global_*`` CSVs.

        Parameters:
            n: Expected row count.

        Returns:
            ``{column: (N,)}``; columns from missing files are skipped.

        Example:
            globals_ = source._load_globals(96)
        """
        out: dict[str, np.ndarray] = {}
        for stem in self.contract.global_files:
            path = self.folder / f"{stem}.csv"
            if not path.is_file():
                continue
            frame = self._frame(stem)
            if len(frame) != n:
                raise FeatureContractError(
                    f"{path.name} has {len(frame)} rows but MovementId has {n}"
                )
            for column in frame.columns:
                if column == "MovementId":
                    continue
                out[column] = frame[column].to_numpy(np.float32)
        return out
