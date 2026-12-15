"""Load and validate the declarative feature-table contract.

The contract is a small JSON document (``feature_contract.json``) describing
where each logical channel lives.  Keeping it outside Python means a renamed
column or a new file only needs a contract edit, not a code edit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class FeatureContractError(RuntimeError):
    """Raised when a feature folder cannot satisfy the declared contract."""


class InputBuildError(RuntimeError):
    """Raised when a model-specific input builder cannot assemble its tensors."""


@dataclass(frozen=True)
class ChannelSpec:
    """Candidate file names and column patterns for one logical channel.

    Attributes:
        files: CSV stems to try, in priority order.
        patterns: Column patterns aligned with ``files``; ``{i:04d}`` is
            formatted with the sample index.
    """

    files: tuple[str, ...]
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class FeatureContract:
    """Parsed ``feature_contract.json`` with convenience lookups."""

    path: Path
    schema_version: int
    window: int
    fs: float
    channels: dict[str, ChannelSpec]
    required_channels: frozenset[str]
    masks: dict[str, ChannelSpec]
    global_files: tuple[str, ...]
    units: dict[str, str]
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "FeatureContract":
        """Read and validate one contract file.

        Parameters:
            path: JSON file written in the layout documented by
                ``feature_contract.json``.

        Returns:
            A parsed :class:`FeatureContract`.

        Raises:
            FeatureContractError: If the file is missing, malformed, or has an
                unsupported schema version.

        Example:
            contract = FeatureContract.load("feature_contract.json")
            contract.window                            # 400
        """
        contract_path = Path(path)
        if not contract_path.is_file():
            raise FeatureContractError(f"feature contract not found: {contract_path}")
        try:
            data = json.loads(contract_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FeatureContractError(f"invalid feature contract {contract_path}: {exc}") from exc

        version = int(data.get("schema_version", 0))
        if version != 1:
            raise FeatureContractError(
                f"unsupported feature contract schema_version={version}; expected 1"
            )
        window = int(data.get("window", 0))
        if window <= 0:
            raise FeatureContractError("feature contract must declare a positive window")
        fs = float(data.get("fs", 0.0))
        if fs <= 0:
            raise FeatureContractError("feature contract must declare a positive fs")

        channels = {
            name: _channel_spec(name, spec) for name, spec in data.get("channels", {}).items()
        }
        masks = {
            name: _channel_spec(name, spec) for name, spec in data.get("masks", {}).items()
        }
        required = frozenset(str(name) for name in data.get("required_channels", []))
        missing = sorted(required - set(channels))
        if missing:
            raise FeatureContractError(
                f"required channels are not defined in the contract: {missing}"
            )
        return cls(
            path=contract_path,
            schema_version=version,
            window=window,
            fs=fs,
            channels=channels,
            required_channels=required,
            masks=masks,
            global_files=tuple(data.get("global_files", [])),
            units=dict(data.get("units", {})),
            raw=data,
        )

    def expand(self, pattern: str) -> list[str]:
        """Expand a column pattern into one name per sample.

        Parameters:
            pattern: Template containing ``{i:04d}``.

        Returns:
            ``window`` column names, e.g. ``lin_acc_x_0000`` .. ``lin_acc_x_0399``.

        Example:
            contract.expand("lin_acc_x_{i:04d}")[0]     # 'lin_acc_x_0000'
        """
        return [pattern.format(i=i) for i in range(self.window)]


def _channel_spec(name: str, spec: Any) -> ChannelSpec:
    """Normalise a channel entry into aligned file/pattern tuples.

    Parameters:
        name: Logical channel name, used only in error messages.
        spec: Either ``{"file": str|list, "pattern": str|list}`` or a bare
            pattern string (in which case the file defaults to ``name``).

    Returns:
        A :class:`ChannelSpec` with equal-length ``files`` and ``patterns``.

    Raises:
        FeatureContractError: If the entry cannot be normalised.

    Example:
        _channel_spec("lin_acc_x", {"file": "seq_lin_acc",
                                    "pattern": "lin_acc_x_{i:04d}"})
    """
    if isinstance(spec, str):
        return ChannelSpec(files=(name,), patterns=(spec,))
    if not isinstance(spec, dict):
        raise FeatureContractError(f"channel {name!r} must be a string or an object")
    files = _as_tuple(spec.get("file", name))
    patterns = _as_tuple(spec.get("pattern"))
    if not patterns:
        raise FeatureContractError(f"channel {name!r} has no column pattern")
    if len(files) == 1 and len(patterns) > 1:
        files = files * len(patterns)
    if len(patterns) == 1 and len(files) > 1:
        patterns = patterns * len(files)
    if len(files) != len(patterns):
        raise FeatureContractError(
            f"channel {name!r}: file/pattern counts differ "
            f"({len(files)} files vs {len(patterns)} patterns)"
        )
    return ChannelSpec(files=files, patterns=patterns)


def _as_tuple(value: Any) -> tuple[str, ...]:
    """Return ``value`` as a tuple of strings.

    Example:
        _as_tuple("seq_lin_acc")        # ('seq_lin_acc',)
        _as_tuple(["a", "b"])           # ('a', 'b')
    """
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value)
    raise FeatureContractError(f"expected a string or a list, got {type(value).__name__}")
