#!/usr/bin/env python3
"""Build a per-class random subset of the IMU feature CSVs.

What this script does
---------------------
* Reads every feature CSV in ``CONFIG["feature_dir"]`` (``seq_*.csv`` and
  ``global_*.csv``), the files described by ``FEATURES_GUIDE.md``.
* Groups the windows by ``MovementId`` and keeps ``CONFIG["keep_ratio"]``
  (30 % by default) of every group, chosen **uniformly at random** without
  replacement (``random.Random.sample`` semantics, numpy version).
* Applies the SAME retained row indices to all files, so the row alignment
  guaranteed by ``FEATURES_GUIDE.md`` §2.4 (row i = the same window in every
  file) still holds in the subset.
* Writes the subset into ``CONFIG["output_dir"]`` (default
  ``features/subset30/``) using exactly the physical format of the source
  files (``FEATURES_GUIDE.md`` §2.4 and ``BlockCsvWriter`` in
  ``sliding_window_features.py``):
  UTF-8, comma separated, header with ``MovementId`` first, one blank line
  after every record, integers kept as integers, floats printed with
  ``%.6g``, and non-finite values written as ``0``.

Run with::

    /home/arisa/anaconda3/envs/guanganzhiyi/bin/python features/subsample_features.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    # Input / output.  Paths are resolved relative to this file, so the script
    # can be started from any working directory.
    "feature_dir": Path(__file__).resolve().parent,
    "output_dir": Path(__file__).resolve().parent / "subset30",
    # Fraction kept per MovementId group (0.30 = ~30 % of every class).
    "keep_ratio": 0.30,
    # Seed for reproducibility; set to None for a fresh random draw each run.
    "random_state": 42,
    "label_column": "MovementId",
    "verbose": True,
}


# ---------------------------------------------------------------------------
# Formatting helpers (must match sliding_window_features.BlockCsvWriter)
# ---------------------------------------------------------------------------
def format_number(value):
    """Format one CSV cell exactly like ``sliding_window_features.format_number``.

    Parameters:
        value: A ``MovementId`` label or a feature value coming from pandas
            (``int``/``np.integer`` or ``float``/``np.float64``).

    Returns:
        Integers as plain text; floats with at most six significant digits;
        ``NaN``/``inf`` written as ``'0'``.

    Example:
        >>> format_number(np.float64(1.23456789))
        '1.23457'
    """
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    v = float(value)
    if not np.isfinite(v):
        return "0"
    return f"{v:.6g}"


class BlockCsvWriter:
    """Write a CSV whose records are separated by one blank line.

    This is a drop-in copy of ``BlockCsvWriter`` in
    ``sliding_window_features.py`` so the subset keeps the byte-level format
    documented in ``FEATURES_GUIDE.md`` §2.4 (CRLF line endings, header row,
    empty line after each record).
    """

    def __init__(self, path, columns):
        """Open the file, write the shared header and remember the columns.

        Parameters:
            path: Destination CSV path.
            columns: Feature column names (``MovementId`` is prepended
                automatically).

        Example:
            w = BlockCsvWriter('subset30/x.csv', ['a', 'b'])
        """
        self.path = path
        self.columns = list(columns)
        self.rows = 0
        self._handle = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(["MovementId"] + self.columns)

    def write_group(self, movement_id, values):
        """Write one record row followed by the blank separator line.

        Parameters:
            movement_id: ``MovementId`` label of the window.
            values: Feature values, positionally aligned with ``columns``.

        Example:
            w.write_group(3, [0.1, -2.0])
        """
        row = [format_number(int(movement_id))]
        row.extend(format_number(v) for v in values)
        self._writer.writerow(row)
        self._writer.writerow([])
        self.rows += 1

    def close(self):
        """Flush and close the underlying file handle."""
        self._handle.close()


# ---------------------------------------------------------------------------
# Stratified sampling
# ---------------------------------------------------------------------------
def stratified_keep(labels, ratio, rng):
    """Keep ``ratio`` of every ``MovementId`` group, uniformly at random.

    Parameters:
        labels: 1-D array of ``MovementId`` values, one per window.
        ratio: Fraction kept per group (0 < ratio <= 1); at least one window
            is kept per group even for tiny classes.
        rng: ``numpy.random.Generator`` used for the random draw.

    Returns:
        Sorted ``int`` array of retained row positions, so the subset keeps
        the original CSV row order.

    Example:
        >>> labels = np.array([1, 1, 1, 1, 2, 2, 2, 2])
        >>> kept = stratified_keep(labels, 0.5, np.random.default_rng(0))
        >>> kept.size
        4
    """
    kept = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        n_keep = max(1, int(round(ratio * idx.size)))
        kept.extend(rng.choice(idx, size=n_keep, replace=False).tolist())
    return np.sort(np.asarray(kept, dtype=int))


def load_feature_csv(path, label_column):
    """Read one feature CSV, ignoring the blank record separators.

    Parameters:
        path: CSV produced by ``sliding_window_features.py``.
        label_column: Name expected in the first header cell.

    Returns:
        The DataFrame as read by pandas (blank lines skipped automatically).

    Raises:
        SystemExit: If the first column is not ``label_column``.
    """
    df = pd.read_csv(path)
    if df.columns[0] != label_column:
        raise SystemExit(
            f"{path.name}: first column is {df.columns[0]!r}, "
            f"expected {label_column!r}"
        )
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Regenerate every ``*.csv`` in ``feature_dir`` at ``keep_ratio`` size."""
    cfg = CONFIG
    in_dir = Path(cfg["feature_dir"])
    out_dir = Path(cfg["output_dir"])
    label_column = cfg["label_column"]

    csv_files = sorted(in_dir.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"no *.csv files found in {in_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load every file once (~90 MB of float64 in total) and verify that all
    # files share the same MovementId column, i.e. the rows stay aligned.
    tables = {}
    labels_ref = None
    ref_name = ""
    for path in csv_files:
        df = load_feature_csv(path, label_column)
        labels = df.iloc[:, 0].to_numpy(dtype=int)
        if labels_ref is None:
            labels_ref, ref_name = labels, path.name
        elif labels.size != labels_ref.size or not np.array_equal(labels, labels_ref):
            raise SystemExit(
                f"{path.name}: MovementId column is not aligned with {ref_name}; "
                "refusing to subset with shared row indices"
            )
        tables[path.name] = df
        if cfg["verbose"]:
            print(f"read {path.name:<28} {df.shape[0]:>5} windows, "
                  f"{df.shape[1] - 1:>4} feature columns")

    rng = np.random.default_rng(cfg["random_state"])
    kept = stratified_keep(labels_ref, cfg["keep_ratio"], rng)
    kept_set = np.zeros(labels_ref.size, dtype=bool)
    kept_set[kept] = True

    # Write every file with the same retained row indices.
    for name, df in tables.items():
        writer = BlockCsvWriter(out_dir / name, list(df.columns[1:]))
        sub = df.iloc[kept]
        values = sub.iloc[:, 1:].to_numpy()
        for mid, row_values in zip(sub.iloc[:, 0].to_numpy(), values):
            writer.write_group(mid, row_values)
        writer.close()
        if cfg["verbose"]:
            print(f"wrote {str(out_dir / name):<52} {writer.rows:>5} windows")

    # Per-class report.
    print("\nMovementId : original -> kept")
    for label in np.unique(labels_ref):
        total = int(np.count_nonzero(labels_ref == label))
        n_keep = int(np.count_nonzero(kept_set & (labels_ref == label)))
        print(f"{label:>10} : {total:>8} -> {n_keep:>4} "
              f"({n_keep / total:.1%})")
    print(f"\nTOTAL      : {labels_ref.size:>8} -> {kept.size:>4} "
          f"({kept.size / labels_ref.size:.1%})")
    print(f"output dir : {out_dir}")


if __name__ == "__main__":
    main()
