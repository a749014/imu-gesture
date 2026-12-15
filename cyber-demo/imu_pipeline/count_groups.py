# count_groups.py
"""Count how many blank-line separated groups each MovementId has.

The CSV is split into groups by fully blank lines (one gesture execution per
group). This script walks those raw groups and prints, per MovementId, how
many groups exist. Nothing is written to disk - the table only goes to the
terminal.

Usage:
    python count_groups.py                      # merged_imu.csv next to script
    python count_groups.py data_1.csv
"""
import argparse
import csv
import os
from collections import Counter

from imu_common import read_raw_groups

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(HERE, 'cleaned_imu_merged_augmented.csv')


def read_header(path):
    """Read the CSV header row and return the stripped column names.

    Parameters:
        path: Path to the CSV file.

    Returns:
        List of column names in file order (a utf-8-sig BOM is already
        stripped by the decoder).

    Example:
        read_header('merged_imu.csv')[2]        # 'MovementId'
    """
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        return [cell.strip() for cell in next(reader)]


def group_ids(path, groups):
    """Collect the MovementId values that appear inside each raw group.

    Every row of a group is inspected, so a group whose rows disagree (a
    malformed or hand-edited block) is detected instead of silently trusted.

    Parameters:
        path: Source CSV, only used to locate the MovementId column.
        groups: Output of :func:`imu_common.read_raw_groups`, i.e. a list of
            ``(group_id, rows)`` with raw string cells.

    Returns:
        Tuple ``(per_group, mixed)`` where ``per_group`` is a list of
        ``(group_id, movement_id_or_None)`` in file order and ``mixed`` is a
        list of ``(group_id, sorted_ids)`` for groups carrying >1 MovementId.

    Example:
        per_group, mixed = group_ids('merged_imu.csv', read_raw_groups(...))
        per_group[0]                            # (1, 1)
    """
    header = read_header(path)
    col = header.index('MovementId')

    per_group = []
    mixed = []
    for group_id, rows in groups:
        seen = set()
        for row in rows:
            cell = row[col].strip() if col < len(row) else ''
            if not cell:                        # skip blank / broken cells
                continue
            try:
                seen.add(int(float(cell)))
            except ValueError:
                continue
        if not seen:
            per_group.append((group_id, None))
            continue
        if len(seen) > 1:
            mixed.append((group_id, sorted(seen)))
        per_group.append((group_id, min(seen)))  # keep the smallest id
    return per_group, mixed


def print_counts(path, per_group, mixed, total_rows):
    """Print the per-MovementId group table and a short summary.

    Parameters:
        path: CSV path, printed as a header only.
        per_group: Output of :func:`group_ids` (first element).
        mixed: Output of :func:`group_ids` (second element).
        total_rows: Total number of data rows across all groups.

    Returns:
        None. Results are printed.

    Example:
        print_counts('merged_imu.csv', per_group, mixed, 576520)
    """
    counts = Counter(movement_id for _, movement_id in per_group)

    total_groups = len(per_group)
    ids = sorted(k for k in counts if k is not None)
    unknown = counts.get(None, 0)

    print(f"文件: {path}")
    print(f"{'MovementId':>12}{'组数':>8}{'占比':>9}")
    print("-" * 30)
    for movement_id in ids:
        n = counts[movement_id]
        print(f"{movement_id:>12}{n:>8}{n / total_groups:>8.1%}")
    if unknown:
        print(f"{'无效/空':>12}{unknown:>8}{unknown / total_groups:>8.1%}")
    print("-" * 30)
    print(f"{'合计':>12}{total_groups:>8}{1.0:>8.1%}")
    print(f"数据行总数: {total_rows}")

    if len(ids) == 0:
        print("没有解析到任何 MovementId。")
    if unknown:
        print(f"警告: {unknown} 个组内没有可解析的 MovementId。")
    if mixed:
        preview = ', '.join(f"组{g}={'/'.join(map(str, s))}"
                            for g, s in mixed[:10])
        more = '' if len(mixed) <= 10 else f" 等 {len(mixed)} 组"
        print(f"警告: {len(mixed)} 个组内包含多个 MovementId：{preview}{more}"
              "（已按最小的 id 计数）")


def main():
    """Parse the CSV and print how many groups each MovementId has."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', default=DEFAULT_PATH,
                        help='CSV path (default: merged_imu.csv)')
    args = parser.parse_args()

    groups = read_raw_groups(args.path)
    per_group, mixed = group_ids(args.path, groups)
    total_rows = sum(len(rows) for _, rows in groups)
    print_counts(args.path, per_group, mixed, total_rows)


if __name__ == '__main__':
    main()
