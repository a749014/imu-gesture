# merge_csv.py
"""Merge two CSV files that share the same header into one file.

The two source files are concatenated in the order given on the command line.
The second file's header is dropped and replaced by exactly one fully blank
line, so the result is still readable by ``imu_common.read_raw_groups`` (a
blank line ends a data group):

    header
    rows of file A          (blank-line groups inside A are kept as they are)
    <blank line>            <- separates the two tables
    rows of file B

Rows are copied as raw text lines, therefore the numbers keep their original
formatting and no value is re-parsed or rounded.  Only trailing/leading blank
lines of each source block are normalised, so the separator is always exactly
one blank line even when the inputs already end with blank lines.

The output file name is chosen by the user through ``--out``.

Example:
    python merge_csv.py part_a.csv part_b.csv --out merged_imu.csv
    python merge_csv.py cleaned_imu.csv augmented_imu.csv -o all_imu.csv --force
"""
import argparse
import csv
import os

BLANK = '\n'


def _is_blank_line(line):
    """Tell whether a raw text line contains nothing but line terminators.

    Parameters:
        line: One physical line as returned by iterating a text file.

    Returns:
        True when the line is empty or only ``\\n`` / ``\\r`` / ``\\r\\n``.

    Example:
        _is_blank_line('\\n')      # True
        _is_blank_line('0,1,2\\n')  # False
    """
    return not line.strip()


def _parse_header(line):
    """Split one header line into column names with the CSV rules.

    Parameters:
        line: The first physical line of a CSV file.

    Returns:
        ``(names, text)`` where ``names`` is the parsed column list and
        ``text`` is the same header normalised to a list of stripped names
        used for comparison.

    Example:
        names, text = _parse_header('a,b\\n')   # (['a', 'b'], ['a', 'b'])
    """
    names = next(csv.reader([line]))
    return names, [name.strip() for name in names]


def open_and_check_header(path):
    """Open a CSV file and return its parsed header plus the file handle.

    The returned handle is positioned right after the header line, so the
    caller can stream the data rows as raw text.

    Parameters:
        path: CSV file path.

    Returns:
        ``(handle, names, text)``; ``text`` is the normalized column list used
        to verify that both files describe the same table.

    Raises:
        ValueError: When the file is empty.

    Example:
        handle, names, cols = open_and_check_header('part_a.csv')
        try:
            for line in handle:
                ...
        finally:
            handle.close()
    """
    handle = open(path, 'r', newline='', encoding='utf-8-sig')
    header_line = handle.readline()
    if not header_line:
        handle.close()
        raise ValueError(f'文件为空: {path}')
    names, text = _parse_header(header_line)
    return handle, names, text


def _normalize_line(line):
    """Return one data line with a single ``\\n`` terminator.

    Parameters:
        line: One physical line read from a text file.

    Returns:
        The same line content with any ``\\r\\n`` / ``\\r`` ending replaced by
        ``\\n`` and a missing terminator added.

    Example:
        _normalize_line('1,2,3')    # '1,2,3\\n'
    """
    return line.rstrip('\r\n') + '\n'


def write_body(handle, out, state):
    """Stream the data rows of ``handle`` into the output file.

    Trailing blank lines are held back until the next real row shows up, so a
    source block never ends with more than its own internal blank lines and
    the inter-file separator stays exactly one blank line.  Leading blank
    lines (nothing written yet) are skipped entirely.

    Parameters:
        handle: Text file handle positioned after the header.
        out: Open output text handle.
        state: Mutable dict with the key ``written`` (True once the output has
            at least one data row). Updated in place.

    Returns:
        Number of non-blank data rows written.

    Example:
        rows = write_body(handle, out, {'written': False})
    """
    pending = []
    rows = 0
    for line in handle:
        if _is_blank_line(line):
            if state['written']:
                pending.append(BLANK)
            continue
        for blank in pending:
            out.write(blank)
        pending.clear()
        out.write(_normalize_line(line))
        state['written'] = True
        rows += 1
    return rows


def merge_files(paths, out_path, force=False):
    """Merge several same-header CSVs into one blank-line separated file.

    The header of the first file is written once, then its rows, then one
    blank line, then the rows of the second file (and so on, should more than
    two paths ever be passed).

    Parameters:
        paths: Sequence of source CSV paths, at least two entries.
        out_path: Destination CSV path chosen by the user.
        force: When True, merge even if the headers do not match exactly.

    Returns:
        Dict with the per-file data row counts and the total row count.

    Raises:
        ValueError: When a file is empty or the headers differ and
            ``force`` is False.

    Example:
        stats = merge_files(['a.csv', 'b.csv'], 'merged.csv')
    """
    handles = []
    try:
        headers = []
        for path in paths:
            handle, names, cols = open_and_check_header(path)
            handles.append(handle)
            headers.append((path, names, cols))

        ref_path, ref_names, ref_cols = headers[0]
        for path, names, cols in headers[1:]:
            if cols != ref_cols:
                if not force:
                    raise ValueError(
                        f'表头不一致，无法合并:\n  {ref_path}: {ref_names}\n'
                        f'  {path}: {names}\n可用 --force 跳过检查。')
                print(f'警告: {path} 的表头与 {ref_path} 不同，已按 --force 继续。')

        with open(out_path, 'w', newline='', encoding='utf-8') as out:
            writer = csv.writer(out, lineterminator='\n')
            writer.writerow(ref_names)

            state = {'written': False}
            counts = []
            for index, (handle, path) in enumerate(zip(handles, paths)):
                if index > 0 and state['written']:
                    out.write(BLANK)
                rows = write_body(handle, out, state)
                counts.append((path, rows))
    finally:
        for handle in handles:
            handle.close()

    return {
        'files': counts,
        'total_rows': sum(rows for _, rows in counts),
    }


def build_parser():
    """Create the command line parser.

    Returns:
        ``argparse.ArgumentParser``.

    Example:
        args = build_parser().parse_args(['a.csv', 'b.csv', '-o', 'm.csv'])
    """
    parser = argparse.ArgumentParser(
        description='把两份表头相同的 CSV 合并为一个文件，中间保留一个整行空行。')
    parser.add_argument('inputs', nargs=2, metavar=('CSV_A', 'CSV_B'),
                        help='两份待合并的 CSV，顺序即输出顺序')
    parser.add_argument('-o', '--out', required=True,
                        help='输出 CSV 文件名（由用户指定）')
    parser.add_argument('--force', action='store_true',
                        help='表头不完全一致时仍然合并（以第一份的表头为准）')
    return parser


def main():
    """Parse the arguments, merge the files and print a short summary.

    Returns:
        None. The merged file is written.

    Example:
        main()   # python merge_csv.py a.csv b.csv -o merged.csv
    """
    parser = build_parser()
    args = parser.parse_args()

    for path in args.inputs:
        if not os.path.exists(path):
            parser.error(f'输入文件不存在: {path}')
    out_abs = os.path.abspath(args.out)
    if out_abs in {os.path.abspath(p) for p in args.inputs}:
        parser.error('输出文件不能覆盖输入文件，请换一个 --out 名称')

    out_dir = os.path.dirname(out_abs)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    stats = merge_files(args.inputs, args.out, force=args.force)

    for path, rows in stats['files']:
        print(f'{path}: {rows} 行')
    print(f"合并完成: {args.out}（共 {stats['total_rows']} 行数据，"
          f"两份表之间 1 个空行）")


if __name__ == '__main__':
    main()
