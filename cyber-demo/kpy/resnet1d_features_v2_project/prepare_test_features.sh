#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# prepare_test_features.sh
#
# Convert one raw, blank-line-grouped IMU CSV (same columns as test_1.csv)
# into the feature bundle expected by predict.py / imu_model.py:
#
#   raw CSV -> clean_imu.py -> cleaned CSV (linear acceleration)
#           -> sliding_window_features.py -> 11 feature CSVs
#           -> <stem>_features.zip (features/<name>.csv)
#
# Usage:
#   bash prepare_test_features.sh [input_csv] [output_root]
#
# Defaults: input test_1.csv, output root prepared_test_1.
# Override the interpreter / pipeline location with env vars:
#   PYTHON=/path/to/python PIPE_DIR=/path/to/imu_pipeline bash prepare_test_features.sh
#
# The flags below keep every gesture group: a test file holds only a handful
# of groups, so the training-time outlier dropping must not delete rows.
# ---------------------------------------------------------------------------
set -euo pipefail

INPUT_CSV=${1:-test_1.csv}
OUT_ROOT=${2:-prepared_test_1}
PYTHON=${PYTHON:-/home/arisa/anaconda3/envs/guanganzhiyi/bin/python}
PIPE_DIR=${PIPE_DIR:-/home/arisa/Desktop/engineering_tofirst/data_wash/imu_pipeline}

INPUT_CSV=$(realpath "$INPUT_CSV")
STEM=$(basename "$INPUT_CSV" .csv)
mkdir -p "$OUT_ROOT"
OUT_ROOT=$(realpath "$OUT_ROOT")

CLEANED="$OUT_ROOT/cleaned_${STEM}.csv"
FEATURE_DIR="$OUT_ROOT/features_${STEM}"
ZIP_PATH="$OUT_ROOT/${STEM}_features.zip"

echo "== 1/3 清洗（去尖刺 / 去噪 / 去重力）: $INPUT_CSV"
"$PYTHON" "$PIPE_DIR/clean_imu.py" \
    --path "$INPUT_CSV" \
    --out "$CLEANED" \
    --duration-action keep \
    --drop-gyro-outliers keep \
    --keep-lossy-groups \
    --no-figure

echo "== 2/3 固定窗口特征提取: 2 s @ 200 Hz = 400 点/窗口"
rm -rf -- "$FEATURE_DIR"
"$PYTHON" "$PIPE_DIR/sliding_window_features.py" \
    --path "$CLEANED" \
    --out-dir "$FEATURE_DIR" \
    --seed 0

echo "== 3/3 打包成模型可读的 ZIP"
"$PYTHON" - "$FEATURE_DIR" "$ZIP_PATH" <<'PY'
"""Zip the 11 required feature CSVs into one inference bundle."""
import sys
import zipfile
from pathlib import Path

feature_dir, zip_path = Path(sys.argv[1]), Path(sys.argv[2])
names = [
    'seq_lin_acc.csv', 'seq_gyro.csv', 'seq_angle_rel.csv', 'seq_magnitude.csv',
    'seq_axis_projection.csv', 'seq_jerk.csv', 'seq_gyro_rate.csv', 'seq_masks.csv',
    'global_scalars.csv', 'global_events.csv', 'global_stage4.csv',
]
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in names:
        path = feature_dir / name
        if not path.exists():
            raise FileNotFoundError(f'缺少特征文件: {path}')
        archive.write(path, f'features/{name}')
print(f'特征包已生成: {zip_path}')
PY

echo
echo "完成。下一步可用该特征包做推理:"
echo "  $ZIP_PATH"
