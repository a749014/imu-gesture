"""Nine-channel complete-gesture prediction with an optional idle (无动作) gate."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .grouped import parse_groups, VERSION, CHANNELS
from .model import load_checkpoint

IDLE_MOVEMENT_ID = 10
IDLE_LABEL = '无动作'
# 组级静止判据：陀螺仪标准差与加速度模长标准差同时低于阈值才判为「无动作」。
# 实测 test_1.csv：无动作组 gyro_std<=0.060 rad/s、|acc|_std<=0.175 m/s²；
# 动作最小的一组为 0.186 / 0.534，阈值取两者之间，两侧各有 1.4～3 倍余量。
DEFAULT_IDLE_GYRO_STD = 0.10    # rad/s
DEFAULT_IDLE_ACCEL_STD = 0.25   # m/s²


def motion_stats(X):
    """计算每组整组的运动强度指标。

    参数:
        X: parse_groups 的输出，形状 (组数, 点数, 9)；陀螺仪已是 rad/s，加速度已是 m/s²。
    返回:
        (gyro_std, accel_std) 两个长度等于组数的一维数组：
        gyro_std 是三轴陀螺仪在整组上的标准差；
        accel_std 是加速度模长 |a| 的标准差（静止时 |a|≈g，起伏很小）。
    示例:
        g, a = motion_stats(X); idle = (g < 0.1) & (a < 0.25)
    """
    gyro_std = X[:, :, 3:6].std(axis=(1, 2))
    accel_std = np.linalg.norm(X[:, :, 0:3], axis=2).std(axis=1)
    return gyro_std, accel_std


def detect_idle(X, gyro_std=DEFAULT_IDLE_GYRO_STD, accel_std=DEFAULT_IDLE_ACCEL_STD):
    """按组判断是否为「无动作」（静止）片段。

    参数:
        X: parse_groups 的输出，形状 (组数, 点数, 9)。
        gyro_std: 陀螺仪标准差阈值 (rad/s)。
        accel_std: 加速度模长标准差阈值 (m/s²)。
    返回:
        布尔数组，True 表示该组两项指标都低于阈值，应判为无动作。
    示例:
        mask = detect_idle(X)   # array([ True, False, ...])
    """
    g, a = motion_stats(X)
    return (g < gyro_std) & (a < accel_std)


def predict_csv_text(text, checkpoint, source='<upload>', idle_gate=True,
                     idle_gyro_std=DEFAULT_IDLE_GYRO_STD, idle_accel_std=DEFAULT_IDLE_ACCEL_STD):
    loaded = load_checkpoint(checkpoint)
    model, ckpt = loaded['model'], loaded['ckpt']
    pre = ckpt.get('extra', {}).get('preprocessing', {})
    if pre.get('version') != VERSION or pre.get('channels') != CHANNELS or ckpt.get('in_ch') != 9:
        raise ValueError(
            'Expected nine-channel complete-gesture checkpoint '
            f"(got in_ch={ckpt.get('in_ch')}, classes={len(ckpt['config']['gestures'])}, "
            f"preprocessing={pre.get('version')!r}). "
            'Six-channel streaming runs (runs/2026*) belong to serve/replay, e.g. '
            '`python -m imu_gesture.serve --run runs/20261120-131814`.'
        )
    # 预测不依赖标签，允许 1..9 之外的 MovementId（例如 10=无动作），不改动用户原始数据。
    X, _, meta = parse_groups(text, source, pre['size'], strict_labels=False)
    gyro_std, accel_std = motion_stats(X)
    idle = detect_idle(X, idle_gyro_std, idle_accel_std) if idle_gate else np.zeros(len(X), dtype=bool)
    results = []
    with torch.no_grad():
        for start in range(0, len(X), 64):
            x = (X[start:start+64] - ckpt['mean']) / ckpt['std']
            probs = model(torch.from_numpy(np.ascontiguousarray(x.transpose(0,2,1)))).softmax(1).numpy()
            for j, (info, prob) in enumerate(zip(meta[start:start+64], probs), start):
                stats = dict(gyro_std=float(gyro_std[j]), accel_std=float(accel_std[j]))
                if idle[j]:
                    # 静止置信度：两项指标离阈值越远越可信，落在 [0, 1]。
                    conf = 1 - max(gyro_std[j] / idle_gyro_std, accel_std[j] / idle_accel_std)
                    results.append(dict(trial_id=info['trial_id'], movement_id=IDLE_MOVEMENT_ID,
                                        label=IDLE_LABEL, confidence=float(np.clip(conf, 0, 1)),
                                        idle=True, **stats))
                    continue
                i = int(prob.argmax())
                results.append(dict(trial_id=info['trial_id'], movement_id=i+1,
                                    label=ckpt['config']['gestures'][i]['label'],
                                    confidence=float(prob[i]), idle=False, **stats))
    return results


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--no-idle-gate', action='store_true', help='关闭「无动作」判据，全部组都交给模型分类')
    p.add_argument('--idle-gyro-std', type=float, default=DEFAULT_IDLE_GYRO_STD,
                   help='组内陀螺仪标准差阈值 (rad/s)，默认 0.10')
    p.add_argument('--idle-accel-std', type=float, default=DEFAULT_IDLE_ACCEL_STD,
                   help='组内加速度模长标准差阈值 (m/s²)，默认 0.25')
    a = p.parse_args()
    torch.set_num_threads(4)
    result = predict_csv_text(Path(a.data).read_text(encoding='utf-8-sig'), a.checkpoint, a.data,
                              idle_gate=not a.no_idle_gate,
                              idle_gyro_std=a.idle_gyro_std, idle_accel_std=a.idle_accel_std)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    n_idle = sum(1 for r in result if r['idle'])
    print(f'Predicted {len(result)} complete groups ({n_idle} judged idle)')


if __name__ == '__main__':
    main()
