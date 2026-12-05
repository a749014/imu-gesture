"""离线对照：同一批窗口在「理想无重力」「含重力+互补滤波」「含重力+纯陀螺积分」下的识别结果。"""
import glob

import numpy as np
import pandas as pd
import torch

from imu_gesture.config import Config
from imu_gesture.model import build_model
from imu_gesture.orientation import GravityRemover

ACC_G, D2R = 9.80665, np.pi / 180
RUN = "runs/20261117-001659"


def load(path):
    df = pd.read_csv(path)
    acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy() * ACC_G
    gy = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy() * D2R
    return acc, gy


def degrav(acc, gy, kp):
    gr = GravityRemover(200, kp=kp, accel_unit="m_s2")
    return np.array([gr.update(acc[i], gy[i]) for i in range(len(acc))])


def main():
    ck = torch.load(f"{RUN}/model.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    model = build_model(len(cfg.gestures))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    mean, std = np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32)
    labels = [g.label for g in cfg.gestures]

    def predict(acc6):
        x = (acc6.astype(np.float32) - mean) / std
        with torch.no_grad():
            p = model(torch.from_numpy(np.ascontiguousarray(x.T)).float().unsqueeze(0))
        return labels[int(p.argmax())], float(p.max())

    names = {1: "向上滑", 2: "向下滑", 3: "顺时针", 4: "逆时针", 5: "双击",
             6: "单击", 7: "向左滑", 8: "向右滑", 9: "连续左右", 10: "无动作"}
    print(f"{'文件':22s} {'真值':6s} {'理想':12s} {'kp=0.6':14s} {'kp=0(纯陀螺)':14s}")
    for pat in ["*m1.csv", "*m2.csv", "*m5.csv", "*m7.csv", "*m10.csv"]:
        f = sorted(glob.glob("data/windows_v1/" + pat))[0]
        acc, gy = load(f)
        gacc = acc + np.array([0, 0, ACC_G])
        cand = {
            "理想": predict(np.concatenate([acc, gy], 1)),
            "kp=0.6": predict(np.concatenate([degrav(gacc, gy, 0.6), gy], 1)),
            "kp=0(纯陀螺)": predict(np.concatenate([degrav(gacc, gy, 0.0), gy], 1)),
        }
        mid = int("".join(ch for ch in f.split("m")[-1] if ch.isdigit()) or 0)
        truth = names.get(mid, "?")
        print(f"{f.split(chr(92))[-1]:22s} {truth:6s} "
              f"{cand['理想'][0]+' '+format(cand['理想'][1],'.2f'):12s} "
              f"{cand['kp=0.6'][0]+' '+format(cand['kp=0.6'][1],'.2f'):14s} "
              f"{cand['kp=0(纯陀螺)'][0]+' '+format(cand['kp=0(纯陀螺)'][1],'.2f'):14s}")


if __name__ == "__main__":
    main()
